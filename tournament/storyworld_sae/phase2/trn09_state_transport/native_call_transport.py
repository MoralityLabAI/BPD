"""Source-derived one-call Inkling transport; no scheduler-memory replacement."""
from dataclasses import dataclass
import hashlib
import math
import torch
from torch import nn

SCHEDULE = tuple(range(6)) + tuple(range(6, 18))*3 + tuple(range(18, 24))
SITES = (17, 29, 41, 44, 45, 46)
FIELDS = ('main', 'snapshots', 'messages')


def digest(t):
    x = t.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(x.shape), str(x.dtype))).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def storage(t):
    return (str(t.device), t.untyped_storage().data_ptr())


def fields(args, kwargs, visit, ids, width):
    later = 18 <= visit <= 41
    if len(args) != (3 if later else 2):
        raise ValueError('unexpected positional layout')
    if kwargs.get('cache') is not None or kwargs.get('past_key_values') is not None:
        raise ValueError('cached generation unsupported')
    if later and kwargs.get('cache_offset') != (18 if visit < 30 else 30):
        raise ValueError('wrong pass offset')
    p = kwargs.get('position_ids')
    if p is None or p.shape != ids.shape or not torch.equal(p, torch.arange(ids.shape[1], device=p.device)[None]):
        raise ValueError('unexpected position ids')
    h, b = args[:2]
    if not all(isinstance(t, torch.Tensor) and t.is_floating_point() for t in args):
        raise ValueError('unsupported tensor type')
    if h.shape != (*ids.shape, width) or b.ndim != 4 or b.shape[:2] != ids.shape or b.shape[-1] != width:
        raise ValueError('wrong main or bank geometry')
    if later and args[2].shape != (*ids.shape, 4, width):
        raise ValueError('wrong message geometry')
    live = [storage(t) for t in args if t.numel()]
    if len(live) != len(set(live)):
        raise ValueError('aliased argument storage unsupported')
    if not all(t.device == ids.device and torch.isfinite(t).all().item() for t in args):
        raise ValueError('invalid device or nonfinite input')
    return dict(zip(FIELDS, args))


@dataclass(frozen=True)
class Capture:
    model_id: int
    root: str
    tokens: tuple
    site: int
    position: int
    hashes: dict
    vectors: dict
    message_source: tuple | None
    boundary: bool
    edited: bool


def compare_logits(a, b, atol=0.0):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError('invalid parity tolerance')
    if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('invalid full logits')
    error = (a.double()-b.double()).abs().max().item()
    if error > atol or not torch.equal(a.argmax(-1), b.argmax(-1)):
        raise ValueError('full-logit parity failed')
    return error


def run(model, ids, root, site, position, *, source=None, support=(), expected=None):
    """Run original model.forward with at most one checked argument replacement.

    source and expected must be prior clean captures from the same loaded model.
    Caller owns checkpoint/tokenizer/oracle custody. No label enters this function.
    Final endpoint is last-token native softcapped full-vocabulary logits.
    """
    cfg = model.model.config
    layout = (len(model.model.layers), cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes)
    if layout != (24, 6, 18, 3) or model.training or any(m.training for m in model.modules()):
        raise ValueError('fixed eval-mode Inkling layout required')
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or ids.shape[1] < 2:
        raise ValueError('single unpadded prefill required')
    if site not in SITES or type(position) is not int or not 0 <= position < ids.shape[1] or not root:
        raise ValueError('invalid read site, position or root')
    if len(set(support)) != len(support) or not set(support) <= set(FIELDS):
        raise ValueError('invalid support')
    if bool(support) != (source is not None) or (source is not None and expected is None):
        raise ValueError('patch needs source and clean recipient baseline')
    tokens = tuple(ids[0].tolist())
    for c in (source, expected):
        if c is not None and (c.edited or (c.model_id, c.root, c.site, c.position) != (id(model), root, site, position)
                or len(c.tokens) != len(tokens) or c.tokens[position] != tokens[position]):
            raise ValueError('misaligned capture')
    if expected is not None and expected.tokens != tokens:
        raise ValueError('recipient tokens changed')
    trace, message_trace, handles, captures, delivery = [], [], [], [], []
    target_source = None
    pending = None

    def message_hook(_module, args, kwargs):
        nonlocal target_source
        j = len(message_trace)
        if j >= 24 or len(trace) != 18+j or len(args) != 3 or args[2] != j % 12 or kwargs:
            raise ValueError('message schedule mismatch')
        b, h = args[:2]
        if b.ndim != 4 or b.shape[:2] != ids.shape or b.shape[-1] != cfg.hidden_size or h.shape != (*ids.shape, cfg.hidden_size):
            raise ValueError('message source geometry mismatch')
        message_trace.append(args[2])
        if 18+j == site:
            target_source = (digest(b), digest(h))

    def layer_hook(index):
        def hook(module, args, kwargs):
            nonlocal pending
            visit = len(trace)
            if visit >= len(SCHEDULE) or SCHEDULE[visit] != index:
                raise ValueError('decoder visit schedule mismatch')
            trace.append(index)
            if visit != site:
                return None
            f = fields(args, kwargs, visit, ids, cfg.hidden_size)
            hashes = {k: digest(v) for k,v in f.items()}
            vectors = {k: v[0,position].detach().cpu().clone() for k,v in f.items()}
            c = Capture(id(model), root, tokens, site, position, hashes, vectors, target_source,
                        bool(module.is_block_boundary), bool(support))
            captures.append(c)
            if expected is not None and (hashes != expected.hashes or target_source != expected.message_source
                    or c.boundary != expected.boundary):
                raise ValueError('clean recipient replay mismatch')
            if source is None:
                return None
            if set(source.vectors) != set(f) or source.boundary != c.boundary:
                raise ValueError('donor layout mismatch')
            new = list(args)
            for k in support:
                if k not in f or not f[k].numel():
                    raise ValueError('unsupported or empty field: '+k)
                old = f[k]
                v = source.vectors[k]
                if v.shape != old[0,position].shape or v.dtype != old.dtype or not torch.isfinite(v).all():
                    raise ValueError('donor geometry/dtype mismatch')
                edited = old.clone()
                edited[0,position].copy_(v.to(old.device))
                if not equal(edited[0,position].cpu(), v) or not equal(edited[:,:position], old[:,:position]) or not equal(edited[:,position+1:],old[:,position+1:]):
                    raise ValueError('off-support or post-cast delivery mismatch')
                a, b = vectors[k].double(), edited[0,position].double().cpu()
                delivery.append({'field':k,'l2':torch.linalg.vector_norm(b-a).item(),
                                 'radius_before':torch.linalg.vector_norm(a).item(),
                                 'radius_after':torch.linalg.vector_norm(b).item(),
                                 'before_sha256':hashes[k],'after_sha256':digest(edited)})
                new[FIELDS.index(k)] = edited
            if any(digest(f[k]) != hashes[k] for k in f):
                raise ValueError('original argument mutated')
            pending = tuple(digest(v) for v in new)
            return tuple(new), kwargs
        return hook

    def verify_delivery(_module, args, kwargs):
        nonlocal pending
        if pending is not None:
            if tuple(digest(v) for v in args) != pending:
                raise ValueError('delivered arguments changed after patch')
            pending = None

    try:
        handles.append(model.model.message_input.register_forward_pre_hook(message_hook, with_kwargs=True))
        for i, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_pre_hook(layer_hook(i), with_kwargs=True))
            handles.append(layer.register_forward_pre_hook(verify_delivery, with_kwargs=True))
        with torch.inference_mode():
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
            logits = result.logits.detach().cpu().clone()
        if tuple(trace) != SCHEDULE or message_trace != list(range(12))*2 or len(captures) != 1 or pending is not None:
            raise ValueError('incomplete native call trace')
        if logits.shape != (1,1,cfg.unpadded_vocab_size) or not torch.isfinite(logits).all():
            raise ValueError('full native vocabulary output required')
        if tuple(ids[0].tolist()) != tokens:
            raise ValueError('input tokens mutated')
        return captures[0], logits, delivery
    finally:
        for handle in handles:
            handle.remove()
