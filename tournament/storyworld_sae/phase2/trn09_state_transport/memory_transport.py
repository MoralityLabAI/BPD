"""TRN-09C: one receiving pass, all reads of saved previous-pass memory."""
from dataclasses import dataclass
from itertools import combinations
from hashlib import sha256
import torch
from native_call_transport import SCHEDULE, digest, equal, storage, compare_logits

FIELDS = ('bank', 'hidden')
SUPPORTS = tuple(s for n in (1, 2) for s in combinations(FIELDS, n))


@dataclass(frozen=True)
class Memory:
    owner: object
    root: str
    tokens: tuple
    receiving_pass: int
    position: int
    full_hashes: tuple
    local_hashes: tuple
    vectors: tuple
    clean: bool


def run_memory(model, ids, root, receiving_pass, position, *, source=None,
               expected=None, support=(), reads=tuple(range(12))):
    """Pass is 1 or 2 (zero-based). Replace at every selected reader invocation.

    Does not mutate scheduler-owned tensors; the pinned scheduler consumes
    these saved sources only via message_input. No KV cache or model loading.
    Caller owns checkpoint identity, task alignment, and resource admission.
    """
    core = model.model
    cfg = core.config
    if (len(core.layers), cfg.loop_layer_index_start, cfg.loop_layer_index_end,
            cfg.loop_num_passes) != (24, 6, 18, 3) or any(m.training for m in model.modules()):
        raise ValueError('fixed eval layout required')
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or ids.shape[1] < 2:
        raise ValueError('single unpadded prefill required')
    if type(receiving_pass) is not int or receiving_pass not in (1, 2) or type(position) is not int or not 0 <= position < ids.shape[1] or not root:
        raise ValueError('invalid pass/position/root')
    if support not in ((), *SUPPORTS) or bool(support) != (source is not None) or (source is not None and expected is None):
        raise ValueError('invalid support or missing baseline')
    if not reads or tuple(sorted(set(reads))) != reads or any(type(i) is not int or not 0 <= i < 12 for i in reads):
        raise ValueError('invalid reader roster')
    tokens = tuple(ids[0].tolist())
    for c in (source, expected):
        if c is not None and (not c.clean or c.owner is not model or
                (c.root,c.receiving_pass,c.position) != (root,receiving_pass,position) or
                len(c.tokens) != len(tokens) or c.tokens[position] != tokens[position] or
                tuple(digest(v) for v in c.vectors) != c.local_hashes):
            raise ValueError('invalid capture provenance')
    if expected is not None and expected.tokens != tokens:
        raise ValueError('recipient tokens changed')
    # Refuse existing local hooks, including ones installed on submodules.
    if any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError('external hooks unsupported')
    trace, receipts, handles, captures = [], [], [], []
    originals, patched, delivered = {}, {}, {}
    pending = None

    def reader_pre(_m, args, kw):
        nonlocal pending
        j = len(receipts)
        p, i = 1+j//12, j%12
        if j >= 24 or pending is not None or len(trace) != 18+j or kw or len(args) != 3 or args[2] != i:
            raise ValueError('reader schedule mismatch')
        b,h = args[:2]
        if b.ndim != 4 or b.shape[:2] != ids.shape or b.shape[-1] != cfg.hidden_size or h.shape != (*ids.shape,cfg.hidden_size):
            raise ValueError('memory geometry mismatch')
        if not b.numel() or storage(b) == storage(h) or any(t.device != ids.device or not t.is_floating_point() or not torch.isfinite(t).all() for t in (b,h)):
            raise ValueError('invalid/aliased memory')
        pair = (b,h)
        hashes = tuple(digest(t) for t in pair)
        if i == 0:
            originals[p] = (pair, hashes)
            vectors = tuple(t[0,position].detach().cpu().clone() for t in pair)
            c = Memory(model,root,tokens,p,position,hashes,tuple(digest(t) for t in vectors),vectors,source is None)
            captures.append(c)
            if p == receiving_pass and expected is not None and hashes != expected.full_hashes:
                raise ValueError('recipient memory replay mismatch')
            if p == receiving_pass and source is not None:
                result = list(pair)
                for k, name in enumerate(FIELDS):
                    if name not in support: continue
                    old,v = pair[k],source.vectors[k]
                    if v.shape != old[0,position].shape or v.dtype != old.dtype or not torch.isfinite(v).all():
                        raise ValueError('donor vector mismatch')
                    t = old.clone(); t[0,position].copy_(v.to(old.device))
                    if not equal(t[0,position].cpu(),v) or not equal(t[:,:position],old[:,:position]) or not equal(t[:,position+1:],old[:,position+1:]):
                        raise ValueError('off-support delivery')
                    result[k] = t
                patched[p] = tuple(result)
                delivered[p] = tuple(digest(t) for t in result)
        orig, original_hashes = originals[p]
        if any(a is not b for a,b in zip(pair,orig)) or hashes != original_hashes:
            raise ValueError('scheduler memory changed within pass')
        use_patch = p == receiving_pass and source is not None and i in reads
        actual = patched[p] if use_patch else pair
        target = delivered[p] if use_patch else hashes
        if tuple(digest(t) for t in actual) != target:
            raise ValueError('patched memory mutated')
        doses = [(a[0,position].double()-b[0,position].double()).norm().item() for a,b in zip(actual,pair)]
        radii = [(b[0,position].double().norm().item(),a[0,position].double().norm().item()) for a,b in zip(actual,pair)]
        receipts.append(dict(pass_index=p,reader=i,edited=use_patch,original=hashes,delivered=target,l2=doses,radii=radii))
        pending = ('pre', actual, target)
        return (*actual,i), kw

    def reader_post(_m, args, output):
        nonlocal pending
        if pending is None or pending[0] != 'pre': raise ValueError('unpaired reader output')
        _, actual, target = pending
        if tuple(digest(t) for t in args[:2]) != target or tuple(digest(t) for t in actual) != target:
            raise ValueError('reader mutated memory')
        p = receipts[-1]['pass_index']; orig, hashes = originals[p]
        if tuple(digest(t) for t in orig) != hashes:
            raise ValueError('scheduler source mutated')
        if not isinstance(output,torch.Tensor) or output.shape != (*ids.shape,4,cfg.hidden_size) or not torch.isfinite(output).all():
            raise ValueError('invalid reader output')
        pending = ('output',digest(output))

    def layer_pre(index):
        def hook(_m,args,kw):
            nonlocal pending
            visit = len(trace)
            if visit >= 48 or SCHEDULE[visit] != index: raise ValueError('decoder schedule mismatch')
            later = 18 <= visit < 42
            if kw.get('cache') is not None or kw.get('past_key_values') is not None: raise ValueError('cache unsupported')
            pos = kw.get('position_ids')
            if pos is None or not torch.equal(pos,torch.arange(ids.shape[1],device=ids.device)[None]): raise ValueError('position mismatch')
            if later:
                if len(args) != 3 or kw.get('cache_offset') != (18 if visit < 30 else 30) or pending != ('output',digest(args[2])):
                    raise ValueError('reader output delivery mismatch')
                pending = None
            elif len(args) != 2 or pending is not None: raise ValueError('unexpected reader')
            trace.append(index)
        return hook

    try:
        handles.append(core.message_input.register_forward_pre_hook(reader_pre,with_kwargs=True))
        handles.append(core.message_input.register_forward_hook(reader_post))
        for i, layer in enumerate(core.layers): handles.append(layer.register_forward_pre_hook(layer_pre(i),with_kwargs=True))
        with torch.inference_mode():
            logits = model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits.detach().cpu().clone()
        if tuple(trace) != SCHEDULE or len(receipts) != 24 or len(captures) != 2 or pending is not None:
            raise ValueError('incomplete forward')
        if sum(r['edited'] for r in receipts) != (len(reads) if source is not None else 0): raise ValueError('wrong intervention count')
        if logits.shape != (1,1,cfg.unpadded_vocab_size) or not torch.isfinite(logits).all() or tuple(ids[0].tolist()) != tokens:
            raise ValueError('invalid full logits or mutated tokens')
        return tuple(captures), logits, receipts
    finally:
        for handle in handles: handle.remove()
