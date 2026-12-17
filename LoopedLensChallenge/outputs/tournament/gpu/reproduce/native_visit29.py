"""Replay the archived native BPD query-write deletion at each recurrent visit."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

from run import base, old, overlays, sha, sprint, tokenizer_path, tokenizer_sha256, work

gym = old / "outputs/LoopedTransformers"
sys.path[:0] = [str(old / "work/gpu-research-packages"), str(gym)]
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DEACTIVATE_ASYNC_LOAD="1")
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from research_gym.inkling_routing_01 import checkpoint as ck

arms = ("dense", "identity", "bpd_zero", "rotated_sham", "svd_dose_matched")
visits = (17, 29, 41)
name = "model.llm.layers.17.attn.wq_du.weight"

def forward(model, tokens, call_index, v, u, svd, perm, sign):
    ids = torch.tensor(tokens, device="cuda").repeat(len(arms), 1)
    calls = 0
    doses = {}

    def edit(_module, args, output):
        nonlocal calls
        calls += 1
        if calls != call_index:
            return output
        query = args[0][:, -1].float()
        assert torch.equal(query, query[:1].expand_as(query))
        component = -(query[0] @ v) @ u
        rotated = component[perm] * sign
        rank_control = -svd @ query[0]
        target = component.norm()
        assert target > 0 and rank_control.norm() > 0
        rank_control = rank_control * (target / rank_control.norm())
        patched = output.clone()
        for i, shift in enumerate((component, rotated, rank_control), start=2):
            clean = output[i, -1].float()
            patched[i, -1] = clean + shift
            doses[arms[i]] = dict(
                intended=float(shift.norm()),
                realized=float((patched[i, -1].float()-clean).norm()),
            )
        return patched

    site = model.model.layers[17].self_attn.q_proj.linear
    handle = site.register_forward_hook(edit)
    try:
        state = model.model(ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        scores = model.logit_softcap(model.lm_head(state[:, -1]).float())[:, :200058]
    finally:
        handle.remove()
    assert calls == 3 and torch.equal(scores[0], scores[1])
    assert torch.isfinite(scores).all()
    probs = scores.double().log_softmax(-1)
    return scores.argmax(-1).tolist(), probs, doses


def report(rows, prompts, visit, seconds):
    indexed = {(row["root"], row["arm"]): row for row in rows}

    def compare_doses(arm, field):
        relative_errors = []
        for root in prompts:
            target = indexed[root, "bpd_zero"]["dose"][field]
            control = indexed[root, arm]["dose"][field]
            relative_errors.append(abs(control-target)/target)
        return max(relative_errors)

    def compare_logprobs(arm):
        contrasts = [indexed[root, "bpd_zero"]["clean_reference_logprob"]
                     - indexed[root, arm]["clean_reference_logprob"] for root in prompts]
        return dict(mean=sum(contrasts)/len(contrasts), higher_on_roots=sum(delta > 0 for delta in contrasts))

    arm_stats = {}
    for arm in arms:
        active = [row for row in rows if row["arm"] == arm]
        arm_stats[arm] = dict(top1_flips=sum(row["top1_flip"] for row in active),
            mean_clean_reference_logprob_delta=sum(
                row["clean_reference_logprob_delta"] for row in active
            ) / len(active))

    raw = work / f"native-visit{visit}-paired.jsonl"
    raw.write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in rows), encoding="utf-8")
    return dict(visit=visit, seconds=seconds, identity_logits_bitwise_equal=True, paired_sha256=sha(raw),
        maximum_relative_intended_mismatch={arm: compare_doses(arm, "intended") for arm in arms[3:]},
        maximum_relative_realized_mismatch={arm: compare_doses(arm, "realized") for arm in arms[3:]},
        bpd_minus_control_logprobs={arm: compare_logprobs(arm) for arm in arms[3:]},
        arms=arm_stats)


def main():
    assert torch.cuda.is_available()
    start = time.monotonic()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = Path("D:/models/inkling-2-mini") / ck.WEIGHTS
    snapshot = old / "work/bpd-site17/snapshot"
    src = old / "work/native-optimizer-fit/fit.safetensors"
    factor_hash = sha(src)
    svd_hash = sha(overlays["svd"])
    assert factor_hash == "c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3"
    assert svd_hash == "8b4d3a81c735d58ac41578b99b735eae022c4b8460959c08b2d31db802bc1951"
    stem = "model.layers.17.self_attn.q_proj.linear."
    factors = load_file(str(src), device="cuda")
    v, u = (factors[stem + k].float() for k in ("V", "U"))
    assert tuple(v.shape) == (2304, 8) and tuple(u.shape) == (8, 3072)
    svd = load_file(str(overlays["svd"]), device="cuda")[name].float()
    gen = torch.Generator().manual_seed(7124)
    perm = torch.randperm(u.shape[1], generator=gen).cuda()
    sign = (torch.randint(2, (u.shape[1],), generator=gen)*2-1).float().cuda()
    prompts = json.loads((sprint / "work/native-pilot/plan.json").read_bytes())["root_prompts"]
    token_lines = [list(map(int, row.split(","))) for row in (base / "tokens").read_text().splitlines()]
    assert len(prompts) == len(token_lines) == 8
    assert sha(tokenizer_path) == tokenizer_sha256
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert token_lines == [tokenizer.encode(text, add_special_tokens=False).ids for text in prompts.values()]

    with safe_open(weights, framework="pt", device="cpu") as shard, torch.inference_mode():
        model, packed = ck.load_model(snapshot, shard, "cuda")
        common = dict(backend="Packed-expert-offload native Transformers CUDA", k=8, site=17, 
            scope="Public development prompts, same token IDs as resident SQUID. This diagnostic uses its own native dense reference.",
            torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), packed_tensor_count=packed,
            prompt_batch_sha256=sha(base/"tokens"), tokenizer_sha256=tokenizer_sha256,
            checkpoint_sha256=ck.FILE_HASHES[ck.WEIGHTS],
            bpd_factor_sha256=factor_hash, svd_sha256=svd_hash, implementation_sha256=sha(Path(__file__)),
            checkpoint_loader_sha256=sha(Path(ck.__file__)))
        for visit in (29, 17, 41):
            begin = time.monotonic()
            rows = []
            for (root, text), tokens in zip(prompts.items(), token_lines, strict=True):
                output, probs, doses = forward(model, tokens, visits.index(visit)+1, v, u, svd, perm, sign)
                reference = output[0]
                prompt_hash = hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()
                for i, arm in enumerate(arms):
                    rows.append(dict(root=root, prompt=text, input_ids=tokens, input_ids_sha256=prompt_hash,
                        visit=visit, arm=arm, token=output[i], top_token_logprob=float(probs[i, output[i]]),
                        token_text=tokenizer.decode([output[i]], skip_special_tokens=False),
                        clean_reference_token=reference,
                        clean_reference_token_text=tokenizer.decode([reference], skip_special_tokens=False),
                        top1_flip=output[i]!=reference,
                        clean_reference_logprob=float(probs[i, reference]),
                        clean_reference_logprob_delta=float(probs[i, reference]-probs[0, reference]),
                        dose=doses.get(arm)))
                print(visit, root, output, flush=True)
            torch.cuda.synchronize()
            receipt = dict(**common, **report(rows, prompts, visit, time.monotonic()-begin),
                run_seconds_through_visit=time.monotonic()-start,
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_torch_reserved_bytes=torch.cuda.max_memory_reserved())
            target = work / f"native-visit{visit}-summary.json"
            target.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            print(json.dumps(receipt), flush=True)

if __name__ == "__main__":
    main()
