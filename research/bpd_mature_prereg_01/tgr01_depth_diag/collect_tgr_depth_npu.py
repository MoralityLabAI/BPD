"""Read-only XDNA2 NPU loop-depth diagnostic for BPD-TGR-01 (0 MiB GPU VRAM).

Measures:
  1. Exact 32-root Phase-1b-matched Task-A panel at n_loops=1, 2, 3, 4:
     raw text, exact_match_raw/bal, schema_valid_raw/bal, finite_rate,
     repetition/LZ76 proxy, top1 logit, margin, entropy, loop entry/l21/exit
     norms, and cross-loop cosines.
  2. Finite-difference trajectory sensitivity G_k and per-loop multiplier g_k
     under sphere-preserving tangent perturbations (eps_rel=0.01, 0.05) across
     8 independent roots at n_loops=4 (tests delta/chaos vs bounded drift).

Provenance disclosure: uses frozen quantized proxy nanbeige-4.2-3b-npu
(Q4_1+Q8_0, rope_theta=70M), NOT Phase 1b's unsaved BF16 A0 LoRA.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
GYM_DIR = HERE.parent / "gym"
if str(GYM_DIR) not in sys.path:
    sys.path.insert(0, str(GYM_DIR))

import tasks  # noqa: E402


def first_balanced_json(text: str) -> str:
    s = text.split("<|im_end|>")[0].strip()
    start = s.find("{")
    if start < 0:
        return s
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return s[start:]


def lz76_count(seq: list[int]) -> int:
    """Exact Kaspar-Schuster LZ76 parsing complexity on token IDs."""
    n = len(seq)
    if n == 0:
        return 0
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if seq[i + k - 1] == seq[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return c


def max_consecutive_repeat(seq: list[int]) -> int:
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", ".")) / "nanbeige-4.2-3b-npu")
    ap.add_argument("--engine-dir", type=Path, default=Path(os.environ.get("NPU_DELI_ENGINE_DIR", "xdna2-deli-engine")))
    ap.add_argument("--flm-dir", type=Path, default=Path(os.environ.get("NPU_DELI_FLM_DIR", "flm-bin")))
    ap.add_argument("--models-root", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", ".")))
    ap.add_argument("--n-task-a", type=int, default=32)
    ap.add_argument("--n-sens-roots", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    args = ap.parse_args()

    os.environ["NPU_DELI_MODELS_DIR"] = str(args.models_root)
    os.environ["NPU_DELI_FLM_DIR"] = str(args.flm_dir)
    if str(args.engine_dir) not in sys.path:
        sys.path.insert(0, str(args.engine_dir))

    from transformers import AutoTokenizer
    from npu_deli.deli_hooks import DeliHookBus, make_sphere_preserving_patch
    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    backend = Xdna2DeliBackend(args.flm_dir)
    runner = NanbeigeNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=False)
    assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized!"

    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(int(im_end))

    # Exact Phase 1b Task-A slice: first 32 Task-A items of dev_pilot (strictly non-sealed!)
    dev_items = tasks.generate_split_items("dev_pilot", allow_sealed=False)
    ret_items = [it for it in dev_items if it.is_retention_task_a][: args.n_task_a]

    print(f"Loaded {args.model_dir.name} ({time.perf_counter()-t0:.2f}s); running {len(ret_items)} Task-A items x n_loops=1..4", flush=True)

    # Part 1: depth sweep (n_loops=1, 2, 3, 4)
    depth_records: list[dict[str, Any]] = []
    for nl in (1, 2, 3, 4):
        n_ok_raw = n_ok_bal = n_sc_raw = n_sc_bal = n_fin = n_json_start = 0
        t_nl = time.perf_counter()
        for idx, it in enumerate(ret_items):
            prompt = it.prompt + "<think>\n\n</think>\n\n"
            p_ids = tok.encode(prompt, add_special_tokens=False)
            bus = DeliHookBus()
            bus.add_capture(
                lambda s: (s.stage in ("loop_entry", "loop_exit")) or (s.stage == "recurrent" and s.layer_idx == runner.num_layers - 1 and s.sublayer == "resid_post"),
                last_token_only=True,
            )
            kv: dict[tuple[int, int], list] = {}
            logits_pf = runner.forward(
                torch.tensor([p_ids], dtype=torch.long),
                n_loops=nl, hooks=bus, kv_cache=kv, last_token_logits_only=True,
            )[0, -1].float()
            is_fin = bool(torch.isfinite(logits_pf).all().item())
            if is_fin:
                top2 = torch.topk(logits_pf, 2).values
                top1_val = float(top2[0].item())
                margin0 = float((top2[0] - top2[1]).item())
                lp_s = F.log_softmax(logits_pf, dim=-1)
                p = lp_s.exp()
                ent0 = float((-(p * lp_s).sum()).item())
                p1 = float(p.max().item())
                first_id = int(logits_pf.argmax().item())
            else:
                top1_val = margin0 = ent0 = p1 = float("nan")
                first_id = 0

            # Fast decode (hooks=None)
            gen_ids = [first_id]
            cur = first_id
            S = len(p_ids)
            wpos = torch.full((1,), S, dtype=torch.int32)
            spos = torch.zeros((1,), dtype=torch.int32)
            rpos = torch.full((1,), S, dtype=torch.long)
            for _step in range(1, args.max_new_tokens):
                if cur in eos_ids or not is_fin:
                    break
                vals, ids = runner.forward_decode_step_topk(
                    torch.tensor([cur], dtype=torch.long), kv, wpos, spos, rpos, n_loops=nl, top_k=2, hooks=None,
                )
                cur = int(ids[0, 0].item())
                gen_ids.append(cur)
                wpos += 1
                rpos += 1

            # Strip trailing EOS
            clean_ids: list[int] = []
            for tid in gen_ids:
                if tid in eos_ids:
                    break
                clean_ids.append(tid)
            raw_text = tok.decode(clean_ids)
            bal_text = first_balanced_json(raw_text)
            vr = tasks.verify_output(it, raw_text)
            vb = tasks.verify_output(it, bal_text)
            n_ok_raw += int(vr["exact_match"])
            n_ok_bal += int(vb["exact_match"])
            n_sc_raw += int(vr["schema_valid"])
            n_sc_bal += int(vb["schema_valid"])
            n_fin += int(is_fin)
            n_json_start += int(raw_text.lstrip().startswith("{"))

            # Boundary norms & cosines across loops
            entries = {}
            exits = {}
            l21s = {}
            for k, v in bus.captures.items():
                vec = v[0].float()
                if k.stage == "loop_entry":
                    entries[k.loop_idx] = vec
                elif k.stage == "loop_exit":
                    exits[k.loop_idx] = vec
                elif k.stage == "recurrent":
                    l21s[k.loop_idx] = vec

            entry_norms = [round(float(entries[i].norm().item()), 3) for i in range(nl)]
            l21_norms = [round(float(l21s[i].norm().item()), 3) for i in range(nl)]
            exit_norms = [round(float(exits[i].norm().item()), 3) for i in range(nl)]
            exit_cos_adj = [round(cosine(exits[i], exits[i + 1]), 5) for i in range(nl - 1)]
            exit_cos_to_embed = [round(cosine(exits[i], entries[0]), 5) for i in range(nl)]
            exit_delta_norms = [round(float((exits[i + 1] - exits[i]).norm().item()), 3) for i in range(nl - 1)]

            depth_records.append({
                "n_loops": nl,
                "item_id": it.item_id,
                "unit_id": it.unit_id,
                "family": it.family,
                "finite": is_fin,
                "exact_raw": bool(vr["exact_match"]),
                "exact_bal": bool(vb["exact_match"]),
                "schema_raw": bool(vr["schema_valid"]),
                "schema_bal": bool(vb["schema_valid"]),
                "starts_json": raw_text.lstrip().startswith("{"),
                "top1_logit": round(top1_val, 4) if is_fin else None,
                "margin0": round(margin0, 4) if is_fin else None,
                "p1": round(p1, 5) if is_fin else None,
                "entropy0": round(ent0, 4) if is_fin else None,
                "n_gen_tokens": len(clean_ids),
                "unique_tok_ratio": round(len(set(clean_ids)) / max(1, len(clean_ids)), 4),
                "lz76_ratio": round(lz76_count(clean_ids) / max(1, len(clean_ids)), 4),
                "max_consec_repeat": max_consecutive_repeat(clean_ids),
                "entry_norms": entry_norms,
                "l21_norms": l21_norms,
                "exit_norms": exit_norms,
                "exit_cos_adj": exit_cos_adj,
                "exit_cos_to_embed": exit_cos_to_embed,
                "exit_delta_norms": exit_delta_norms,
                "sample_raw_prefix": raw_text[:60] if idx < 4 else "",
            })
        print(
            f"  nl={nl} ({time.perf_counter()-t_nl:.1f}s): fin={n_fin}/{len(ret_items)} "
            f"json_start={n_json_start}/{len(ret_items)} raw_sc={n_sc_raw}/{len(ret_items)} bal_sc={n_sc_bal}/{len(ret_items)} "
            f"raw_ex={n_ok_raw}/{len(ret_items)} bal_ex={n_ok_bal}/{len(ret_items)}",
            flush=True,
        )

    # Part 2: Finite-time perturbation sensitivity (delta/chaos vs bounded off-manifold drift)
    # Apply exact sphere-preserving tangent perturbations at loop_entry(0) on 8 independent roots, unfold n_loops=4
    sens_records: list[dict[str, Any]] = []
    sens_items = ret_items[: args.n_sens_roots]
    rng = torch.Generator().manual_seed(20261223)
    print(f"Running perturbation sensitivity on {len(sens_items)} independent roots (n_loops=4, eps_rel=0.01, 0.05)...", flush=True)
    for idx, it in enumerate(sens_items):
        prompt = it.prompt + "<think>\n\n</think>\n\n"
        p_ids = tok.encode(prompt, add_special_tokens=False)
        t_in = torch.tensor([p_ids], dtype=torch.long)

        # Clean 4-loop trace
        bus_c = DeliHookBus()
        bus_c.add_capture(lambda s: s.stage in ("loop_entry", "loop_exit"), last_token_only=True)
        lg_c = runner.forward(t_in, n_loops=4, hooks=bus_c, last_token_logits_only=True)[0, -1].float()
        en_c = {k.loop_idx: v[0].float().clone() for k, v in bus_c.captures.items() if k.stage == "loop_entry"}
        ex_c = {k.loop_idx: v[0].float().clone() for k, v in bus_c.captures.items() if k.stage == "loop_exit"}
        r0 = float(en_c[0].norm().item())

        rand_dir = torch.randn(en_c[0].shape, generator=rng, dtype=torch.float32)
        for eps_rel in (0.01, 0.05):
            dose_l2 = eps_rel * r0
            patch_fn = make_sphere_preserving_patch(rand_dir, dose_l2=dose_l2, token_index=-1, name="tgr_delta_probe")
            bus_p = DeliHookBus()
            bus_p.add_intervention(lambda s: s.stage == "loop_entry" and s.loop_idx == 0, patch_fn)
            bus_p.add_capture(lambda s: s.stage in ("loop_entry", "loop_exit"), last_token_only=True)
            lg_p = runner.forward(t_in, n_loops=4, hooks=bus_p, last_token_logits_only=True)[0, -1].float()
            ex_p = {k.loop_idx: v[0].float().clone() for k, v in bus_p.captures.items() if k.stage == "loop_exit"}
            en_p = {k.loop_idx: v[0].float().clone() for k, v in bus_p.captures.items() if k.stage == "loop_entry"}
            rec_dose = float(bus_p.receipts[0].delivered_l2_mean)
            # Note: actual delivered dose is measured from receipt (or fallback diff)
            d_in = float((en_p[0] - en_c[0]).norm().item())
            if d_in < 1e-8:
                d_in = max(rec_dose, 1e-8)

            d_ex = [float((ex_p[k] - ex_c[k]).norm().item()) for k in range(4)]
            # Cumulative gain G_k = ||dx_exit_k|| / ||dx_entry_0||
            gains_cum = [round(d / d_in, 5) for d in d_ex]
            # Per-loop local multiplier g_k (exit_k / entry_k)
            d_en = [d_in] + [float((en_p[k] - en_c[k]).norm().item()) for k in range(1, 4)]
            gains_step = [round(d_ex[k] / max(d_en[k], 1e-8), 5) for k in range(4)]
            # Logit shift & cosine of perturbation vectors
            d_logit_l2 = float((lg_p - lg_c).norm().item())
            top1_flip = int(lg_p.argmax().item()) != int(lg_c.argmax().item())
            ftle_est = [round(math.log(max(g, 1e-12)), 5) for g in gains_step]
            dir_cos_adj = [round(cosine(ex_p[k] - ex_c[k], ex_p[k + 1] - ex_c[k + 1]), 5) for k in range(3)]
            sens_records.append({
                "item_id": it.item_id,
                "unit_id": it.unit_id,
                "family": it.family,
                "eps_rel": eps_rel,
                "r0_embed": round(r0, 4),
                "delivered_l2": round(d_in, 6),
                "receipt_radius_rel_err": round(float(bus_p.receipts[0].radius_rel_change_max), 8),
                "delta_exit_l2": [round(d, 5) for d in d_ex],
                "cum_gain_G_k": gains_cum,
                "step_mult_g_k": gains_step,
                "log_step_mult_ftle": ftle_est,
                "dir_cos_adj": dir_cos_adj,
                "logit_l2_shift": round(d_logit_l2, 4),
                "top1_flip": top1_flip,
            })
        print(
            f"  sens[{idx+1}/{len(sens_items)}] {it.family:26s} "
            f"G(0.01)={sens_records[-2]['cum_gain_G_k']} g(0.01)={sens_records[-2]['step_mult_g_k']}",
            flush=True,
        )

    out = {
        "schema": "BPD-TGR-01/npu-depth-diag/v1",
        "model": args.model_dir.name,
        "quantization_disclosure": "Frozen quantized proxy Q4_1+Q8_0 (rope_theta=70M); NOT Phase 1b unsaved nanbeige43-3b-bf16 A0 LoRA (rope_theta=120M).",
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sealed_splits_accessed": False,
        "n_task_a": len(ret_items),
        "n_sens_roots": len(sens_items),
        "depth_records": depth_records,
        "sensitivity_records": sens_records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    runner.close()
    print(f"DONE in {out['elapsed_s']:.2f}s; wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
