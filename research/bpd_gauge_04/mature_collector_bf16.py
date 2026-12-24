"""Cohort 2 Collector & Analyzer: Frozen unquantized nanbeige43-3b-bf16 on CPU.

Strictly separate checkpoint analysis (NEVER pooled with Cohort 1 nanbeige-4.2-3b-npu!).
Preserves native recurrence schedule (22 layers x 2 loops = 44 visits, d=3072, rope_theta=120M).
Zero steering, zero weight edits, 0 MiB GPU VRAM (asserts torch.cuda.is_initialized() == False).
Uses read-only PyTorch forward hooks on `model.model.layers[0..21]` and `model.model.norm` to
capture all 44 native visits + both loop exits + final_norm on 64 disjoint cal + 64 sealed eval roots.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mature_intrinsic_observer import analyze_mature_checkpoint

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("NANBEIGE43_BF16_DIR", "./nanbeige43-3b-bf16"))
TRUE_ID = 5702
FALSE_ID = 8457


def _collect_split_bf16(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    has_gold: bool,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], float]:
    n = len(items)
    d = int(model.config.hidden_size)
    n_layers = int(model.config.num_hidden_layers)
    n_loops = int(model.config.num_loops)
    assert n_layers == 22 and n_loops == 2

    H_44 = np.empty((n, 44, d), dtype=np.float32)
    H_exits = np.empty((n, 2, d), dtype=np.float32)
    H_final = np.empty((n, d), dtype=np.float32)
    records: list[dict[str, Any]] = [{} for _ in range(n)]

    # Group by family so sequence lengths are tight
    by_fam: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_fam.setdefault(it["family"], []).append(idx)

    pad_id = int(tok.pad_token_id or 0)
    total_prefill_s = 0.0

    for fam, idxs in sorted(by_fam.items()):
        for start in range(0, len(idxs), batch_size):
            chunk_idxs = idxs[start : start + batch_size]
            B = len(chunk_idxs)
            pids = [tok.encode(items[i]["prompt"], add_special_tokens=False) for i in chunk_idxs]
            S = max(len(p) for p in pids)
            input_ids = torch.full((B, S), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((B, S), dtype=torch.long)
            seq_lens = []
            for bi, p in enumerate(pids):
                L = len(p)
                seq_lens.append(L)
                input_ids[bi, S - L :] = torch.tensor(p, dtype=torch.long)
                attn_mask[bi, S - L :] = 1
            pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)

            # Register read-only forward hooks capturing last-token hidden state on every pass
            layer_caps: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
            norm_caps: list[np.ndarray] = []
            handles = []

            def _make_layer_hook(li: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    hs = out[0] if isinstance(out, tuple) else out
                    layer_caps[li].append(hs[:, -1, :].detach().float().cpu().numpy())
                return _hook

            def _norm_hook(_mod: Any, _inp: Any, out: Any) -> None:
                norm_caps.append(out[:, -1, :].detach().float().cpu().numpy())

            for li in range(n_layers):
                handles.append(model.model.layers[li].register_forward_hook(_make_layer_hook(li)))
            handles.append(model.model.norm.register_forward_hook(_norm_hook))

            try:
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        use_cache=False,
                    )
                dt = time.perf_counter() - t0
            finally:
                for h in handles:
                    h.remove()

            total_prefill_s += dt
            assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized!"
            assert all(len(layer_caps[li]) == 2 for li in range(n_layers)), (
                f"Expected 2 loop calls per layer, got {[len(x) for x in layer_caps[:4]]}"
            )
            assert len(norm_caps) >= 2, f"Expected >=2 norm calls (loop0 + loop1), got {len(norm_caps)}"

            logits = out.logits[:, -1, :].detach().float().cpu()
            for lp in (0, 1):
                for li in range(n_layers):
                    si = lp * n_layers + li
                    arr = layer_caps[li][lp]
                    for bi, orig_i in enumerate(chunk_idxs):
                        H_44[orig_i, si, :] = arr[bi]
            for lp in (0, 1):
                arr_e = norm_caps[lp]
                for bi, orig_i in enumerate(chunk_idxs):
                    H_exits[orig_i, lp, :] = arr_e[bi]
            arr_f = norm_caps[-1]
            for bi, orig_i in enumerate(chunk_idxs):
                H_final[orig_i, :] = arr_f[bi]

            for bi, orig_i in enumerate(chunk_idxs):
                row = logits[bi]
                top2 = torch.topk(row, 2)
                pred_id = int(top2.indices[0].item())
                pred_txt = tok.decode([pred_id]).strip()
                lt = float(row[TRUE_ID].item())
                lf = float(row[FALSE_ID].item())
                diff_tf = lt - lf
                p_true_bin = float(torch.sigmoid(torch.tensor(diff_tf)).item())
                p_pred_bin = p_true_bin if diff_tf >= 0.0 else (1.0 - p_true_bin)
                log_p = F.log_softmax(row, dim=-1)
                p = log_p.exp()
                p_top1 = float(p.max().item())
                ent = float((-(p * log_p).sum()).item())
                rec: dict[str, Any] = {
                    "root_id": items[orig_i]["root_id"],
                    "family": fam,
                    "seq_len": int(seq_lens[bi]),
                    "pred_token_id": pred_id,
                    "pred_text": pred_txt,
                    "format_ok": pred_txt in ("True", "False"),
                    "logit_true": round(lt, 5),
                    "logit_false": round(lf, 5),
                    "margin_tf": round(abs(diff_tf), 5),
                    "margin_top12": round(float((top2.values[0] - top2.values[1]).item()), 5),
                    "p_top1": round(p_top1, 6),
                    "p_pred_binary": round(p_pred_bin, 6),
                    "entropy_full": round(ent, 5),
                }
                if has_gold:
                    gold = items[orig_i]["gold"]
                    rec["gold"] = gold
                    rec["exact_free"] = (pred_txt == gold)
                    rec["exact_pair"] = (("True" if diff_tf >= 0.0 else "False") == gold)
                records[orig_i] = rec

            print(
                f"  [BF16-CPU {'eval' if has_gold else 'cal'}] fam={fam} batch={start}:{start+B} S={S} dt={dt:.2f}s",
                flush=True,
            )

    return H_44, H_exits, H_final, records, total_prefill_s


def main() -> None:
    torch.set_num_threads(6)
    splits = json.loads((HERE / "sealed_splits_data.json").read_text(encoding="utf-8"))
    cal_items = splits["calibration_split_readout_blind"][:64]
    eval_items = splits["eval_split_sealed"][:64]

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16)
    # Restore non-persistent RoPE inv_freq buffers (transformers>=5 meta-init leaves persistent=False buffers uninitialized).
    for layer in model.model.layers:
        layer.self_attn._init_rope()
    assert abs(float(model.model.layers[0].self_attn.rotary_emb.inv_freq[0].item()) - 1.0) < 1e-6
    model.eval()
    load_s = time.perf_counter() - t_load0
    assert not torch.cuda.is_initialized()
    print(f"Loaded nanbeige43-3b-bf16 on CPU in {load_s:.2f}s (cuda={torch.cuda.is_initialized()})", flush=True)

    r_ans = (model.lm_head.weight[TRUE_ID].detach().float() - model.lm_head.weight[FALSE_ID].detach().float()).cpu().numpy().astype(np.float64)

    H_cal_44, H_cal_exits, H_cal_final, _, t_cal_s = _collect_split_bf16(model, tok, cal_items, has_gold=False, batch_size=8)
    H_eval_44, H_eval_exits, H_eval_final, eval_recs, t_eval_s = _collect_split_bf16(model, tok, eval_items, has_gold=True, batch_size=8)

    dot_diffs = [
        abs(float(H_eval_final[i] @ r_ans) - (eval_recs[i]["logit_true"] - eval_recs[i]["logit_false"]))
        for i in range(len(eval_recs))
    ]
    print(f"BF16 readout linear parity max_abs_diff={max(dot_diffs):.5f}, median={np.median(dot_diffs):.5f}", flush=True)

    cfg_sha = hashlib.sha256((MODEL_DIR / "config.json").read_bytes()).hexdigest()
    ckpt_meta = {
        "checkpoint_id": "nanbeige43-3b-bf16",
        "repo_id": "Nanbeige/Nanbeige4.3-3B (local frozen BF16 safetensors)",
        "format": "bfloat16_safetensors",
        "device": "CPU only (0 MiB GPU VRAM, torch.cuda.is_initialized()=False)",
        "config_sha256": cfg_sha,
        "native_layers": int(model.config.num_hidden_layers),
        "native_loops": int(model.config.num_loops),
        "total_visits": int(model.config.num_hidden_layers) * int(model.config.num_loops),
        "hidden_size": int(model.config.hidden_size),
        "rope_theta": int(model.config.rope_theta),
        "native_schedule_preserved": True,
        "steering_or_weight_edits": False,
        "readout_linear_parity_median_abs_diff": round(float(np.median(dot_diffs)), 5),
        "readout_linear_parity_max_abs_diff": round(float(max(dot_diffs)), 5),
    }
    latency_stats = {
        "model_load_s": round(load_s, 2),
        "cal_64_prefill_total_s": round(t_cal_s, 2),
        "eval_64_prefill_total_s": round(t_eval_s, 2),
        "prefill_ms_per_eval_root": round(1000.0 * t_eval_s / len(eval_recs), 2),
    }

    report, pf_inv, pf_rel = analyze_mature_checkpoint(
        ckpt_meta, H_cal_44, H_cal_exits, H_cal_final, H_eval_44, H_eval_exits, H_eval_final,
        r_ans, eval_recs, latency_stats, pert_audit=None,
    )
    report["eval_records_summary"] = eval_recs

    (HERE / "cohort_2_nanbeige43_bf16_results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (HERE / "evalmath_c2_invariance_input.json").write_text(json.dumps(pf_inv, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (HERE / "evalmath_c2_reliability_input.json").write_text(json.dumps(pf_rel, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print("=== COHORT 2 (BF16) SUMMARY ===", flush=True)
    print(json.dumps({
        "layer1_invariance": report["layer1_proven_gl3072_invariance"],
        "baseline_tristate": report["layer3_empirical_reliability"]["baseline_and_tristate"],
        "paired_vs_conf": report["layer3_empirical_reliability"]["paired_intrinsic_vs_output_margin"],
        "brier_ece": report["layer3_empirical_reliability"]["calibration_brier_ece"],
        "latency": report["latency"],
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
