"""Cohort 1 Collector & Analyzer: Frozen nanbeige-4.2-3b-npu on AMD Ryzen AI XDNA2 NPU.

Preserves native recurrence schedule (22 layers x 2 loops = 44 visits, d=3072, rope_theta=70M).
Zero steering, zero weight edits, 0 MiB GPU VRAM (asserts torch.cuda.is_initialized() == False).
Collects 96 disjoint readout-blind calibration roots + 96 sealed evaluation roots + 8 empirical
Loop-1 perturbation enclosure roots, then runs `analyze_mature_checkpoint`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
NPU_MODELS_DIR = Path(os.environ.get("NPU_DELI_MODELS_DIR", "./npu-models"))
MODEL_DIR = NPU_MODELS_DIR / "nanbeige-4.2-3b-npu"
FLM_DIR = Path(os.environ.get("NPU_DELI_FLM_DIR", "./flm-bin/extracted"))
ENGINE_DIR = Path(os.environ.get("NPU_DELI_ENGINE_DIR", "./xdna2-deli-engine"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", str(NPU_MODELS_DIR))
os.environ.setdefault("NPU_DELI_FLM_DIR", str(FLM_DIR))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.batched_utils import left_pad_prompts  # noqa: E402
from npu_deli.deli_hooks import DeliHookBus  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from mature_intrinsic_observer import analyze_mature_checkpoint  # noqa: E402

TRUE_ID = 5702
FALSE_ID = 8457


def _collect_split_npu(
    runner: NanbeigeNPURunner,
    tok: Any,
    items: list[dict[str, Any]],
    has_gold: bool,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], float]:
    n = len(items)
    d = runner.hidden_size
    site_order = [(lp, li) for lp in range(runner.default_loops) for li in range(runner.num_layers)]
    assert len(site_order) == 44

    H_44 = np.empty((n, 44, d), dtype=np.float32)
    H_exits = np.empty((n, 2, d), dtype=np.float32)
    H_final = np.empty((n, d), dtype=np.float32)
    records: list[dict[str, Any]] = [{} for _ in range(n)]

    # Group indices by family so batch sequence lengths are tight (minimizing left-padding waste)
    by_fam: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_fam.setdefault(it["family"], []).append(idx)

    pad_id = int(tok.pad_token_id or 0)
    total_prefill_s = 0.0
    for fam, idxs in sorted(by_fam.items()):
        for start in range(0, len(idxs), batch_size):
            chunk_idxs = idxs[start : start + batch_size]
            pids = [tok.encode(items[i]["prompt"], add_special_tokens=False) for i in chunk_idxs]
            input_ids, start_pos, seq_lens = left_pad_prompts(pids, pad_token_id=pad_id)
            S = input_ids.shape[1]
            pos_grid = (torch.arange(S).unsqueeze(0) - start_pos.to(torch.long).unsqueeze(1)).clamp_min(0)

            bus = DeliHookBus()
            bus.add_capture(
                lambda s: (s.sublayer == "resid_post" and s.stage == "recurrent")
                or (s.stage == "loop_exit")
                or (s.stage == "final_norm"),
                last_token_only=True,
            )
            t0 = time.perf_counter()
            logits = runner.forward(
                input_ids,
                n_loops=runner.default_loops,
                hooks=bus,
                kv_cache=None,
                last_token_logits_only=True,
                position_ids=pos_grid,
                start_pos=start_pos,
            )[:, -1, :].float()
            dt = time.perf_counter() - t0
            total_prefill_s += dt
            assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized!"

            # Unpack 44 visits + 2 loop exits + final_norm
            for si, (lp, li) in enumerate(site_order):
                m = [v for k, v in bus.captures.items() if k.stage == "recurrent" and k.loop_idx == lp and k.layer_idx == li]
                assert len(m) == 1
                arr = m[0].float().numpy()
                for bi, orig_i in enumerate(chunk_idxs):
                    H_44[orig_i, si, :] = arr[bi]
            for lp in (0, 1):
                m = [v for k, v in bus.captures.items() if k.stage == "loop_exit" and k.loop_idx == lp]
                assert len(m) == 1
                arr = m[0].float().numpy()
                for bi, orig_i in enumerate(chunk_idxs):
                    H_exits[orig_i, lp, :] = arr[bi]
            mf = [v for k, v in bus.captures.items() if k.stage == "final_norm"]
            assert len(mf) == 1
            arr_f = mf[0].float().numpy()
            for bi, orig_i in enumerate(chunk_idxs):
                H_final[orig_i, :] = arr_f[bi]
            bus.clear_all()

            # Compute exact output confidence stats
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
                    "seq_len": int(seq_lens[bi].item()),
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
                f"  [NPU {'eval' if has_gold else 'cal'}] fam={fam} batch={start}:{start+len(chunk_idxs)} S={S} dt={dt:.2f}s",
                flush=True,
            )

    return H_44, H_exits, H_final, records, total_prefill_s


def _run_empirical_perturbation_audit_npu(
    runner: NanbeigeNPURunner,
    tok: Any,
    cal_items: list[dict[str, Any]],
    H_cal_exits: np.ndarray,
    r_ans: np.ndarray,
    n_roots: int = 8,
) -> dict[str, Any]:
    """Read-only empirical Loop-1 perturbation audit (zero weight edits) at eps_rel in {1e-3, 1e-2, 5e-2}.

    Injects a unit-normalized calibration-supported perturbation at loop_entry(loop=1) and
    measures Loop-1 output & state response to empirically audit multi-step enclosure limits!
    """
    # Calibration-supported unit direction = top principal direction of loop0_exit calibration states!
    Xc0 = H_cal_exits[:, 0, :] - np.mean(H_cal_exits[:, 0, :], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc0, full_matrices=False)
    u_dir = torch.tensor(Vt[0], dtype=torch.float32)
    u_dir = u_dir / torch.linalg.norm(u_dir)

    sub_items = cal_items[:n_roots]
    pids = [tok.encode(it["prompt"], add_special_tokens=False) for it in sub_items]
    pad_id = int(tok.pad_token_id or 0)
    input_ids, start_pos, _ = left_pad_prompts(pids, pad_token_id=pad_id)
    S = input_ids.shape[1]
    pos_grid = (torch.arange(S).unsqueeze(0) - start_pos.to(torch.long).unsqueeze(1)).clamp_min(0)

    def _run_with_eps(eps_rel: float) -> tuple[np.ndarray, np.ndarray]:
        bus = DeliHookBus()
        if eps_rel > 0.0:
            def _edit_fn(site: Any, tensor: torch.Tensor) -> torch.Tensor:
                out = tensor.clone()
                h_last = out[:, -1, :].float()
                norms = torch.linalg.norm(h_last, dim=-1, keepdim=True)
                out[:, -1, :] = (h_last + (eps_rel * norms) * u_dir.unsqueeze(0)).to(out.dtype)
                return out
            bus.add_intervention(lambda s: s.stage == "loop_entry" and s.loop_idx == 1, _edit_fn)
        bus.add_capture(lambda s: s.stage == "final_norm", last_token_only=True)
        logits = runner.forward(
            input_ids, n_loops=2, hooks=bus, kv_cache=None,
            last_token_logits_only=True, position_ids=pos_grid, start_pos=start_pos,
        )[:, -1, :].float()
        mf = [v for k, v in bus.captures.items() if k.stage == "final_norm"][0].float().numpy()
        bus.clear_all()
        diff_tf = (logits[:, TRUE_ID] - logits[:, FALSE_ID]).numpy()
        return mf, diff_tf

    t0 = time.perf_counter()
    h_base, y_base = _run_with_eps(0.0)
    by_eps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for eps in (0.001, 0.01, 0.05):
        by_eps[str(eps)] = _run_with_eps(eps)
    dt = time.perf_counter() - t0

    ratios_1e2_1e3 = []
    ratios_5e2_1e2 = []
    out_gains_1e2 = []
    flips_5e2 = 0
    per_root = []
    for i in range(n_roots):
        n0 = float(np.linalg.norm(H_cal_exits[i, 0, :]))
        dh_1e3 = float(np.linalg.norm(by_eps["0.001"][0][i] - h_base[i]))
        dh_1e2 = float(np.linalg.norm(by_eps["0.01"][0][i] - h_base[i]))
        dh_5e2 = float(np.linalg.norm(by_eps["0.05"][0][i] - h_base[i]))
        dy_1e3 = abs(float(by_eps["0.001"][1][i] - y_base[i]))
        dy_1e2 = abs(float(by_eps["0.01"][1][i] - y_base[i]))
        dy_5e2 = abs(float(by_eps["0.05"][1][i] - y_base[i]))
        r1 = dh_1e2 / max(10.0 * dh_1e3, 1e-12)
        r2 = dh_5e2 / max(5.0 * dh_1e2, 1e-12)
        ratios_1e2_1e3.append(r1)
        ratios_5e2_1e2.append(r2)
        out_gains_1e2.append(dy_1e2 / max(0.01 * n0, 1e-12))
        flip = ((by_eps["0.05"][1][i] >= 0.0) != (y_base[i] >= 0.0))
        if flip:
            flips_5e2 += 1
        per_root.append({
            "root_id": sub_items[i]["root_id"],
            "dh_l2_by_eps": [round(dh_1e3, 4), round(dh_1e2, 4), round(dh_5e2, 4)],
            "dy_logit_by_eps": [round(dy_1e3, 4), round(dy_1e2, 4), round(dy_5e2, 4)],
            "lin_ratio_1e2_vs_1e3": round(r1, 4),
            "lin_ratio_5e2_vs_1e2": round(r2, 4),
            "sign_flip_at_5e2": bool(flip),
        })

    return {
        "n_roots": n_roots,
        "perturbation_site": "loop_entry(loop=1) along top calibration-supported PC",
        "radii_rel": [0.001, 0.01, 0.05],
        "wall_s": round(dt, 2),
        "median_lin_ratio_1e2_vs_1e3": round(float(np.median(ratios_1e2_1e3)), 4),
        "median_lin_ratio_5e2_vs_1e2": round(float(np.median(ratios_5e2_1e2)), 4),
        "median_output_gain_at_1e2": round(float(np.median(out_gains_1e2)), 4),
        "sign_flips_at_5e2": flips_5e2,
        "per_root": per_root,
    }


def main() -> None:
    splits = json.loads((HERE / "sealed_splits_data.json").read_text(encoding="utf-8"))
    cal_items = splits["calibration_split_readout_blind"]
    eval_items = splits["eval_split_sealed"]

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    backend = Xdna2DeliBackend(FLM_DIR)
    runner = NanbeigeNPURunner(MODEL_DIR, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_load0
    assert not torch.cuda.is_initialized()
    print(f"Loaded nanbeige-4.2-3b-npu in {load_s:.2f}s (cuda={torch.cuda.is_initialized()})", flush=True)

    # Extract exact frozen lm_head contrast vector r_ans = W[5702] - W[8457]
    w_lm = runner.store.dequant_matrix_cpu("lm_head.weight")
    r_ans = (w_lm[TRUE_ID].float() - w_lm[FALSE_ID].float()).numpy().astype(np.float64)
    del w_lm

    H_cal_44, H_cal_exits, H_cal_final, cal_recs, t_cal_s = _collect_split_npu(runner, tok, cal_items, has_gold=False, batch_size=32)
    H_eval_44, H_eval_exits, H_eval_final, eval_recs, t_eval_s = _collect_split_npu(runner, tok, eval_items, has_gold=True, batch_size=32)

    # Verify readout parity: dot(h_final, r_ans) vs (logit_true - logit_false)
    dot_diffs = [
        abs(float(H_eval_final[i] @ r_ans) - (eval_recs[i]["logit_true"] - eval_recs[i]["logit_false"]))
        for i in range(len(eval_recs))
    ]
    print(f"Readout linear parity max_abs_diff={max(dot_diffs):.4f}, median={np.median(dot_diffs):.4f}", flush=True)

    pert_audit = _run_empirical_perturbation_audit_npu(runner, tok, cal_items, H_cal_exits, r_ans, n_roots=8)
    print(f"Perturbation audit: lin_1e2/1e3={pert_audit['median_lin_ratio_1e2_vs_1e3']}, lin_5e2/1e2={pert_audit['median_lin_ratio_5e2_vs_1e2']}", flush=True)

    cfg_sha = hashlib.sha256((MODEL_DIR / "config.json").read_bytes()).hexdigest()
    ckpt_meta = {
        "checkpoint_id": "nanbeige-4.2-3b-npu",
        "repo_id": "Nanbeige/Nanbeige4.2-3B",
        "format": "xdna2_deli_q4_1_v1 (Q4_1 weights + Q8_0 embeddings)",
        "device": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM, torch.cuda.is_initialized()=False)",
        "config_sha256": cfg_sha,
        "native_layers": runner.num_layers,
        "native_loops": runner.default_loops,
        "total_visits": runner.num_layers * runner.default_loops,
        "hidden_size": runner.hidden_size,
        "rope_theta": runner.rope_theta,
        "native_schedule_preserved": True,
        "steering_or_weight_edits": False,
        "readout_linear_parity_median_abs_diff": round(float(np.median(dot_diffs)), 5),
        "readout_linear_parity_max_abs_diff": round(float(max(dot_diffs)), 5),
    }
    latency_stats = {
        "model_load_s": round(load_s, 2),
        "cal_96_prefill_total_s": round(t_cal_s, 2),
        "eval_96_prefill_total_s": round(t_eval_s, 2),
        "prefill_ms_per_eval_root": round(1000.0 * t_eval_s / len(eval_recs), 2),
    }

    report, pf_inv, pf_rel = analyze_mature_checkpoint(
        ckpt_meta, H_cal_44, H_cal_exits, H_cal_final, H_eval_44, H_eval_exits, H_eval_final,
        r_ans, eval_recs, latency_stats, pert_audit=pert_audit,
    )
    report["eval_records_summary"] = eval_recs

    (HERE / "cohort_1_nanbeige42_npu_results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (HERE / "evalmath_c1_invariance_input.json").write_text(json.dumps(pf_inv, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (HERE / "evalmath_c1_reliability_input.json").write_text(json.dumps(pf_rel, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print("=== COHORT 1 SUMMARY ===", flush=True)
    print(json.dumps({
        "layer1_invariance": report["layer1_proven_gl3072_invariance"],
        "baseline_tristate": report["layer3_empirical_reliability"]["baseline_and_tristate"],
        "paired_vs_conf": report["layer3_empirical_reliability"]["paired_intrinsic_vs_output_margin"],
        "brier_ece": report["layer3_empirical_reliability"]["calibration_brier_ece"],
        "latency": report["latency"],
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
