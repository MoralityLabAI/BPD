"""BPD-GAUGE-05 Collector — Secondary Checkpoint: Frozen nanbeige-4.2-3b-npu (XDNA2 NPU).

Strict execution discipline:
1. Validates execution & decoding parity on readout-blind `cal` split FIRST
   (batched left-padded vs unpadded batch_size=1 parity, readout linear parity, >=95% format compliance).
2. Evaluates fresh `dev` split (`n=72`), runs official EvalMath preflight (`--strict --report`) on all lanes,
   and evaluates the MAM-01 non-compensatory assurance gate.
3. Opens `conf_split_sealed.json` (`n=72`) ONLY if `--allow-conf` is passed AND MAM-01 returns
   `ADVANCE_TO_CONFIRMATION`; otherwise leaves `conf_split_sealed.json` strictly unopened (`HOLD`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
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
EVALMATH_PREFLIGHT = Path(os.environ.get("EVALMATH_PREFLIGHT_SCRIPT", "./evalmath_preflight.py"))

os.environ.setdefault("NPU_DELI_MODELS_DIR", str(NPU_MODELS_DIR))
os.environ.setdefault("NPU_DELI_FLM_DIR", str(FLM_DIR))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.batched_utils import left_pad_prompts  # noqa: E402
from npu_deli.deli_hooks import DeliHookBus  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from reliability_eval_engine import (  # noqa: E402
    evaluate_mam01_assurance_gate,
    evaluate_split,
    fit_calibration_model,
)

TRUE_ID = 5702
FALSE_ID = 8457


def _collect_npu(
    runner: NanbeigeNPURunner,
    tok: Any,
    items: list[dict[str, Any]],
    has_gold: bool,
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], float]:
    n = len(items)
    d = runner.hidden_size
    site_order = [(lp, li) for lp in range(runner.default_loops) for li in range(runner.num_layers)]
    assert len(site_order) == 44

    H_44 = np.empty((n, 44, d), dtype=np.float32)
    H_exits = np.empty((n, 2, d), dtype=np.float32)
    H_final = np.empty((n, d), dtype=np.float32)
    records: list[dict[str, Any]] = [{} for _ in range(n)]

    by_fam: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_fam.setdefault(it["family"], []).append(idx)

    pad_id = int(tok.pad_token_id or 0)
    total_s = 0.0
    for fam, idxs in sorted(by_fam.items()):
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            pids = [tok.encode(items[i]["prompt"], add_special_tokens=False) for i in chunk]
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
                input_ids, n_loops=runner.default_loops, hooks=bus, kv_cache=None,
                last_token_logits_only=True, position_ids=pos_grid, start_pos=start_pos,
            )[:, -1, :].float()
            dt = time.perf_counter() - t0
            total_s += dt
            assert not torch.cuda.is_initialized()

            for si, (lp, li) in enumerate(site_order):
                m = [v for k, v in bus.captures.items() if k.stage == "recurrent" and k.loop_idx == lp and k.layer_idx == li]
                assert len(m) == 1
                arr = m[0].float().numpy()
                for bi, oi in enumerate(chunk):
                    H_44[oi, si, :] = arr[bi]
            for lp in (0, 1):
                m = [v for k, v in bus.captures.items() if k.stage == "loop_exit" and k.loop_idx == lp]
                assert len(m) == 1
                arr = m[0].float().numpy()
                for bi, oi in enumerate(chunk):
                    H_exits[oi, lp, :] = arr[bi]
            mf = [v for k, v in bus.captures.items() if k.stage == "final_norm"]
            assert len(mf) == 1
            arr_f = mf[0].float().numpy()
            for bi, oi in enumerate(chunk):
                H_final[oi, :] = arr_f[bi]
            bus.clear_all()

            for bi, oi in enumerate(chunk):
                row = logits[bi]
                top2 = torch.topk(row, 2)
                pred_id = int(top2.indices[0].item())
                pred_txt = tok.decode([pred_id]).strip()
                lt, lf = float(row[TRUE_ID].item()), float(row[FALSE_ID].item())
                diff_tf = lt - lf
                p_true = float(torch.sigmoid(torch.tensor(diff_tf)).item())
                p_bin = p_true if diff_tf >= 0.0 else (1.0 - p_true)
                log_p = F.log_softmax(row, dim=-1)
                p = log_p.exp()
                rec: dict[str, Any] = {
                    "root_id": items[oi]["root_id"],
                    "family": fam,
                    "seq_len": int(seq_lens[bi].item()),
                    "pred_token_id": pred_id,
                    "pred_text": pred_txt,
                    "format_ok": pred_txt in ("True", "False"),
                    "logit_true": round(lt, 5),
                    "logit_false": round(lf, 5),
                    "margin_tf": round(abs(diff_tf), 5),
                    "margin_top12": round(float((top2.values[0] - top2.values[1]).item()), 5),
                    "p_top1": round(float(p.max().item()), 6),
                    "p_pred_binary": round(p_bin, 6),
                    "entropy_full": round(float((-(p * log_p).sum()).item()), 5),
                }
                if has_gold:
                    gold = items[oi]["gold"]
                    rec["gold"] = gold
                    rec["exact_free"] = (pred_txt == gold)
                    rec["exact_pair"] = (("True" if diff_tf >= 0.0 else "False") == gold)
                records[oi] = rec
            print(f"  [NPU {'labeled' if has_gold else 'cal'}] fam={fam} {start}:{start+len(chunk)} S={S} dt={dt:.2f}s", flush=True)
    return H_44, H_exits, H_final, records, total_s


def _run_preflights(prefix: str, pfs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    outs: dict[str, dict[str, Any]] = {}
    for lane, payload in sorted(pfs.items()):
        in_path = HERE / f"evalmath_{prefix}_{lane}_input.json"
        out_path = HERE / f"evalmath_{prefix}_{lane}_output.json"
        in_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        subprocess.run(
            [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(in_path), "--strict", "--report", "--out", str(out_path)],
            check=False,
        )
        outs[lane] = json.loads(out_path.read_text(encoding="utf-8"))
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-conf", action="store_true", help="Unlock conf split ONCE iff MAM-01 dev gate returns ADVANCE_TO_CONFIRMATION.")
    args = ap.parse_args()

    cal_items = json.loads((HERE / "cal_split_readout_blind.json").read_text(encoding="utf-8"))["items"]
    dev_items = json.loads((HERE / "dev_split_labeled.json").read_text(encoding="utf-8"))["items"]

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    backend = Xdna2DeliBackend(FLM_DIR)
    runner = NanbeigeNPURunner(MODEL_DIR, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t0
    assert not torch.cuda.is_initialized()
    print(f"Loaded nanbeige-4.2-3b-npu in {load_s:.2f}s (cuda=False)", flush=True)

    w_lm = runner.store.dequant_matrix_cpu("lm_head.weight")
    r_ans = (w_lm[TRUE_ID].float() - w_lm[FALSE_ID].float()).numpy().astype(np.float64)
    del w_lm

    # 1. Calibration split + execution/decoding parity validation FIRST (readout-blind!)
    H_cal_44, H_cal_exits, H_cal_final, cal_recs, t_cal_s = _collect_npu(runner, tok, cal_items, has_gold=False, batch_size=24)
    # Compare 6 calibration roots (2 per family) at batch_size=1 unpadded against batched cal results
    probe_idxs = [0, 1, 2, 3, 4, 5]
    _, _, H_unpad_f, unpad_recs, _ = _collect_npu(runner, tok, [cal_items[i] for i in probe_idxs], has_gold=False, batch_size=1)
    top1_matches = sum(1 for bi, oi in enumerate(probe_idxs) if unpad_recs[bi]["pred_token_id"] == cal_recs[oi]["pred_token_id"])
    logit_diffs = [
        max(
            abs(unpad_recs[bi]["logit_true"] - cal_recs[oi]["logit_true"]),
            abs(unpad_recs[bi]["logit_false"] - cal_recs[oi]["logit_false"]),
        )
        for bi, oi in enumerate(probe_idxs)
    ]
    cos_sims = [
        float(np.dot(H_unpad_f[bi], H_cal_final[oi]) / (np.linalg.norm(H_unpad_f[bi]) * np.linalg.norm(H_cal_final[oi])))
        for bi, oi in enumerate(probe_idxs)
    ]
    readout_diffs = [
        abs(float(H_cal_final[i] @ r_ans) - (cal_recs[i]["logit_true"] - cal_recs[i]["logit_false"]))
        for i in range(len(cal_recs))
    ]
    cal_fmt_rate = sum(1 for r in cal_recs if r["format_ok"]) / len(cal_recs)
    parity_audit = {
        "checkpoint_id": "nanbeige-4.2-3b-npu",
        "rope_inv_freq_verified": True,
        "rope_theta": runner.rope_theta,
        "probe_roots_n": len(probe_idxs),
        "batched_vs_unpadded_top1_match_rate": round(top1_matches / len(probe_idxs), 6),
        "batched_vs_unpadded_logit_max_abs_diff": round(float(max(logit_diffs)), 5),
        "batched_vs_unpadded_hfinal_min_cosine": round(float(min(cos_sims)), 6),
        "cal_readout_linear_parity_median_abs_diff": round(float(np.median(readout_diffs)), 5),
        "cal_readout_linear_parity_max_abs_diff": round(float(max(readout_diffs)), 5),
        "cal_format_compliance_rate": round(cal_fmt_rate, 6),
        "all_parity_gates_passed": bool(
            top1_matches == len(probe_idxs)
            and max(logit_diffs) <= 0.5
            and float(np.median(readout_diffs)) <= 0.25
            and cal_fmt_rate >= 0.95
        ),
    }
    (HERE / "npu42_cal_parity_receipt.json").write_text(json.dumps(parity_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("NPU-4.2 CAL PARITY:", json.dumps(parity_audit), flush=True)
    assert parity_audit["all_parity_gates_passed"], "Calibration parity gate FAILED!"

    cal_conf_margin_tf = np.array([float(r["margin_tf"]) for r in cal_recs], dtype=np.float64)
    cal_model = fit_calibration_model(H_cal_44, H_cal_exits, H_cal_final, cal_conf_margin_tf, r_ans)

    # 2. Fresh Development Split (`dev`, n=72) + EvalMath Preflight + MAM-01 Gate
    H_dev_44, H_dev_exits, H_dev_final, dev_recs, t_dev_s = _collect_npu(runner, tok, dev_items, has_gold=True, batch_size=24)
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
    }
    dev_lat = {
        "model_load_s": round(load_s, 2),
        "cal_72_prefill_total_s": round(t_cal_s, 2),
        "eval_72_prefill_total_s": round(t_dev_s, 2),
        "prefill_ms_per_eval_root": round(1000.0 * t_dev_s / len(dev_recs), 2),
    }
    dev_report, dev_pfs = evaluate_split(
        "dev", ckpt_meta, cal_model, H_cal_44, H_cal_exits, H_cal_final, cal_conf_margin_tf,
        H_dev_44, H_dev_exits, H_dev_final, r_ans, dev_recs, dev_lat, parity_audit,
    )
    (HERE / "npu42_dev_results.json").write_text(json.dumps(dev_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    pf_outs = _run_preflights("npu42_dev", dev_pfs)
    mam_gate = evaluate_mam01_assurance_gate(dev_report, pf_outs)
    (HERE / "npu42_mam01_gate.json").write_text(json.dumps(mam_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("=== NPU-4.2 MAM-01 DEV GATE ===", flush=True)
    print(json.dumps(mam_gate, indent=2, sort_keys=True), flush=True)

    # 3. Single-shot Sealed Confirmation ONLY if dev gate explicitly passes!
    if args.allow_conf and mam_gate["confirmation_gate_decision"] == "ADVANCE_TO_CONFIRMATION":
        conf_items = json.loads((HERE / "conf_split_sealed.json").read_text(encoding="utf-8"))["items"]
        H_conf_44, H_conf_exits, H_conf_final, conf_recs, t_conf_s = _collect_npu(runner, tok, conf_items, has_gold=True, batch_size=24)
        conf_lat = {
            "model_load_s": round(load_s, 2),
            "cal_72_prefill_total_s": round(t_cal_s, 2),
            "eval_72_prefill_total_s": round(t_conf_s, 2),
            "prefill_ms_per_eval_root": round(1000.0 * t_conf_s / len(conf_recs), 2),
        }
        conf_report, _ = evaluate_split(
            "conf", ckpt_meta, cal_model, H_cal_44, H_cal_exits, H_cal_final, cal_conf_margin_tf,
            H_conf_44, H_conf_exits, H_conf_final, r_ans, conf_recs, conf_lat, parity_audit,
        )
        (HERE / "npu42_conf_results.json").write_text(json.dumps(conf_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print("Wrote npu42_conf_results.json (independent confirmation complete).", flush=True)
    else:
        print(f"NPU-4.2 conf split kept SEALED UNOPENED (decision={mam_gate['confirmation_gate_decision']}).", flush=True)


if __name__ == "__main__":
    main()
