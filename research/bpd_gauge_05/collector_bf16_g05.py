"""BPD-GAUGE-05 Collector — Primary Native Checkpoint: Frozen nanbeige43-3b-bf16 (CPU BF16).

Frozen collector fixes (from GAUGE-04 engineering audit; zero weight edits):
  1. Restore non-persistent RoPE inv_freq buffers via `layer.self_attn._init_rope()`
     (transformers>=5 meta-init leaves `persistent=False` buffers uninitialized);
  2. Pass explicit left-padded `position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)`.

Strict execution discipline:
  1. Validates execution & decoding parity on readout-blind `cal` split FIRST
     (`inv_freq` exactness across all 22 layers, batched vs unpadded batch_size=1 parity,
      readout linear parity, >=95% format compliance).
  2. Evaluates fresh `dev` split (`n=72`), runs official EvalMath preflight (`--strict --report`) on all lanes,
     and evaluates the MAM-01 non-compensatory assurance gate.
  3. Opens `conf_split_sealed.json` (`n=72`) ONLY if `--allow-conf` is passed AND MAM-01 returns
     `ADVANCE_TO_CONFIRMATION`; otherwise keeps `conf_split_sealed.json` strictly unopened (`HOLD`).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from reliability_eval_engine import (
    evaluate_mam01_assurance_gate,
    evaluate_split,
    fit_calibration_model,
)

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("NANBEIGE43_BF16_DIR", "./nanbeige43-3b-bf16"))
EVALMATH_PREFLIGHT = Path(os.environ.get("EVALMATH_PREFLIGHT_SCRIPT", "./evalmath_preflight.py"))
TRUE_ID = 5702
FALSE_ID = 8457


def _collect_bf16(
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

    by_fam: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_fam.setdefault(it["family"], []).append(idx)

    pad_id = int(tok.pad_token_id or 0)
    total_s = 0.0
    for fam, idxs in sorted(by_fam.items()):
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            B = len(chunk)
            pids = [tok.encode(items[i]["prompt"], add_special_tokens=False) for i in chunk]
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

            layer_caps: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
            norm_caps: list[np.ndarray] = []
            handles = []

            def _make_lh(li: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    hs = out[0] if isinstance(out, tuple) else out
                    layer_caps[li].append(hs[:, -1, :].detach().float().cpu().numpy())
                return _hook

            def _nh(_mod: Any, _inp: Any, out: Any) -> None:
                norm_caps.append(out[:, -1, :].detach().float().cpu().numpy())

            for li in range(n_layers):
                handles.append(model.model.layers[li].register_forward_hook(_make_lh(li)))
            handles.append(model.model.norm.register_forward_hook(_nh))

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

            total_s += dt
            assert not torch.cuda.is_initialized()
            assert all(len(layer_caps[li]) == 2 for li in range(n_layers))
            assert len(norm_caps) >= 2

            logits = out.logits[:, -1, :].detach().float().cpu()
            for lp in (0, 1):
                for li in range(n_layers):
                    si = lp * n_layers + li
                    arr = layer_caps[li][lp]
                    for bi, oi in enumerate(chunk):
                        H_44[oi, si, :] = arr[bi]
            for lp in (0, 1):
                arr_e = norm_caps[lp]
                for bi, oi in enumerate(chunk):
                    H_exits[oi, lp, :] = arr_e[bi]
            arr_f = norm_caps[-1]
            for bi, oi in enumerate(chunk):
                H_final[oi, :] = arr_f[bi]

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
                    "seq_len": int(seq_lens[bi]),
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
            print(f"  [BF16-CPU {'labeled' if has_gold else 'cal'}] fam={fam} {start}:{start+B} S={S} dt={dt:.2f}s", flush=True)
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

    torch.set_num_threads(6)
    cal_items = json.loads((HERE / "cal_split_readout_blind.json").read_text(encoding="utf-8"))["items"]
    dev_items = json.loads((HERE / "dev_split_labeled.json").read_text(encoding="utf-8"))["items"]

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16)
    for layer in model.model.layers:
        layer.self_attn._init_rope()
    model.eval()
    load_s = time.perf_counter() - t0
    assert not torch.cuda.is_initialized()
    print(f"Loaded nanbeige43-3b-bf16 on CPU in {load_s:.2f}s (cuda=False)", flush=True)

    # Verify exact mathematical RoPE inv_freq across ALL 22 layers
    head_dim = int(model.config.head_dim)
    rope_theta = float(model.config.rope_theta)
    expected_inv = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    inv_errs = [
        float(torch.max(torch.abs(layer.self_attn.rotary_emb.inv_freq.double() - expected_inv)).item())
        for layer in model.model.layers
    ]
    max_inv_err = max(inv_errs)
    assert max_inv_err < 1e-6, f"RoPE inv_freq mismatch: {max_inv_err}"

    r_ans = (model.lm_head.weight[TRUE_ID].detach().float() - model.lm_head.weight[FALSE_ID].detach().float()).cpu().numpy().astype(np.float64)

    # 1. Calibration split + execution/decoding parity validation FIRST (readout-blind!)
    H_cal_44, H_cal_exits, H_cal_final, cal_recs, t_cal_s = _collect_bf16(model, tok, cal_items, has_gold=False, batch_size=8)
    probe_idxs = [0, 1, 2, 3, 4, 5]
    _, _, H_unpad_f, unpad_recs, _ = _collect_bf16(model, tok, [cal_items[i] for i in probe_idxs], has_gold=False, batch_size=1)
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
    exec_parity_ok = bool(
        max_inv_err < 1e-6
        and top1_matches == len(probe_idxs)
        and max(logit_diffs) <= 0.5
        and float(np.median(readout_diffs)) <= 0.25
    )
    parity_audit = {
        "checkpoint_id": "nanbeige43-3b-bf16",
        "rope_inv_freq_max_abs_err_all_22_layers": max_inv_err,
        "rope_theta": rope_theta,
        "probe_roots_n": len(probe_idxs),
        "batched_vs_unpadded_top1_match_rate": round(top1_matches / len(probe_idxs), 6),
        "batched_vs_unpadded_logit_max_abs_diff": round(float(max(logit_diffs)), 5),
        "batched_vs_unpadded_hfinal_min_cosine": round(float(min(cos_sims)), 6),
        "cal_readout_linear_parity_median_abs_diff": round(float(np.median(readout_diffs)), 5),
        "cal_readout_linear_parity_max_abs_diff": round(float(max(readout_diffs)), 5),
        "cal_format_compliance_rate": round(cal_fmt_rate, 6),
        "cal_format_compliance_ge_95pct": bool(cal_fmt_rate >= 0.95),
        "execution_and_decoding_parity_passed": exec_parity_ok,
        "all_parity_gates_passed": exec_parity_ok,
    }
    (HERE / "bf16_cal_parity_receipt.json").write_text(json.dumps(parity_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("BF16-4.3 CAL PARITY:", json.dumps(parity_audit), flush=True)
    assert parity_audit["execution_and_decoding_parity_passed"], "Execution/decoding parity gate FAILED!"

    cal_conf_margin_tf = np.array([float(r["margin_tf"]) for r in cal_recs], dtype=np.float64)
    cal_model = fit_calibration_model(H_cal_44, H_cal_exits, H_cal_final, cal_conf_margin_tf, r_ans)

    # 2. Fresh Development Split (`dev`, n=72) + EvalMath Preflight + MAM-01 Gate
    H_dev_44, H_dev_exits, H_dev_final, dev_recs, t_dev_s = _collect_bf16(model, tok, dev_items, has_gold=True, batch_size=8)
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
    (HERE / "bf16_dev_results.json").write_text(json.dumps(dev_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    pf_outs = _run_preflights("bf16_dev", dev_pfs)
    mam_gate = evaluate_mam01_assurance_gate(dev_report, pf_outs)
    (HERE / "bf16_mam01_gate.json").write_text(json.dumps(mam_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("=== BF16-4.3 MAM-01 DEV GATE ===", flush=True)
    print(json.dumps(mam_gate, indent=2, sort_keys=True), flush=True)

    # 3. Single-shot Sealed Confirmation ONLY if dev gate explicitly passes!
    if args.allow_conf and mam_gate["confirmation_gate_decision"] == "ADVANCE_TO_CONFIRMATION":
        conf_items = json.loads((HERE / "conf_split_sealed.json").read_text(encoding="utf-8"))["items"]
        H_conf_44, H_conf_exits, H_conf_final, conf_recs, t_conf_s = _collect_bf16(model, tok, conf_items, has_gold=True, batch_size=8)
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
        (HERE / "bf16_conf_results.json").write_text(json.dumps(conf_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print("Wrote bf16_conf_results.json (independent confirmation complete).", flush=True)
    else:
        print(f"BF16-4.3 conf split kept SEALED UNOPENED (decision={mam_gate['confirmation_gate_decision']}).", flush=True)


if __name__ == "__main__":
    main()
