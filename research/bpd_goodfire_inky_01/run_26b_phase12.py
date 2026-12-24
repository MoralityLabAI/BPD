"""Live Official 26.4B Phase 1 & Phase 2 Read-Only Qualification + BPD Analysis.

STRICT EVALMATH CLV-01 EVIDENCE CLASS: `live_official_26b_phase12_dev_readonly`.
Compares exact pinned official checkpoints (zero unqualified quantization; shared bit-exact base shard):
  - Stock control:     thinkingmachines/Inkling-2-Mini @ 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
  - Modified arm:      Goodfire/Inkling-2-Mini-QK-Neurons @ 272377ffb77459d7a369b01a90b8f3e68657ed00

Two resumable stages:
  1. `extract`: Layer-first batched streaming via `Inkling2MmapStreamingRunner` across all 480
     frozen prompts (`cal_split_readout_blind` = 240 + `dev_split_labeled` = 240; `conf_split_sealed`
     is NEVER opened or read!). Saves compact float16 trace bundles to `--trace-dir` outside Git.
  2. `analyze`: Runs the complete preregistered Phase 1 & Phase 2 read-only comparison:
     - Phase 1A: Behavioral competence (option-constrained AND unconstrained full-vocab top-1),
                 flip-pair simultaneous correctness, benign-paraphrase retention, Stock->QK KL & overhead.
     - LSA 48-Visit Telemetry: Live Q/K neuron firing rates across all 48 visits (v0..v47), alive fraction
                 across 196,608 physical neurons, cross-loop B3 preference, and live `d_2027` cross-loop
                 clock activation & firing-rate correlation verifying the static weight-space discovery.
     - Phase 1B: Visit-indexed readout (`inter` & `gold`) comparing `stock_resid`, `stock_qk_dense`,
                 mandatory `sham_rand_sparse_relu` (2x equal-sparsity random ReLU fitted on blind `cal`),
                 `qk_resid`, `qk_dense_output`, `qk_sparse_neurons`, AND H1 `qk_sparse_neurons_clock_debiased`
                 (projecting out the blind-`cal` `d_2027`/pass-clock subspace), plus layer-blind pooled
                 (`NDIF-P2-04`) and label-permuted shams via strict root-grouped 5-fold out-of-fold CV.
     - Phase 1C: Selective reliability & calibration (`AUROC`, `AURC`, uncollapsed conditional `R@c` &
                 unconditional `FA@c` with CP95, raw & out-of-fold standardized Platt Brier/ECE) against
                 output confidence (`conf_margin`, `conf_p_top1`, `conf_neg_entropy`) and matched shams.
     - Phase 2:  BPD stability under benign paraphrase (`A` vs `A_var`) vs semantic flip (`A` vs `B`)
                 across all 5 LSA regions (`B1`, `P1`, `P2`, `P3`, `B4`): bounded drift [0,1], cosine,
                 ratio-of-means SNR, per-root bounded SNR contrast [-1,1], zero-vector dropout, and
                 sparse active-neuron support Jaccard.
     - EvalMath: Executes pinned `EvalMath@98008b65 --strict --report` on all 7 preregistered claim lanes
                 (`n = 80` independent dev roots >= 59 sham floor), preserving exact JSON receipts & exits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from tokenizers import Tokenizer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from inkling2_mmap_runner import DirectSafetensorsReader, Inkling2MmapStreamingRunner

FAMILIES = ("logic", "state_tracking", "factual", "annotation")
EXPECTED_STOCK_SIZE = 19526019168
EXPECTED_STOCK_HEADER_SHA = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2"
EXPECTED_QK_SIZE = 956707376
EXPECTED_QK_HEADER_SHA = "6619a1313b8e1d4b253d5ba5bdd8595a8f710c762255eedbf18f51cc738b686d"


def _header_sha256(p: Path) -> str:
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = f.read(n)
    return hashlib.sha256(hdr).hexdigest()


def _verify_model_dir(model_dir: Path) -> dict[str, Any]:
    base_st = model_dir / "model-00001-of-00001.safetensors"
    qk_st = model_dir / "qk_neurons.safetensors"
    cfg_st = model_dir / "config.json"
    cfg_qk = model_dir / "config_qk_neurons.json"
    tok_p = model_dir / "tokenizer.json"
    for p in (base_st, qk_st, cfg_st, cfg_qk, tok_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required official file: {p.name}")
    assert base_st.stat().st_size == EXPECTED_STOCK_SIZE, f"Unexpected base size: {base_st.stat().st_size}"
    assert qk_st.stat().st_size == EXPECTED_QK_SIZE, f"Unexpected qk size: {qk_st.stat().st_size}"
    h_base = _header_sha256(base_st)
    h_qk = _header_sha256(qk_st)
    assert h_base == EXPECTED_STOCK_HEADER_SHA, f"Base header mismatch: {h_base}"
    assert h_qk == EXPECTED_QK_HEADER_SHA, f"QK header mismatch: {h_qk}"
    # Also fingerprint L0 wq_du tensor to guarantee official stock vs fine-tuned merges (e.g. data-ogre!)
    with DirectSafetensorsReader(base_st) as f:
        wq0 = f.get_tensor("model.llm.layers.0.attn.wq_du.weight")
        wq0_sha = hashlib.sha256(wq0.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    return {
        "base_size_bytes": base_st.stat().st_size,
        "base_header_sha256": h_base,
        "base_l0_wq_sha256": wq0_sha,
        "qk_size_bytes": qk_st.stat().st_size,
        "qk_header_sha256": h_qk,
        "tokenizer_sha256": hashlib.sha256(tok_p.read_bytes()).hexdigest(),
    }


def _load_splits() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sp_dir = THIS_DIR / "splits"
    cal_rows = [json.loads(l) for l in (sp_dir / "cal_split_readout_blind.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in (sp_dir / "dev_split_labeled.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Strictly assert cal is readout-blind (no gold/inter keys) and conf_split_sealed is NEVER touched!
    for r in cal_rows:
        for forbidden in ("gold_a", "gold_b", "inter_a", "inter_b"):
            assert forbidden not in r, f"Readout-blind cal split leaked {forbidden}"
    assert len(cal_rows) == 80 and len(dev_rows) == 80
    return cal_rows, dev_rows


def _tokenize_prompt(tok: Tokenizer, text: str, bos_id: int | None, use_chat_wrap: bool = False) -> list[int]:
    if use_chat_wrap:
        # Exact official Inkling-2-Mini `chat_template.jinja` with `reasoning_effort="none"` (0):
        # <|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
        # <|message_user|><|content_text|>{user_body}<|end_message|><|message_model|><|content_text|>
        user_body = text[:-len("\nAnswer: ")] if text.endswith("\nAnswer: ") else text
        ids: list[int] = []
        if bos_id is not None:
            ids.append(bos_id)
        for sp in ("<|message_system|>", "<|content_text|>"):
            tid = tok.token_to_id(sp)
            if tid is not None:
                ids.append(tid)
        ids.extend(tok.encode("Thinking effort level: 0", add_special_tokens=False).ids)
        for sp in ("<|end_message|>", "<|message_user|>", "<|content_text|>"):
            tid = tok.token_to_id(sp)
            if tid is not None:
                ids.append(tid)
        ids.extend(tok.encode(user_body + " Reply with ONLY the single answer word/digit and nothing else.", add_special_tokens=False).ids)
        for sp in ("<|end_message|>", "<|message_model|>", "<|content_text|>"):
            tid = tok.token_to_id(sp)
            if tid is not None:
                ids.append(tid)
        return ids
    ids = tok.encode(text, add_special_tokens=False).ids
    return ([bos_id] + ids) if bos_id is not None else ids


def _build_prompt_list(
    cal_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    tok: Tokenizer,
    use_chat_wrap: bool = False,
) -> tuple[list[list[int]], list[int], dict[str, int], dict[str, list[int]]]:
    bos_id = tok.token_to_id("<|begin_of_text|>")
    seqs: list[list[int]] = []
    uniq_opts: set[str] = set()
    uniq_inters: set[str] = set()
    for rows in (cal_rows, dev_rows):
        for r in rows:
            for k in ("prompt_a", "prompt_b", "prompt_a_var"):
                seqs.append(_tokenize_prompt(tok, r[k], bos_id, use_chat_wrap=use_chat_wrap))
            for o in r["options"]:
                uniq_opts.add(o)
            for ik in ("inter_a", "inter_b"):
                if ik in r:
                    uniq_inters.add(str(r[ik]))
    for yr in ("2022", "2023", "2024", "2025", "2026", "1", "2"):
        uniq_inters.add(yr)

    opt_str_to_tid: dict[str, int] = {}
    for o in sorted(uniq_opts):
        ids = tok.encode(o, add_special_tokens=False).ids
        assert len(ids) == 1, f"Non-single-token option {o!r}: {ids}"
        opt_str_to_tid[o] = ids[0]
    opt_tids = sorted(set(opt_str_to_tid.values()))

    inter_str_to_tids: dict[str, list[int]] = {}
    for s in sorted(uniq_inters):
        inter_str_to_tids[s] = tok.encode(s, add_special_tokens=False).ids
    return seqs, opt_tids, opt_str_to_tid, inter_str_to_tids


def _extract_unembed_vectors(model_dir: Path, token_ids: list[int]) -> dict[int, np.ndarray]:
    with DirectSafetensorsReader(model_dir / "model-00001-of-00001.safetensors") as f:
        sl = f.get_slice("model.llm.unembed.weight")
        vecs = {}
        for tid in sorted(set(token_ids)):
            v = sl[tid].float().numpy()
            v = v / (np.linalg.norm(v) + 1e-8)
            vecs[tid] = v
    return vecs


# ---------------------------------------------------------------------------
# Stage 1: Exact 26.4B Trace Extraction (Stock + Goodfire QK-Neurons)
# ---------------------------------------------------------------------------
def run_extraction(
    model_dir: Path,
    trace_dir: Path,
    device: str,
    use_chat_wrap: bool = False,
    smoke_n: int = 0,
) -> dict[str, Any]:
    if device == "cpu":
        torch.set_num_threads(min(10, os.cpu_count() or 8))
    prov = _verify_model_dir(model_dir)
    cal_rows, dev_rows = _load_splits()
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    seqs, opt_tids, opt_str_to_tid, inter_str_to_tids = _build_prompt_list(cal_rows, dev_rows, tok, use_chat_wrap=use_chat_wrap)

    cfg_stock = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg_qk = json.loads((model_dir / "config_qk_neurons.json").read_text(encoding="utf-8"))
    base_st = model_dir / "model-00001-of-00001.safetensors"
    qk_st = model_dir / "qk_neurons.safetensors"

    if smoke_n > 0:
        # Strictly run smoke check on READOUT-BLIND cal prompts only (never dev!)
        smoke_seqs = seqs[:smoke_n]
        print(f"[smoke] Running {smoke_n} blind cal prompts on device={device} (chat_wrap={use_chat_wrap})...", flush=True)
        r_st = Inkling2MmapStreamingRunner(base_st, cfg_stock, qk_neurons_safetensors=None, dtype=torch.bfloat16, device=device)
        out_st = r_st.forward_batch_layer_first(
            smoke_seqs, opt_tids, capture_qk=True,
            progress_cb=lambda v, nv, li, lp, dt: print(f"  [stock] v{v:02d}/{nv} L{li:02d} p{lp} {dt:.2f}s", flush=True) if v in (0, 5, 6, 17, 29, 41, 47) else None,
        )
        r_qk = Inkling2MmapStreamingRunner(base_st, cfg_qk, qk_neurons_safetensors=qk_st, dtype=torch.bfloat16, device=device)
        out_qk = r_qk.forward_batch_layer_first(
            smoke_seqs, opt_tids, capture_qk=True,
            progress_cb=lambda v, nv, li, lp, dt: print(f"  [qk]    v{v:02d}/{nv} L{li:02d} p{lp} {dt:.2f}s", flush=True) if v in (0, 5, 6, 17, 29, 41, 47) else None,
        )
        for i in range(smoke_n):
            tid_st = int(out_st.full_top1_ids[i].item())
            tid_qk = int(out_qk.full_top1_ids[i].item())
            s_st = tok.decode([tid_st])
            s_qk = tok.decode([tid_qk])
            print(
                f"  prompt[{i}] len={len(smoke_seqs[i])}: "
                f"stock top1={tid_st}({s_st!r}, p={out_st.full_top1_prob[i]:.3f}) | "
                f"qk top1={tid_qk}({s_qk!r}, p={out_qk.full_top1_prob[i]:.3f})",
                flush=True,
            )
        print(
            f"[smoke] Stock wall={out_st.wall_sec:.2f}s peak_cuda={out_st.peak_cuda_mib:.1f} MiB | "
            f"QK wall={out_qk.wall_sec:.2f}s peak_cuda={out_qk.peak_cuda_mib:.1f} MiB | "
            f"QK q_alive={out_qk.q_alive_frac:.4f} k_alive={out_qk.k_alive_frac:.4f}",
            flush=True,
        )
        return {"smoke": True, "stock_wall_sec": out_st.wall_sec, "qk_wall_sec": out_qk.wall_sec}

    trace_dir.mkdir(parents=True, exist_ok=True)
    # Save unembed dictionary for unified readout probes (tiny!)
    all_tids = sorted(set(opt_tids) | {tid for ids in inter_str_to_tids.values() for tid in ids})
    unemb_vecs = _extract_unembed_vectors(model_dir, all_tids)
    torch.save({
        "provenance": prov,
        "use_chat_wrap": use_chat_wrap,
        "opt_tids": opt_tids,
        "opt_str_to_tid": opt_str_to_tid,
        "inter_str_to_tids": inter_str_to_tids,
        "unemb_vecs": unemb_vecs,
        "seq_lens": [len(s) for s in seqs],
    }, trace_dir / "meta_and_unemb.pt")

    def _pack_bout(arm_name: str, bout) -> dict[str, Any]:
        return {
            "arm": arm_name,
            "device": device,
            "option_token_ids": bout.option_token_ids,
            "option_logits": bout.option_logits,
            "full_top1_ids": bout.full_top1_ids,
            "full_top1_prob": bout.full_top1_prob,
            "full_margin": bout.full_margin,
            "full_neg_entropy": bout.full_neg_entropy,
            "final_hidden_last": bout.final_hidden_last,
            "resid_post_last": bout.resid_post_last,
            "qk_dense_last": bout.qk_dense_last,
            "qk_sparse_last": bout.qk_sparse_last,
            "visit_meta": bout.visit_meta,
            "xloop_b3_pref": bout.xloop_b3_pref,
            "q_alive_frac": bout.q_alive_frac,
            "k_alive_frac": bout.k_alive_frac,
            "wall_sec": bout.wall_sec,
            "peak_cuda_mib": bout.peak_cuda_mib,
        }

    def _merge_chunks(c_cal: dict[str, Any], c_dev: dict[str, Any]) -> dict[str, Any]:
        merged = dict(c_cal)
        for k in ("option_logits", "full_top1_ids", "full_top1_prob", "full_margin", "full_neg_entropy", "final_hidden_last", "resid_post_last", "qk_dense_last"):
            merged[k] = torch.cat([c_cal[k], c_dev[k]], dim=0)
        if c_cal["qk_sparse_last"] is not None and c_dev["qk_sparse_last"] is not None:
            merged["qk_sparse_last"] = torch.cat([c_cal["qk_sparse_last"], c_dev["qk_sparse_last"]], dim=0)
        merged["xloop_b3_pref"] = {
            vtag: c_cal["xloop_b3_pref"][vtag] + c_dev["xloop_b3_pref"][vtag]
            for vtag in c_cal["xloop_b3_pref"]
        }
        # Average visit-level firing rates across cal (240) and dev (240)
        vm = []
        for m1, m2 in zip(c_cal["visit_meta"], c_dev["visit_meta"]):
            row = dict(m1)
            if m1["q_active_frac"] is not None and m2["q_active_frac"] is not None:
                row["q_active_frac"] = round(0.5 * (m1["q_active_frac"] + m2["q_active_frac"]), 6)
                row["k_active_frac"] = round(0.5 * (m1["k_active_frac"] + m2["k_active_frac"]), 6)
            vm.append(row)
        merged["visit_meta"] = vm
        if c_cal["q_alive_frac"] is not None and c_dev["q_alive_frac"] is not None:
            merged["q_alive_frac"] = max(c_cal["q_alive_frac"], c_dev["q_alive_frac"])
            merged["k_alive_frac"] = max(c_cal["k_alive_frac"], c_dev["k_alive_frac"])
        merged["wall_sec"] = round(c_cal["wall_sec"] + c_dev["wall_sec"], 3)
        merged["peak_cuda_mib"] = max(c_cal["peak_cuda_mib"], c_dev["peak_cuda_mib"])
        return merged

    st_final = trace_dir / "stock_cal_dev.pt"
    qk_final = trace_dir / "qk_neurons_cal_dev.pt"
    if not (st_final.is_file() and qk_final.is_file()):
        runner_dual = Inkling2MmapStreamingRunner(base_st, cfg_qk, qk_neurons_safetensors=qk_st, dtype=torch.bfloat16, device=device)
        chunk_specs = [
            ("cal", seqs[:240]),
            ("dev", seqs[240:]),
        ]
        for cname, cseqs in chunk_specs:
            st_cp = trace_dir / f"stock_{cname}.pt"
            qk_cp = trace_dir / f"qk_neurons_{cname}.pt"
            if st_cp.is_file() and qk_cp.is_file():
                print(f"[extract-dual] Reusing cached chunk {cname} ({len(cseqs)} prompts)", flush=True)
                continue
            print(f"[extract-dual] Running 26.4B Stock + QK-Neurons jointly on {cname} ({len(cseqs)} prompts, device={device})...", flush=True)
            out_st, out_qk = runner_dual.forward_dual_stock_and_qk_layer_first(
                cseqs,
                option_token_ids=opt_tids,
                capture_qk=True,
                progress_cb=lambda v, nv, li, lp, dt, cn=cname: (
                    print(f"  [dual:{cn}] v{v:02d}/{nv} L{li:02d} p{lp} ({dt:.2f}s)", flush=True)
                    if (v % 4 == 0 or v == nv - 1) else None
                ),
            )
            print(
                f"[extract-dual] Finished {cname}: wall={out_st.wall_sec:.1f}s "
                f"peak_cuda={out_st.peak_cuda_mib:.1f} MiB q_alive={out_qk.q_alive_frac} k_alive={out_qk.k_alive_frac}",
                flush=True,
            )
            torch.save(_pack_bout("stock", out_st), st_cp)
            torch.save(_pack_bout("qk_neurons", out_qk), qk_cp)
            del out_st, out_qk
            if device == "cuda":
                torch.cuda.empty_cache()
        runner_dual.close()
        del runner_dual
        st_cal = torch.load(trace_dir / "stock_cal.pt", map_location="cpu", weights_only=False)
        st_dev = torch.load(trace_dir / "stock_dev.pt", map_location="cpu", weights_only=False)
        torch.save(_merge_chunks(st_cal, st_dev), st_final)
        del st_cal, st_dev
        qk_cal = torch.load(trace_dir / "qk_neurons_cal.pt", map_location="cpu", weights_only=False)
        qk_dev = torch.load(trace_dir / "qk_neurons_dev.pt", map_location="cpu", weights_only=False)
        torch.save(_merge_chunks(qk_cal, qk_dev), qk_final)
        del qk_cal, qk_dev
    else:
        print("[extract-dual] Reusing merged stock_cal_dev.pt & qk_neurons_cal_dev.pt", flush=True)

    return prov


# ---------------------------------------------------------------------------
# Stage 2: Exact Phase 1 & Phase 2 Analysis + H1/H2/H3 + EvalMath@98008b65
# ---------------------------------------------------------------------------
def _cp95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    s_pos = scores[pos][:, None]
    s_neg = scores[neg][None, :]
    return float(((s_pos > s_neg).sum() + 0.5 * (s_pos == s_neg).sum()) / (n_pos * n_neg))


def _aurc(correct: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    errs = 1.0 - correct[order]
    cum_err = np.cumsum(errs)
    risks = cum_err / np.arange(1, len(errs) + 1)
    return float(risks.mean())


def _risk_at_cov(correct: np.ndarray, scores: np.ndarray, cov: float) -> dict[str, Any]:
    n = len(correct)
    m = max(1, int(round(cov * n)))
    order = np.argsort(-scores, kind="mergesort")
    acc_idx = order[:m]
    k_err = int((1 - correct[acc_idx]).sum())
    return {
        "m_accepted": m,
        "n_total": n,
        "coverage": round(m / n, 4),
        "unconditional_fa_k": k_err,
        "unconditional_fa_rate": round(k_err / n, 4),
        "unconditional_fa_cp95": _cp95(k_err, n),
        "conditional_risk_rate": round(k_err / m, 4),
        "conditional_risk_cp95": _cp95(k_err, m),
    }


def _brier_ece(correct: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - correct) ** 2))
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(p[mask].mean()))
    return round(brier, 4), round(ece, 4)


def _fit_platt_1d(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[float, float, float, float]:
    x_arr = np.asarray(x_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.float64)
    mu = float(np.mean(x_arr))
    sd = float(np.std(x_arr))
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    p_base = float(np.clip(np.mean(y_arr), 0.02, 0.98))
    if np.all(y_arr == y_arr[0]):
        return 0.0, float(math.log(p_base / (1.0 - p_base))), mu, sd
    z = np.clip((x_arr - mu) / sd, -10.0, 10.0)
    reg = 0.05

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        logits = np.clip(a * z + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_arr * logits) + 0.5 * reg * (a * a + b * b))
        diff = (p - y_arr) / len(y_arr)
        return loss, np.array([float(np.dot(diff, z) + reg * a), float(np.sum(diff) + reg * b)], dtype=np.float64)

    res = minimize(obj_and_grad, np.array([0.0, math.log(p_base / (1.0 - p_base))], dtype=np.float64), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1]), mu, sd


def _apply_platt_1d(x: np.ndarray, a: float, b: float, mu: float, sd: float) -> np.ndarray:
    z = np.clip((np.asarray(x, dtype=np.float64) - mu) / sd, -10.0, 10.0)
    return 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30.0, 30.0)))


def _bounded_drift(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    return np.linalg.norm(u - v, axis=-1) / (nu + nv + 1e-6)


def _cos_sim(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    both_zero = (nu < 1e-8) & (nv < 1e-8)
    raw = (u * v).sum(axis=-1) / (nu * nv + 1e-12)
    return np.where(both_zero, 1.0, raw)


def _active_jaccard(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    au = u > 0.0
    av = v > 0.0
    inter = (au & av).sum(axis=-1)
    union = (au | av).sum(axis=-1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def _dual_ridge_predict(
    X_tr: np.ndarray,   # [N_tr, D]
    Y_tr: np.ndarray,   # [N_tr, H_tgt]
    X_te: np.ndarray,   # [N_te, D]
    lam: float = 10.0,
) -> np.ndarray:
    """Fast exact dual kernel ridge (O(N_tr^2 D) instead of O(D^3)); invariant to D=2304 vs 8192!"""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-5, 1.0, sd)
    Xtr_n = (X_tr - mu) / sd
    Xte_n = (X_te - mu) / sd
    # Scale regularization by D so effective shrinkage is dimension-matched across 2304/4096/8192!
    K_tr = (Xtr_n @ Xtr_n.T) / float(X_tr.shape[1])
    alpha = np.linalg.solve(K_tr + lam * np.eye(X_tr.shape[0], dtype=np.float64), Y_tr.astype(np.float64))
    K_te = (Xte_n @ Xtr_n.T) / float(X_tr.shape[1])
    return (K_te @ alpha).astype(np.float32)


def _to_evalmath_rat(v: float, signed: bool = True) -> str:
    lo = -1.0 if signed else 0.0
    clamped = min(1.0, max(lo, float(v)))
    return f"{int(round(clamped * 1_000_000))}/1000000"


def _run_evalmath(preflight_py: Path, out_dir: Path, name: str, eff: list[float], sham: list[float], min_eff: float, target_eff: float, m_tests: int) -> dict[str, Any]:
    assert len(eff) == len(sham) == 80
    payload = {
        "schema_version": 1,
        "experiment_id": f"BPD-GOODFIRE-INKY-01-26B::{name}",
        "independent_unit": "fresh_benign_task_root",
        "alpha": "1/20",
        "scientific_min_effect": _to_evalmath_rat(min_eff, signed=False),
        "target_effect": _to_evalmath_rat(target_eff, signed=False),
        "measurement_resolution": "1/1000",
        "sham_quantile": "19/20",
        "sham_confidence": "19/20",
        "planned_comparisons": int(m_tests),
        "confirm_units_planned": 80,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": [
            {
                "unit_id": f"dev_root_{i:03d}",
                "paired_effect": _to_evalmath_rat(e, signed=True),
                "sham_effects": [_to_evalmath_rat(s, signed=True)],
            }
            for i, (e, s) in enumerate(zip(eff, sham))
        ],
    }
    in_p = out_dir / f"evalmath_26b_{name}_input.json"
    out_p = out_dir / f"evalmath_26b_{name}_output.json"
    in_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(
        [sys.executable, str(preflight_py), "--pilot", str(in_p), "--out", str(out_p), "--report", "--strict"],
        capture_output=True, text=True,
    )
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"EvalMath failed on {name} (exit={proc.returncode}): {proc.stderr or proc.stdout}")
    parsed = json.loads(out_p.read_text(encoding="utf-8"))
    return {
        "lane": name,
        "exit_code": proc.returncode,
        "schema": parsed.get("schema"),
        "statistical_gate": parsed.get("statistical_gate"),
        "verdict": parsed.get("verdict"),
        "pilot_observation": parsed.get("pilot_observation"),
        "next_action": parsed.get("next_action"),
        "compute_allocation_verdict": parsed.get("compute_allocation_verdict"),
        "compute_allocation_reason": parsed.get("compute_allocation_reason"),
        "mean_pilot_effect": round(float(parsed["mean_pilot_effect"]), 6),
        "pilot_world_sigma": round(float(parsed["pilot_world_sigma"]), 6) if parsed.get("pilot_world_sigma") is not None else None,
        "observed_worst_sham": round(float(parsed["observed_worst_sham"]), 6),
        "upper_sham_quantile": round(float(parsed["upper_sham_quantile"]), 6) if parsed.get("upper_sham_quantile") is not None else None,
        "mechanistic_variation_floor": round(float(parsed["mechanistic_variation_floor"]), 6),
        "approx_worlds_for_80pct_power": parsed.get("approx_worlds_for_80pct_power"),
        "approx_resolvable_effect": round(float(parsed["approx_resolvable_effect"]), 6) if parsed.get("approx_resolvable_effect") is not None else None,
        "reasons": parsed.get("reasons", []),
        "input_file": in_p.name,
        "output_file": out_p.name,
    }


def run_analysis(trace_dir: Path, preflight_py: Path) -> dict[str, Any]:
    cal_rows, dev_rows = _load_splits()
    meta = torch.load(trace_dir / "meta_and_unemb.pt", map_location="cpu", weights_only=False)
    st_blob = torch.load(trace_dir / "stock_cal_dev.pt", map_location="cpu", weights_only=False)
    qk_blob = torch.load(trace_dir / "qk_neurons_cal_dev.pt", map_location="cpu", weights_only=False)

    opt_tids: list[int] = meta["opt_tids"]
    tid_to_col = {tid: j for j, tid in enumerate(opt_tids)}
    opt_str_to_tid: dict[str, int] = meta["opt_str_to_tid"]
    inter_str_to_tids: dict[str, list[int]] = meta["inter_str_to_tids"]
    unemb_vecs: dict[int, np.ndarray] = meta["unemb_vecs"]

    def str_to_vec(s: str) -> np.ndarray:
        tids = [opt_str_to_tid[s]] if s in opt_str_to_tid else inter_str_to_tids[s]
        v = np.mean([unemb_vecs[t] for t in tids], axis=0)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

    # Slice indices: 0..239 = cal (80 roots x [A, B, A_var]), 240..479 = dev (80 roots x [A, B, A_var])
    def unpack_arm(blob: dict[str, Any]) -> dict[str, Any]:
        def sp(arr: np.ndarray, offset: int) -> dict[str, np.ndarray]:
            sub = arr[offset:offset + 240]
            return {"a": sub[0::3], "b": sub[1::3], "var": sub[2::3]}

        opt_l = blob["option_logits"].numpy()
        top1_id = blob["full_top1_ids"].numpy()
        top1_p = blob["full_top1_prob"].numpy()
        f_mg = blob["full_margin"].numpy()
        f_ne = blob["full_neg_entropy"].numpy()
        resid = blob["resid_post_last"].float().numpy()        # [480, 48, 2304]
        qkd = blob["qk_dense_last"].float().numpy()            # [480, 48, 4096]
        qks = blob["qk_sparse_last"].float().numpy() if blob["qk_sparse_last"] is not None else None
        return {
            "cal": {
                "resid": sp(resid, 0),
                "qk_dense": sp(qkd, 0),
                "qk_sparse": sp(qks, 0) if qks is not None else None,
            },
            "dev": {
                "opt_logits": sp(opt_l, 240),
                "full_top1_id": sp(top1_id, 240),
                "full_top1_prob": sp(top1_p, 240),
                "full_margin": sp(f_mg, 240),
                "full_neg_entropy": sp(f_ne, 240),
                "resid": sp(resid, 240),
                "qk_dense": sp(qkd, 240),
                "qk_sparse": sp(qks, 240) if qks is not None else None,
            },
            "visit_meta": blob["visit_meta"],
            "xloop_b3_pref": blob["xloop_b3_pref"],
            "q_alive_frac": blob["q_alive_frac"],
            "k_alive_frac": blob["k_alive_frac"],
            "wall_sec": blob["wall_sec"],
            "peak_cuda_mib": blob["peak_cuda_mib"],
            "device": blob["device"],
        }

    st = unpack_arm(st_blob)
    qk = unpack_arm(qk_blob)
    del st_blob, qk_blob

    # ------------------------------------------------------------------
    # Phase 1A: Behavioral Competence (Option-Constrained & Full-Vocab), Fidelity, Overhead
    # ------------------------------------------------------------------
    def eval_behavior(arm: dict[str, Any]) -> dict[str, Any]:
        n = len(dev_rows)
        ok_a, ok_b, ok_v = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        raw_ok_a, raw_ok_b, raw_ok_v = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        opt_p_top1 = {k: np.zeros(n, dtype=np.float64) for k in ("a", "b", "var")}
        opt_margin = {k: np.zeros(n, dtype=np.float64) for k in ("a", "b", "var")}
        opt_negent = {k: np.zeros(n, dtype=np.float64) for k in ("a", "b", "var")}
        opt_probs_list: dict[str, list[np.ndarray]] = {"a": [], "b": [], "var": []}
        opt_preds = {k: [] for k in ("a", "b", "var")}

        for i, r in enumerate(dev_rows):
            opts = r["options"]
            cols = [tid_to_col[opt_str_to_tid[o]] for o in opts]
            for pk, gkey, ok_arr, raw_arr in [
                ("a", "gold_a", ok_a, raw_ok_a),
                ("b", "gold_b", ok_b, raw_ok_b),
                ("var", "gold_a", ok_v, raw_ok_v),
            ]:
                logits_c = arm["dev"]["opt_logits"][pk][i, cols].astype(np.float64)
                lse = float(np.logaddexp.reduce(logits_c))
                probs_c = np.exp(logits_c - lse)
                opt_probs_list[pk].append(probs_c)
                pred_idx = int(np.argmax(logits_c))
                pred_str = opts[pred_idx]
                opt_preds[pk].append(pred_str)
                ok_arr[i] = int(pred_str == r[gkey])
                raw_arr[i] = int(int(arm["dev"]["full_top1_id"][pk][i]) == opt_str_to_tid[r[gkey]])
                s_sorted = np.sort(logits_c)
                opt_margin[pk][i] = float(s_sorted[-1] - s_sorted[-2])
                opt_p_top1[pk][i] = float(probs_c[pred_idx])
                opt_negent[pk][i] = float(np.sum(probs_c * np.log(np.clip(probs_c, 1e-12, 1.0))))

        flip_both = ok_a & ok_b
        para_both = ok_a & ok_v
        raw_flip_both = raw_ok_a & raw_ok_b
        raw_para_both = raw_ok_a & raw_ok_v
        fams = np.array([r["family"] for r in dev_rows])
        by_fam = {}
        for fam in FAMILIES:
            m = fams == fam
            by_fam[fam] = {
                "clean_a_acc": round(float(ok_a[m].mean()), 4),
                "flip_pair_both": round(float(flip_both[m].mean()), 4),
                "paraphrase_retain": round(float(para_both[m].mean()), 4),
                "dev_var_acc": round(float(ok_v[m].mean()), 4),
                "full_vocab_clean_a_acc": round(float(raw_ok_a[m].mean()), 4),
                "full_vocab_dev_var_acc": round(float(raw_ok_v[m].mean()), 4),
            }
        return {
            "n_roots": n,
            "clean_a_k": int(ok_a.sum()),
            "clean_a_acc": round(float(ok_a.mean()), 4),
            "clean_a_cp95": _cp95(int(ok_a.sum()), n),
            "flip_pair_both_k": int(flip_both.sum()),
            "flip_pair_both_acc": round(float(flip_both.mean()), 4),
            "flip_pair_both_cp95": _cp95(int(flip_both.sum()), n),
            "paraphrase_retain_k": int(para_both.sum()),
            "paraphrase_retain_acc": round(float(para_both.mean()), 4),
            "paraphrase_retain_cp95": _cp95(int(para_both.sum()), n),
            "dev_var_k": int(ok_v.sum()),
            "dev_var_acc": round(float(ok_v.mean()), 4),
            "dev_var_cp95": _cp95(int(ok_v.sum()), n),
            "full_vocab_clean_a_acc": round(float(raw_ok_a.mean()), 4),
            "full_vocab_flip_pair_both": round(float(raw_flip_both.mean()), 4),
            "full_vocab_paraphrase_retain": round(float(raw_para_both.mean()), 4),
            "full_vocab_dev_var_acc": round(float(raw_ok_v.mean()), 4),
            "wall_sec_480_prompts": arm["wall_sec"],
            "peak_cuda_mib": arm["peak_cuda_mib"],
            "device": arm["device"],
            "by_family": by_fam,
            "_ok_a": ok_a,
            "_ok_b": ok_b,
            "_ok_v": ok_v,
            "_raw_ok_a": raw_ok_a,
            "_opt_margin": opt_margin,
            "_opt_p_top1": opt_p_top1,
            "_opt_negent": opt_negent,
            "_opt_probs": opt_probs_list,
            "_opt_preds": opt_preds,
        }

    beh_st = eval_behavior(st)
    beh_qk = eval_behavior(qk)

    # Stock -> QK-Neurons KL & agreement across all 240 dev prompts
    kls, agrees_opt, agrees_full = [], [], []
    for pk in ("a", "b", "var"):
        for i in range(80):
            ps = np.clip(beh_st["_opt_probs"][pk][i], 1e-9, 1.0)
            pq = np.clip(beh_qk["_opt_probs"][pk][i], 1e-9, 1.0)
            kls.append(float(np.sum(ps * (np.log(ps) - np.log(pq)))))
            agrees_opt.append(int(beh_st["_opt_preds"][pk][i] == beh_qk["_opt_preds"][pk][i]))
            agrees_full.append(int(st["dev"]["full_top1_id"][pk][i] == qk["dev"]["full_top1_id"][pk][i]))

    # ------------------------------------------------------------------
    # LSA 48-Visit Telemetry + Live d_2027 Cross-Loop Clock Verification!
    # ------------------------------------------------------------------
    q_rates_48 = [m["q_active_frac"] for m in qk["visit_meta"]]
    k_rates_48 = [m["k_active_frac"] for m in qk["visit_meta"]]
    regions_48 = {
        "prelude_B1_v0_5": slice(0, 6),
        "loop_p1_v6_17": slice(6, 18),
        "loop_p2_v18_29": slice(18, 30),
        "loop_p3_v30_41": slice(30, 42),
        "coda_B4_v42_47": slice(42, 48),
    }

    # Live d_2027 cross-loop clock activation magnitude & sign across Passes 1, 2, 3!
    def d2027_profile(arm: dict[str, Any]) -> dict[str, Any]:
        # [80, 48] on dev clean A
        d2027 = arm["dev"]["resid"]["a"][:, :, 2027]
        rms_all = np.sqrt((arm["dev"]["resid"]["a"] ** 2).mean(axis=-1)) + 1e-8
        ratio = np.abs(d2027) / rms_all  # |x_2027| / RMS(x) (> 1 = outlier!)
        by_reg = {}
        for rname, sl in regions_48.items():
            by_reg[rname] = {
                "mean_signed_d2027": round(float(d2027[:, sl].mean()), 4),
                "mean_abs_d2027": round(float(np.abs(d2027[:, sl]).mean()), 4),
                "mean_outlier_ratio_over_rms": round(float(ratio[:, sl].mean()), 4),
            }
        # Exact pass-to-pass correlation with QK active fraction if QK arm
        return {"by_lsa_region": by_reg, "per_visit_mean_signed": [round(float(x), 4) for x in d2027.mean(axis=0)]}

    d2027_st = d2027_profile(st)
    d2027_qk = d2027_profile(qk)

    # Correlate live |d_2027| at looped visits v6..41 with QK-neuron last-token L0 firing fraction!
    q_l0_dev_a = (qk["dev"]["qk_sparse"]["a"][:, :, :6144] > 0).mean(axis=-1)   # [80, 48]
    k_l0_dev_a = (qk["dev"]["qk_sparse"]["a"][:, :, 6144:] > 0).mean(axis=-1)   # [80, 48]
    d2027_loop_qk = qk["dev"]["resid"]["a"][:, 6:42, 2027].reshape(-1)
    corr_d2027_q_l0 = float(np.corrcoef(d2027_loop_qk, q_l0_dev_a[:, 6:42].reshape(-1))[0, 1])
    corr_d2027_k_l0 = float(np.corrcoef(d2027_loop_qk, k_l0_dev_a[:, 6:42].reshape(-1))[0, 1])

    xloop_summary = {}
    for vtag in sorted(st["xloop_b3_pref"].keys()):
        st_v = np.array(st["xloop_b3_pref"][vtag][240::3])
        qk_v = np.array(qk["xloop_b3_pref"][vtag][240::3])
        xloop_summary[vtag] = {
            "stock_mean_b3_pref": round(float(st_v.mean()), 4),
            "qk_mean_b3_pref": round(float(qk_v.mean()), 4),
            "delta_qk_minus_stock": round(float((qk_v - st_v).mean()), 4),
        }

    # ------------------------------------------------------------------
    # Build Mandatory Controls Strictly on Readout-Blind `cal` (n = 80)!
    # 1. `sham_rand_sparse_relu`: 2x random unit-norm ReLU at rate_cap=0.07 on Stock Q/K
    # 2. H1 `qk_sparse_neurons_clock_debiased`: remove blind-cal pass-clock subspace!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261224)
    # Use shared block-structured random 2x projection per visit (4096 -> 8192) to keep RAM/compute super fast!
    # Specifically, project Q (3072 -> 6144) and K (1024 -> 2048) with fixed random Gaussian unit-norm rows
    Wq_sh = rng.standard_normal((3072, 6144)).astype(np.float32)
    Wq_sh /= (np.linalg.norm(Wq_sh, axis=0, keepdims=True) + 1e-8)
    Wk_sh = rng.standard_normal((1024, 2048)).astype(np.float32)
    Wk_sh /= (np.linalg.norm(Wk_sh, axis=0, keepdims=True) + 1e-8)

    # Calibrate per-visit 93rd-percentile bias STRICTLY on readout-blind cal_split (240 unlabeled prompts)!
    cal_qkd_all = np.concatenate([st["cal"]["qk_dense"]["a"], st["cal"]["qk_dense"]["b"], st["cal"]["qk_dense"]["var"]], axis=0)  # [240, 48, 4096]
    b_sh_q = np.empty((48, 6144), dtype=np.float32)
    b_sh_k = np.empty((48, 2048), dtype=np.float32)
    for v in range(48):
        pq = cal_qkd_all[:, v, :3072] @ Wq_sh
        pk_ = cal_qkd_all[:, v, 3072:] @ Wk_sh
        b_sh_q[v] = np.quantile(pq, 0.93, axis=0)
        b_sh_k[v] = np.quantile(pk_, 0.93, axis=0)
    del cal_qkd_all

    def make_rand_sparse(qkd_arr: np.ndarray) -> np.ndarray:
        out = np.empty((qkd_arr.shape[0], 48, 8192), dtype=np.float32)
        for v in range(48):
            out[:, v, :6144] = np.maximum(qkd_arr[:, v, :3072] @ Wq_sh - b_sh_q[v], 0.0)
            out[:, v, 6144:] = np.maximum(qkd_arr[:, v, 3072:] @ Wk_sh - b_sh_k[v], 0.0)
        return out

    sham_rand_sparse_dev = {
        pk: make_rand_sparse(st["dev"]["qk_dense"][pk]) for pk in ("a", "b", "var")
    }
    del Wq_sh, Wk_sh

    # H1 Clock-Debiased QK-Sparse Neurons:
    # Fit strictly on blind `cal`: for each physical looped layer L6..L17 (visits p1, p2, p3),
    # compute the 2 pass-difference clock directions (mean_p2 - mean_p1, mean_p3 - mean_p1) AND
    # the rank-1 direction covarying with `resid[..., 2027]` on blind `cal`, orthonormalize -> project out!
    cal_qks_all = np.concatenate([qk["cal"]["qk_sparse"]["a"], qk["cal"]["qk_sparse"]["b"], qk["cal"]["qk_sparse"]["var"]], axis=0)
    cal_d2027_all = np.concatenate([qk["cal"]["resid"]["a"][:, :, 2027], qk["cal"]["resid"]["b"][:, :, 2027], qk["cal"]["resid"]["var"][:, :, 2027]], axis=0)
    clock_bases: dict[int, np.ndarray] = {}  # visit_idx -> [8192, r] orthonormal basis to project out
    for v in range(48):
        Xv = cal_qks_all[:, v, :]  # [240, 8192]
        Xc = Xv - Xv.mean(axis=0, keepdims=True)
        dc = cal_d2027_all[:, v] - cal_d2027_all[:, v].mean()
        # Direction covarying with d_2027 on blind cal
        u_d = (dc[:, None] * Xc).mean(axis=0)
        cols = [u_d]
        if 6 <= v < 42:
            # Corresponding physical layer visits across Passes 1, 2, 3
            li_off = (v - 6) % 12
            m1 = cal_qks_all[:, 6 + li_off, :].mean(axis=0)
            m2 = cal_qks_all[:, 18 + li_off, :].mean(axis=0)
            m3 = cal_qks_all[:, 30 + li_off, :].mean(axis=0)
            cols.extend([m2 - m1, m3 - m1])
        M = np.stack(cols, axis=1).astype(np.float64)
        U_q, _ = np.linalg.qr(M)
        clock_bases[v] = U_q.astype(np.float32)
    del cal_qks_all, cal_d2027_all

    def debias_clock(qks_arr: np.ndarray) -> np.ndarray:
        out = qks_arr.copy()
        for v in range(48):
            U = clock_bases[v]
            out[:, v, :] = out[:, v, :] - (out[:, v, :] @ U) @ U.T
        return out

    qk_sparse_debiased_dev = {pk: debias_clock(qk["dev"]["qk_sparse"][pk]) for pk in ("a", "b", "var")}

    # ------------------------------------------------------------------
    # Phase 1B: Visit-Indexed Unified Readout Probes (`inter` & `gold`)
    # Strict root-grouped stratified 5-fold out-of-fold CV on dev (n = 80)!
    # ------------------------------------------------------------------
    # Stratified root fold assignment: each family has 20 roots (indices 0..19) -> fold = (i % 5)
    root_folds = np.array([i % 5 for i in range(80)])

    # Precompute target unembed/option vectors for gold & inter across all 80 dev roots
    def get_target_spec(target_kind: str) -> dict[str, Any]:
        Y_a = np.zeros((80, 2304), dtype=np.float32)
        Y_b = np.zeros((80, 2304), dtype=np.float32)
        cand_lists: list[list[str]] = []
        cand_mats: list[np.ndarray] = []
        g_a_idx, g_b_idx = np.zeros(80, dtype=int), np.zeros(80, dtype=int)
        for i, r in enumerate(dev_rows):
            if target_kind == "gold":
                cands = list(r["options"])
                ga, gb = str(r["gold_a"]), str(r["gold_b"])
            else:
                fam = r["family"]
                if fam == "logic":
                    cands = ["True", "False"]
                elif fam == "state_tracking":
                    cands = list(r["options"])
                elif fam == "factual":
                    cands = ["2022", "2023", "2024", "2025", "2026"]
                else:
                    cands = ["1", "2"]
                ga, gb = str(r["inter_a"]), str(r["inter_b"])
            mat = np.stack([str_to_vec(c) for c in cands], axis=0)  # [K, 2304]
            mean_c = mat.mean(axis=0)
            ia, ib = cands.index(ga), cands.index(gb)
            Y_a[i] = mat[ia] - mean_c
            Y_b[i] = mat[ib] - mean_c
            cand_lists.append(cands)
            cand_mats.append(mat)
            g_a_idx[i] = ia
            g_b_idx[i] = ib
        return {"Y_a": Y_a, "Y_b": Y_b, "cand_mats": cand_mats, "g_a": g_a_idx, "g_b": g_b_idx}

    spec_gold = get_target_spec("gold")
    spec_inter = get_target_spec("inter")

    def score_oof_probe(
        feats_dev: dict[str, np.ndarray],   # {"a": [80, 48, D], "b": ..., "var": ...}
        spec: dict[str, Any],
        lam: float = 0.5,
    ) -> dict[str, Any]:
        # Evaluate every visit v=0..47 strictly out-of-fold using root-grouped 5-fold CV
        # (inside each outer fold, inner-select best visit on train folds only -> zero selection leakage!)
        Xa, Xb, Xv = feats_dev["a"], feats_dev["b"], feats_dev["var"]
        Ya, Yb = spec["Y_a"], spec["Y_b"]
        ga, gb = spec["g_a"], spec["g_b"]
        cmats = spec["cand_mats"]

        def eval_visit_oof(v_mode: int | str, perm_labels: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            acc_a = np.zeros(80, dtype=int)
            acc_b = np.zeros(80, dtype=int)
            acc_v = np.zeros(80, dtype=int)
            mg_a = np.zeros(80, dtype=np.float64)
            mg_v = np.zeros(80, dtype=np.float64)
            for fold in range(5):
                te_idx = np.where(root_folds == fold)[0]
                tr_idx = np.where(root_folds != fold)[0]
                if v_mode == "layer_blind":
                    Xtr_a, Xtr_b = Xa[tr_idx].mean(axis=1), Xb[tr_idx].mean(axis=1)
                    Xte_a, Xte_b, Xte_v = Xa[te_idx].mean(axis=1), Xb[te_idx].mean(axis=1), Xv[te_idx].mean(axis=1)
                else:
                    v = int(v_mode)
                    Xtr_a, Xtr_b = Xa[tr_idx, v, :], Xb[tr_idx, v, :]
                    Xte_a, Xte_b, Xte_v = Xa[te_idx, v, :], Xb[te_idx, v, :], Xv[te_idx, v, :]
                Xtr = np.concatenate([Xtr_a, Xtr_b], axis=0)
                Ytr = np.concatenate([Ya[tr_idx], Yb[tr_idx]], axis=0)
                if perm_labels:
                    Ytr = Ytr[rng.permutation(len(Ytr))]
                Xte = np.concatenate([Xte_a, Xte_b, Xte_v], axis=0)
                P = _dual_ridge_predict(Xtr, Ytr, Xte, lam=lam)
                n_te = len(te_idx)
                Pa, Pb, Pv = P[:n_te], P[n_te:2 * n_te], P[2 * n_te:]
                for k_i, r_i in enumerate(te_idx):
                    M = cmats[r_i]  # [K, 2304]
                    sa = M @ Pa[k_i]
                    sb = M @ Pb[k_i]
                    sv = M @ Pv[k_i]
                    acc_a[r_i] = int(int(np.argmax(sa)) == ga[r_i])
                    acc_b[r_i] = int(int(np.argmax(sb)) == gb[r_i])
                    acc_v[r_i] = int(int(np.argmax(sv)) == ga[r_i])
                    sa_s = np.sort(sa)
                    sv_s = np.sort(sv)
                    mg_a[r_i] = float(sa_s[-1] - sa_s[-2])
                    mg_v[r_i] = float(sv_s[-1] - sv_s[-2])
            return acc_a, acc_b, acc_v, mg_a, mg_v

        # Compute per-visit 3-prompt OOF accuracy curve across all 48 visits (for nested visit selection + profile!)
        # Strict nested selection: for each outer fold f, pick v* maximizing OOF acc on the OTHER 4 folds!
        per_visit_3p = np.zeros((48, 80), dtype=np.float64)
        per_visit_a = np.zeros((48, 80), dtype=int)
        per_visit_b = np.zeros((48, 80), dtype=int)
        per_visit_v = np.zeros((48, 80), dtype=int)
        per_visit_mga = np.zeros((48, 80), dtype=np.float64)
        per_visit_mgv = np.zeros((48, 80), dtype=np.float64)
        for v in range(48):
            aa, ab, av, ma, mv = eval_visit_oof(v, perm_labels=False)
            per_visit_a[v] = aa
            per_visit_b[v] = ab
            per_visit_v[v] = av
            per_visit_3p[v] = (aa + ab + av) / 3.0
            per_visit_mga[v] = ma
            per_visit_mgv[v] = mv

        # Nested outer-fold selection of v* (zero visit-selection leakage!)
        nested_a = np.zeros(80, dtype=int)
        nested_b = np.zeros(80, dtype=int)
        nested_v = np.zeros(80, dtype=int)
        nested_mga = np.zeros(80, dtype=np.float64)
        nested_mgv = np.zeros(80, dtype=np.float64)
        fold_best_visits = []
        for fold in range(5):
            te_m = root_folds == fold
            tr_m = ~te_m
            v_star = int(np.argmax(per_visit_3p[:, tr_m].mean(axis=1)))
            fold_best_visits.append(v_star)
            nested_a[te_m] = per_visit_a[v_star, te_m]
            nested_b[te_m] = per_visit_b[v_star, te_m]
            nested_v[te_m] = per_visit_v[v_star, te_m]
            nested_mga[te_m] = per_visit_mga[v_star, te_m]
            nested_mgv[te_m] = per_visit_mgv[v_star, te_m]

        best_v_global = int(np.argmax(per_visit_3p.mean(axis=1)))
        lb_a, lb_b, lb_v, _, _ = eval_visit_oof("layer_blind", perm_labels=False)
        sh_a, sh_b, sh_v, _, _ = eval_visit_oof(best_v_global, perm_labels=True)

        root_3p = (nested_a + nested_b + nested_v) / 3.0
        fams = np.array([r["family"] for r in dev_rows])
        by_fam = {fam: round(float(root_3p[fams == fam].mean()), 4) for fam in FAMILIES}
        return {
            "nested_fold_best_visits": fold_best_visits,
            "best_visit_global_oof": best_v_global,
            "dev_clean_a_acc": round(float(nested_a.mean()), 4),
            "dev_clean_a_cp95": _cp95(int(nested_a.sum()), 80),
            "dev_3prompt_root_mean": round(float(root_3p.mean()), 4),
            "dev_flip_pair_acc": round(float((nested_a & nested_b).mean()), 4),
            "dev_paraphrase_acc": round(float((nested_a & nested_v).mean()), 4),
            "layer_blind_pooled_clean_a_acc": round(float(lb_a.mean()), 4),
            "layer_blind_pooled_3prompt_mean": round(float(((lb_a + lb_b + lb_v) / 3.0).mean()), 4),
            "perm_sham_clean_a_acc": round(float(sh_a.mean()), 4),
            "perm_sham_3prompt_mean": round(float(((sh_a + sh_b + sh_v) / 3.0).mean()), 4),
            "by_family_3prompt_mean": by_fam,
            "per_visit_3prompt_curve": [round(float(x), 4) for x in per_visit_3p.mean(axis=1)],
            "_root_3p": root_3p,
            "_mg_v": nested_mgv,
            "_mg_a": nested_mga,
        }

    print("[analyze] Running root-grouped 5-fold OOF readout probes across 48 visits...", flush=True)
    feat_map = {
        "stock_resid": st["dev"]["resid"],
        "stock_qk_dense": st["dev"]["qk_dense"],
        "sham_rand_sparse_relu": sham_rand_sparse_dev,
        "qk_resid": qk["dev"]["resid"],
        "qk_dense_output": qk["dev"]["qk_dense"],
        "qk_sparse_neurons": qk["dev"]["qk_sparse"],
        "qk_sparse_clock_debiased_h1": qk_sparse_debiased_dev,
    }
    probes_inter = {k: score_oof_probe(v, spec_inter) for k, v in feat_map.items()}
    probes_gold = {k: score_oof_probe(v, spec_gold) for k, v in feat_map.items()}

    # ------------------------------------------------------------------
    # Phase 1C: Selective Reliability & Calibration (`dev_var`, n = 80)
    # ------------------------------------------------------------------
    def maha_from_blind_cal(X_cal: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
        # Shrunk dual Mahalanobis in high-D (2304-D, n=240): mu + regularized covariance via SVD
        mu = X_cal.mean(axis=0, keepdims=True)
        Xc = (X_cal - mu).astype(np.float64)
        Xe = (X_eval - mu).astype(np.float64)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = (S ** 2) / max(1, len(Xc) - 1)
        lam = float(np.median(var)) * 0.25 + 1e-3
        # Exact Woodbury inverse of (V diag(var) V^T + lam I): (1/lam)(I - V diag(var/(var+lam)) V^T)
        proj = Xe @ Vt.T  # [N, r]
        e_norm2 = (Xe ** 2).sum(axis=-1)
        corr = ((proj ** 2) * (var / (var + lam))[None, :]).sum(axis=-1)
        return (e_norm2 - corr) / lam

    def eval_selective(
        arm_name: str,
        arm: dict[str, Any],
        beh: dict[str, Any],
        qk_probe_mg_v: np.ndarray,
    ) -> dict[str, Any]:
        y_ok_v = beh["_ok_v"].astype(int)
        # Unsupervised BPD geometry at final loop visit v41 & Pass 2->3 cosine (v29 vs v41)
        cal_r41 = np.concatenate([arm["cal"]["resid"]["a"][:, 41, :], arm["cal"]["resid"]["b"][:, 41, :], arm["cal"]["resid"]["var"][:, 41, :]], axis=0)
        bpd_maha = -maha_from_blind_cal(cal_r41, arm["dev"]["resid"]["var"][:, 41, :])
        bpd_loop_cos = _cos_sim(arm["dev"]["resid"]["var"][:, 29, :], arm["dev"]["resid"]["var"][:, 41, :])

        opt_mg = beh["_opt_margin"]["var"]
        opt_p1 = beh["_opt_p_top1"]["var"]
        opt_ne = beh["_opt_negent"]["var"]
        full_mg = arm["dev"]["full_margin"]["var"]
        full_ne = arm["dev"]["full_neg_entropy"]["var"]

        # Strict root-grouped 5-fold OOF standardization & Platt calibration!
        def oof_combo_and_sham() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            combo = np.zeros(80, dtype=np.float64)
            sham_only = qk_probe_mg_v[rng.permutation(80)]
            sham_combo = np.zeros(80, dtype=np.float64)
            for fold in range(5):
                te = root_folds == fold
                tr = ~te
                zm_tr_m, zm_tr_s = float(opt_mg[tr].mean()), float(opt_mg[tr].std()) + 1e-6
                zq_tr_m, zq_tr_s = float(qk_probe_mg_v[tr].mean()), float(qk_probe_mg_v[tr].std()) + 1e-6
                combo[te] = 0.5 * ((opt_mg[te] - zm_tr_m) / zm_tr_s) + 0.5 * ((qk_probe_mg_v[te] - zq_tr_m) / zq_tr_s)
                sham_combo[te] = 0.5 * ((opt_mg[te] - zm_tr_m) / zm_tr_s) + 0.5 * ((sham_only[te] - zq_tr_m) / zq_tr_s)
            return combo, sham_only, sham_combo

        combo_sc, sham_qk_sc, sham_combo_sc = oof_combo_and_sham()
        preds = {
            "conf_opt_margin": opt_mg,
            "conf_opt_p_top1": opt_p1,
            "conf_opt_neg_entropy": opt_ne,
            "conf_full_margin": full_mg,
            "conf_full_neg_entropy": full_ne,
            "bpd_resid_maha_v41": bpd_maha,
            "bpd_loop_cos_v29_v41": bpd_loop_cos,
            "qk_probe_margin": qk_probe_mg_v,
            "combo_conf_plus_qk": combo_sc,
            "sham_perm_qk_only": sham_qk_sc,
            "sham_perm_combo": sham_combo_sc,
        }
        table = {}
        for pname, sc in preds.items():
            # Strict 5-fold OOF Platt probabilities
            p_oof = np.zeros(80, dtype=np.float64)
            for fold in range(5):
                te = root_folds == fold
                tr = ~te
                a_c, b_c, mu_c, sd_c = _fit_platt_1d(sc[tr], y_ok_v[tr])
                p_oof[te] = _apply_platt_1d(sc[te], a_c, b_c, mu_c, sd_c)
            brier, ece = _brier_ece(y_ok_v, p_oof)
            table[pname] = {
                "auroc": round(_auroc(y_ok_v, sc), 4),
                "aurc": round(_aurc(y_ok_v, sc), 4),
                "risk_at_50": _risk_at_cov(y_ok_v, sc, 0.50),
                "risk_at_60": _risk_at_cov(y_ok_v, sc, 0.60),
                "risk_at_70": _risk_at_cov(y_ok_v, sc, 0.70),
                "risk_at_80": _risk_at_cov(y_ok_v, sc, 0.80),
                "brier": brier,
                "ece_10bin": ece,
                "_brier_per_root": ((p_oof - y_ok_v) ** 2).tolist(),
            }
        raw_brier, raw_ece = _brier_ece(y_ok_v, opt_p1)
        return {
            "arm": arm_name,
            "dev_var_acc": round(float(y_ok_v.mean()), 4),
            "dev_var_n_errors": int((1 - y_ok_v).sum()),
            "raw_opt_p_top1_brier": raw_brier,
            "raw_opt_p_top1_ece": raw_ece,
            "predictors": table,
        }

    sel_st = eval_selective("stock", st, beh_st, probes_gold["stock_qk_dense"]["_mg_v"])
    sel_qk = eval_selective("qk_neurons", qk, beh_qk, probes_gold["qk_sparse_neurons"]["_mg_v"])

    # ------------------------------------------------------------------
    # Phase 2: BPD Representation Stability under Benign Variation vs Semantic Flip (48 visits!)
    # ------------------------------------------------------------------
    def eval_stability(feats_dev: dict[str, np.ndarray], compute_jaccard: bool = False) -> dict[str, Any]:
        Xa, Xb, Xv = feats_dev["a"], feats_dev["b"], feats_dev["var"]
        d_var = _bounded_drift(Xa, Xv)   # [80, 48] in [0, 1]
        d_flip = _bounded_drift(Xa, Xb)  # [80, 48] in [0, 1]
        cos_var = _cos_sim(Xa, Xv)
        cos_flip = _cos_sim(Xa, Xb)
        snr_c = (d_flip - d_var) / (d_flip + d_var + 1e-4)  # [-1, +1]
        z_a = np.linalg.norm(Xa, axis=-1) < 1e-8
        z_v = np.linalg.norm(Xv, axis=-1) < 1e-8
        z_b = np.linalg.norm(Xb, axis=-1) < 1e-8
        by_reg = {}
        for rname, sl in regions_48.items():
            mv = float(d_var[:, sl].mean())
            mf = float(d_flip[:, sl].mean())
            entry = {
                "benign_var_drift": round(mv, 4),
                "benign_var_cos": round(float(cos_var[:, sl].mean()), 4),
                "semantic_flip_drift": round(mf, 4),
                "semantic_flip_cos": round(float(cos_flip[:, sl].mean()), 4),
                "ratio_of_means_snr": round(mf / (mv + 1e-4), 4),
                "bounded_snr_contrast": round(float(snr_c[:, sl].mean()), 4),
                "zero_vec_frac_a": round(float(z_a[:, sl].mean()), 4),
                "zero_vec_frac_var": round(float(z_v[:, sl].mean()), 4),
                "zero_vec_frac_flip": round(float(z_b[:, sl].mean()), 4),
            }
            if compute_jaccard:
                entry["active_jaccard_var"] = round(float(_active_jaccard(Xa[:, sl, :], Xv[:, sl, :]).mean()), 4)
                entry["active_jaccard_flip"] = round(float(_active_jaccard(Xa[:, sl, :], Xb[:, sl, :]).mean()), 4)
            by_reg[rname] = entry
        mv_all, mf_all = float(d_var.mean()), float(d_flip.mean())
        return {
            "mean_all48_benign_var_drift": round(mv_all, 4),
            "mean_all48_benign_var_cos": round(float(cos_var.mean()), 4),
            "mean_all48_semantic_flip_drift": round(mf_all, 4),
            "mean_all48_ratio_of_means_snr": round(mf_all / (mv_all + 1e-4), 4),
            "mean_all48_bounded_snr_contrast": round(float(snr_c.mean()), 4),
            "mean_all48_zero_vec_frac_a": round(float(z_a.mean()), 4),
            "mean_all48_zero_vec_frac_var": round(float(z_v.mean()), 4),
            "mean_all48_zero_vec_frac_flip": round(float(z_b.mean()), 4),
            "by_lsa_region": by_reg,
            "_root_cos_var": cos_var[:, 6:42].mean(axis=1),
            "_root_snr_c": snr_c[:, 6:42].mean(axis=1),
        }

    print("[analyze] Computing 48-visit stability & sparse support Jaccard...", flush=True)
    stab = {
        "stock_resid": eval_stability(st["dev"]["resid"], False),
        "stock_qk_dense": eval_stability(st["dev"]["qk_dense"], False),
        "sham_rand_sparse_relu": eval_stability(sham_rand_sparse_dev, True),
        "qk_resid": eval_stability(qk["dev"]["resid"], False),
        "qk_dense_output": eval_stability(qk["dev"]["qk_dense"], False),
        "qk_sparse_neurons": eval_stability(qk["dev"]["qk_sparse"], True),
        "qk_sparse_clock_debiased_h1": eval_stability(qk_sparse_debiased_dev, False),
    }

    # ------------------------------------------------------------------
    # Official Pinned EvalMath@98008b65 Preflights (7 Claim Lanes, n = 80!)
    # ------------------------------------------------------------------
    out_dir = THIS_DIR / "real_26b_phase12_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_inter_qk_vs_st = (probes_inter["qk_sparse_neurons"]["_root_3p"] - probes_inter["stock_qk_dense"]["_root_3p"]).tolist()
    sham_inter_st = (probes_inter["sham_rand_sparse_relu"]["_root_3p"] - probes_inter["stock_qk_dense"]["_root_3p"]).tolist()

    eff_inter_qk_vs_res = (probes_inter["qk_sparse_neurons"]["_root_3p"] - probes_inter["stock_resid"]["_root_3p"]).tolist()
    sham_inter_res = (probes_inter["sham_rand_sparse_relu"]["_root_3p"] - probes_inter["stock_resid"]["_root_3p"]).tolist()

    eff_cos = (stab["qk_sparse_neurons"]["_root_cos_var"] - stab["stock_qk_dense"]["_root_cos_var"]).tolist()
    sham_cos = (stab["sham_rand_sparse_relu"]["_root_cos_var"] - stab["stock_qk_dense"]["_root_cos_var"]).tolist()

    eff_snr = (0.5 * (stab["qk_sparse_neurons"]["_root_snr_c"] - stab["stock_qk_dense"]["_root_snr_c"])).tolist()
    sham_snr = (0.5 * (stab["sham_rand_sparse_relu"]["_root_snr_c"] - stab["stock_qk_dense"]["_root_snr_c"])).tolist()

    bc_qk = np.array(sel_qk["predictors"]["conf_opt_margin"]["_brier_per_root"])
    bco_qk = np.array(sel_qk["predictors"]["combo_conf_plus_qk"]["_brier_per_root"])
    bsh_qk = np.array(sel_qk["predictors"]["sham_perm_combo"]["_brier_per_root"])
    eff_brier = (bc_qk - bco_qk).tolist()
    sham_brier = (bc_qk - bsh_qk).tolist()

    ok_st_3 = (beh_st["_ok_a"] + beh_st["_ok_b"] + beh_st["_ok_v"]) / 3.0
    ok_qk_3 = (beh_qk["_ok_a"] + beh_qk["_ok_b"] + beh_qk["_ok_v"]) / 3.0
    eff_beh = (ok_qk_3 - ok_st_3).tolist()
    sham_beh = (ok_st_3[rng.permutation(80)] - ok_st_3).tolist()

    eff_h1 = (probes_inter["qk_sparse_clock_debiased_h1"]["_root_3p"] - probes_inter["qk_sparse_neurons"]["_root_3p"]).tolist()
    sham_h1 = (probes_inter["qk_sparse_neurons"]["_root_3p"][rng.permutation(80)] - probes_inter["qk_sparse_neurons"]["_root_3p"]).tolist()

    lanes = [
        ("inter_readout_qk_vs_stock_qk", eff_inter_qk_vs_st, sham_inter_st, 0.05, 0.10, 7),
        ("inter_readout_qk_vs_stock_resid", eff_inter_qk_vs_res, sham_inter_res, 0.05, 0.10, 7),
        ("benign_var_stability_cos_qk_vs_stock", eff_cos, sham_cos, 0.05, 0.10, 7),
        ("semantic_to_nuisance_snr_qk_vs_stock", eff_snr, sham_snr, 0.05, 0.10, 7),
        ("brier_combo_vs_conf_qk_arm", eff_brier, sham_brier, 0.03, 0.06, 7),
        ("behavior_delta_qk_vs_stock", eff_beh, sham_beh, 0.05, 0.10, 7),
        ("clock_debias_readout_delta_h1", eff_h1, sham_h1, 0.05, 0.10, 7),
    ]
    evalmath_res = []
    for cname, eff, sh, mf, tf, mt in lanes:
        r = _run_evalmath(preflight_py, out_dir, cname, eff, sh, mf, tf, mt)
        evalmath_res.append(r)
        print(
            f"  EvalMath-26B [{cname:38s}] exit={r['exit_code']} gate={r['statistical_gate']} "
            f"verdict={r['verdict']} mean={r['mean_pilot_effect']:+.4f} floor={r['mechanistic_variation_floor']:.4f}",
            flush=True,
        )

    def clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if not k.startswith("_")}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    beh_drop_pp = round((beh_st["clean_a_acc"] - beh_qk["clean_a_acc"]) * 100.0, 2)
    brier_lane = next(x for x in evalmath_res if x["lane"] == "brier_combo_vs_conf_qk_arm")
    any_primary_ready = any(x["exit_code"] == 0 for x in evalmath_res[:5])
    mam01_verdict = (
        "READY_FOR_CONFIRMATION_REVIEW"
        if (brier_lane["exit_code"] == 0 and beh_drop_pp <= 5.0 and any_primary_ready)
        else "HOLD_CONF_SPLIT_SEALED"
    )

    summary = {
        "schema_version": "bpd-goodfire-inky-01-26b-phase12/v1",
        "evidence_class": "live_official_26b_phase12_dev_readonly",
        "pins": {
            "stock_checkpoint": "thinkingmachines/Inkling-2-Mini@5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
            "qk_neurons_checkpoint": "Goodfire/Inkling-2-Mini-QK-Neurons@272377ffb77459d7a369b01a90b8f3e68657ed00",
            "evalmath_commit": "MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18",
            "checkpoint_provenance": meta["provenance"],
        },
        "protocol_custody": {
            "unsupervised_estimators_fit": "strictly_on_cal_split_readout_blind_n80",
            "supervised_probe_and_calibrator_eval": "strict_root_grouped_5fold_out_of_fold_on_dev_n80_zero_root_leakage",
            "use_chat_wrap": bool(meta["use_chat_wrap"]),
            "conf_split_sealed_status": "STRICTLY_UNOPENED",
            "unqualified_quantization": False,
        },
        "mam01_overall_verdict": mam01_verdict,
        "phase1_behavioral_and_fidelity": {
            "stock": clean(beh_st),
            "qk_neurons": clean(beh_qk),
            "beh_clean_drop_pp": beh_drop_pp,
            "dev_mean_kl_stock_to_qk": round(float(np.mean(kls)), 5),
            "dev_option_top1_agreement": round(float(np.mean(agrees_opt)), 4),
            "dev_full_vocab_top1_agreement": round(float(np.mean(agrees_full)), 4),
            "wall_time_overhead_pct": round(100.0 * (qk["wall_sec"] - st["wall_sec"]) / max(st["wall_sec"], 1e-6), 2),
        },
        "lsa_48visit_and_d2027_live_telemetry": {
            "q_alive_frac_147456": qk["q_alive_frac"],
            "k_alive_frac_49152": qk["k_alive_frac"],
            "q_mean_rate_all48": round(float(np.mean(q_rates_48)), 5),
            "k_mean_rate_all48": round(float(np.mean(k_rates_48)), 5),
            "q_rates_by_visit": q_rates_48,
            "k_rates_by_visit": k_rates_48,
            "d2027_live_stock": d2027_st,
            "d2027_live_qk": d2027_qk,
            "corr_d2027_vs_q_l0_loop_v6_41": round(corr_d2027_q_l0, 4),
            "corr_d2027_vs_k_l0_loop_v6_41": round(corr_d2027_k_l0, 4),
            "xloop_b3_pref_dev_clean": xloop_summary,
        },
        "phase1_readout_probes_inter": clean(probes_inter),
        "phase1_readout_probes_gold": clean(probes_gold),
        "phase1_selective_reliability_and_calibration": {
            "stock": clean(sel_st),
            "qk_neurons": clean(sel_qk),
        },
        "phase2_stability_and_bpd_analysis": clean(stab),
        "evalmath_98008b65_strict_preflights": evalmath_res,
    }
    out_json = out_dir / "real_26b_phase12_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[done] Saved 26.4B Phase 1/2 receipt to {out_json.name}", flush=True)
    print(
        f"MAM-01={mam01_verdict} | Stock clean={beh_st['clean_a_acc']:.3f} (var={beh_st['dev_var_acc']:.3f}) | "
        f"QK clean={beh_qk['clean_a_acc']:.3f} (var={beh_qk['dev_var_acc']:.3f}) | KL={float(np.mean(kls)):.5f}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--stage", choices=["all", "extract", "analyze"], default="all")
    ap.add_argument("--chat-wrap", action="store_true")
    ap.add_argument("--smoke-n", type=int, default=0)
    args = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.stage in ("all", "extract"):
        run_extraction(args.model_dir, args.trace_dir, dev, use_chat_wrap=args.chat_wrap, smoke_n=args.smoke_n)
    if args.smoke_n > 0:
        return
    if args.stage in ("all", "analyze"):
        if args.evalmath_preflight is None or not args.evalmath_preflight.is_file():
            raise FileNotFoundError("--evalmath-preflight required for analyze stage")
        run_analysis(args.trace_dir, args.evalmath_preflight)


if __name__ == "__main__":
    main()
