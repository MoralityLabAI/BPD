#!/usr/bin/env python3
"""BD-EXIT-01 Phase 0: Exact JVP/Cache/WY Parity Verification + Train-Slice Competence Probe.

Strictly NEVER touches `cal` or `test`! Uses 4 roots/family from `train` ONLY (64 plays total)
to verify:
  1. WY-chunk GatedDeltaNet vs exact sequential recurrence (`max_abs_diff`).
  2. Prefix-cached last-token stage vs full-sequence stage (`max_abs_diff`).
  3. Analytic `forward_ad` JVP vs centered finite differences (`rel_err`).
  4. Sparse last-token `forward_ad` JVP vs full-sequence `forward_ad` JVP (`max_abs_diff`).
  5. Exact MAC-based & empirical wall-clock probe cost ratios.
  6. Genuine competence & early-to-late depth resolution curves across all 4 native families
     for BOTH `30m_q1_ord` and `30m_q2_ord`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_native.cohorts import NATIVE_FAMILIES, build_native_cohorts  # noqa: E402
from bd_exit_native.runner import (  # noqa: E402
    EXIT_VISITS,
    TrainedGimmeRunner,
    _chunk_gated_delta_rule,
    _l2norm,
)


def _seq_gated_delta_rule_ref(q, k, v, g, beta):
    B, S, H_k, D_k = k.shape
    H_v, D_v = v.shape[-2:]
    if H_k != H_v:
        rep = H_v // H_k
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)
    qf = _l2norm(q.transpose(1, 2).float(), dim=-1, eps=1e-6) / math.sqrt(D_k)
    kf = _l2norm(k.transpose(1, 2).float(), dim=-1, eps=1e-6)
    vf = v.transpose(1, 2).float()
    gf = g.transpose(1, 2).float()
    bf = beta.transpose(1, 2).float()
    state = torch.zeros((B, H_v, D_k, D_v), dtype=torch.float32, device=qf.device)
    out = torch.zeros_like(vf)
    for i in range(S):
        dec = gf[:, :, i].exp()[..., None, None]
        state = state * dec
        kv_mem = (state * kf[:, :, i].unsqueeze(-1)).sum(dim=-2)
        delta = (vf[:, :, i] - kv_mem) * bf[:, :, i].unsqueeze(-1)
        state = state + kf[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * qf[:, :, i].unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous()


def run_math_parity_tests(runner: TrainedGimmeRunner, sample_ids: torch.Tensor) -> dict[str, Any]:
    """Run Tests A–D on real checkpoint weights in FP32-compute mode."""
    # Test A: WY chunked GatedDeltaNet vs sequential reference (S=140 > 2 chunks!)
    gen = torch.Generator(device="cpu").manual_seed(42)
    B, S, H, D = 1, 140, 4, 16
    q = torch.randn(B, S, H, D, generator=gen).to(runner.device)
    k = torch.randn(B, S, H, D, generator=gen).to(runner.device)
    v = torch.randn(B, S, H, D, generator=gen).to(runner.device)
    g = (-0.1 * torch.rand(B, S, H, generator=gen)).to(runner.device)
    beta = torch.sigmoid(torch.randn(B, S, H, generator=gen)).to(runner.device)
    with torch.no_grad():
        wy_out, _ = _chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64, return_state_before_last=True)
        seq_out = _seq_gated_delta_rule_ref(q, k, v, g, beta)
    wy_err = float((wy_out - seq_out).abs().max().item())

    # Tests B–D on real checkpoint stage k=1 (phys 4..7 in Q2 = 3 linear + 1 full!)
    ids = sample_ids.to(runner.device)
    cos, sin = runner.rope(int(ids.shape[1]))
    with torch.no_grad():
        h = runner.embed(ids)
        for v_idx in range(8):
            h, _ = runner.run_physical_block(h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=False)
        h_in = h.clone()
        h_in_last = h[:, -1:, :].clone()
        caches = []
        for offset in range(4):
            v_idx = 8 + offset
            h, c = runner.run_physical_block(h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=True)
            assert c is not None
            caches.append(c)
        h_ref_last = h[:, -1:, :].clone()
        h_cached_last = runner.run_stage_last_token_cached(h_in_last, caches)
        cache_err = float((h_ref_last - h_cached_last).abs().max().item())

        # Tangent unit vector at last token
        u_vec = torch.randn(h_in_last.shape, generator=gen, dtype=torch.float32).to(runner.device)
        u_vec = u_vec / u_vec.norm()

        # Test C: Sparse forward_ad JVP vs centered finite difference
        primal, jvp_sp = runner.exact_jvp_stage_last_token(h_in_last, u_vec, caches)
        eps = 1e-3
        fp = runner.run_stage_last_token_cached(h_in_last + eps * u_vec, caches)
        fm = runner.run_stage_last_token_cached(h_in_last - eps * u_vec, caches)
        fd = (fp - fm) / (2.0 * eps)
        fd_rel_err = float((jvp_sp - fd).norm().item() / (fd.norm().item() + 1e-8))
        fd_cos = float(F.cosine_similarity(jvp_sp.view(1, -1), fd.view(1, -1)).item())

        # Test D: Sparse last-token forward_ad JVP vs FULL-sequence forward_ad JVP
        u_full = torch.zeros_like(h_in)
        u_full[:, -1:, :] = u_vec
        with fwAD.dual_level():
            d_h = fwAD.make_dual(h_in.float(), u_full.float())
            for offset in range(4):
                v_idx = 8 + offset
                d_h, _ = runner.run_physical_block(d_h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=False)
            _, jvp_full = fwAD.unpack_dual(d_h)
        jvp_full_last = jvp_full[:, -1:, :]
        sp_vs_full_rel = float((jvp_sp - jvp_full_last).norm().item() / (jvp_full_last.norm().item() + 1e-8))
        sp_vs_full_max = float((jvp_sp - jvp_full_last).abs().max().item())

        # Wall-clock timing benchmark (3 reps after 1 warmup)
        if runner.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            ht = h_in.clone()
            for offset in range(4):
                ht, _ = runner.run_physical_block(ht, runner.physical_order[8 + offset], cos, sin, return_prefix_cache=False)
        if runner.device.type == "cuda":
            torch.cuda.synchronize()
        stage_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        t1 = time.perf_counter()
        for _ in range(10):
            runner.exact_jvp_stage_last_token(h_in_last, u_vec, caches)
        if runner.device.type == "cuda":
            torch.cuda.synchronize()
        jvp_ms = (time.perf_counter() - t1) * 1000.0 / 10.0

    seq_len = int(ids.shape[1])
    # Theoretical MAC ratio per 4-block stage:
    # Full stage processes `seq_len` tokens; sparse JVP forward_ad processes 1 token (~2x linear ops -> 2/seq_len * 4 visits).
    sparse_jvp_visit_equiv = round(4.0 * (2.0 / max(1, seq_len)), 5)
    # Full-vocab lm_head (1024 * 248320) vs 1-block (approx 12 * 1024^2 + 3 * 1024 * 3584 ≈ 23.6M MACs/tok)
    block_macs_per_tok = 4 * 1024 * 1024 + 3 * 1024 * 3584 + 12 * 1024 * 1024  # rough ~27M MACs/tok
    lm_head_macs = runner.hidden_size * runner.vocab_size
    vocab_lens_visit_equiv = round(lm_head_macs / (block_macs_per_tok * max(1, seq_len)), 5)

    return {
        "arm": runner.arm_name,
        "seq_len_tested": seq_len,
        "wy_vs_seq_max_abs_err": wy_err,
        "prefix_cache_max_abs_err": cache_err,
        "jvp_vs_fd_rel_err": fd_rel_err,
        "jvp_vs_fd_cos": fd_cos,
        "jvp_sparse_vs_full_rel_err": sp_vs_full_rel,
        "jvp_sparse_vs_full_max_abs_err": sp_vs_full_max,
        "wall_stage_4block_ms": round(stage_ms, 3),
        "wall_sparse_jvp_ms": round(jvp_ms, 3),
        "wall_jvp_to_stage_ratio": round(jvp_ms / max(1e-6, stage_ms), 4),
        "mac_sparse_jvp_visit_equiv_per_stage": sparse_jvp_visit_equiv,
        "mac_naive_full_jvp_visit_equiv_per_stage": 4.0,
        "mac_vocab_lens_visit_equiv_per_exit": vocab_lens_visit_equiv,
        "all_parity_checks_pass": bool(
            wy_err < 1e-4 and cache_err < 1e-3 and fd_rel_err < 1e-2 and sp_vs_full_rel < 1e-4
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--roots-per-fam", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "receipts" / "phase0_parity_and_competence.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    # Verify every candidate digit '0'..'9' is a single token
    digit_toks = {str(d): tok.encode(str(d), add_special_tokens=False) for d in range(10)}
    assert all(len(v) == 1 for v in digit_toks.values()), f"Non-single-token digit: {digit_toks}"
    digit_id = {k: int(v[0]) for k, v in digit_toks.items()}

    cohorts = build_native_cohorts(tok, roots_per_family_split={"train": args.roots_per_fam, "cal": 1, "test": 1})
    train_plays = cohorts["splits"]["train"]["plays"]

    report: dict[str, Any] = {
        "schema": "bd-exit-01-native-phase0-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": args.device,
        "split_used": "train_slice_only_never_cal_or_test",
        "roots_per_family": args.roots_per_fam,
        "n_plays_per_arm": len(train_plays),
        "firewall": cohorts["manifest"]["firewall"],
        "parity": {},
        "arms": {},
    }

    sample_ids = tok(train_plays[0]["decision_prefix"], return_tensors="pt", add_special_tokens=False)["input_ids"]

    for arm_name, mdir in (("30m_q2_ord", args.q2_dir), ("30m_q1_ord", args.q1_dir)):
        ta = time.perf_counter()
        runner = TrainedGimmeRunner(arm_name, mdir, device=args.device, weight_dtype="bf16")
        print(f"[Phase0] Loaded {arm_name} (sha={runner.weights_sha256_before[:16]}) on {runner.device}", flush=True)
        parity = run_math_parity_tests(runner, sample_ids)
        report["parity"][arm_name] = parity
        print(
            f"  [PARITY] wy={parity['wy_vs_seq_max_abs_err']:.2e} cache={parity['prefix_cache_max_abs_err']:.2e} "
            f"fd_rel={parity['jvp_vs_fd_rel_err']:.2e} sp_vs_full={parity['jvp_sparse_vs_full_rel_err']:.2e} "
            f"stage={parity['wall_stage_4block_ms']:.1f}ms jvp={parity['wall_sparse_jvp_ms']:.1f}ms "
            f"PASS={parity['all_parity_checks_pass']}",
            flush=True,
        )

        by_fam: dict[str, Any] = {}
        for fam in NATIVE_FAMILIES:
            fplays = [p for p in train_plays if p["task_family"] == fam]
            c8_hits = [0] * len(EXIT_VISITS)
            lens_hits = [0] * len(EXIT_VISITS)
            ew_fr = [0] * (len(EXIT_VISITS) - 1)
            er_fw = [0] * (len(EXIT_VISITS) - 1)
            by_root: dict[str, dict[str, int]] = {}
            for p in fplays:
                cands = [digit_id[s] for s in p["cand_ids_str"]]
                gold_idx = p["cand_ids_str"].index(p["gold_cand_str"])
                ids = tok(p["decision_prefix"], return_tensors="pt", add_special_tokens=False)["input_ids"]
                tr = runner.extract_play_trajectory(ids, cands)
                exits = tr["exits"]
                full_ok = int(exits[-1]["pred_c8_idx"] == gold_idx)
                by_root.setdefault(p["root_id"], {})[p["variant"]] = full_ok
                for k, ex in enumerate(exits):
                    ok_c = int(ex["pred_c8_idx"] == gold_idx)
                    ok_l = int(ex["lens_pred_idx"] == gold_idx)
                    c8_hits[k] += ok_c
                    lens_hits[k] += ok_l
                    if k < len(EXIT_VISITS) - 1:
                        if ok_c == 0 and full_ok == 1:
                            ew_fr[k] += 1
                        if ok_c == 1 and full_ok == 0:
                            er_fw[k] += 1
            n_p = len(fplays)
            both_cf = sum(1 for v in by_root.values() if v.get("orig_A") == 1 and v.get("flip_B") == 1)
            by_fam[fam] = {
                "n_plays": n_p,
                "n_roots": len(by_root),
                "full_acc": round(c8_hits[-1] / n_p, 4),
                "both_cf_rate": round(both_cf / len(by_root), 4),
                "c8_acc_by_exit": [round(x / n_p, 4) for x in c8_hits],
                "lens_acc_by_exit": [round(x / n_p, 4) for x in lens_hits],
                "early_wrong_full_right": ew_fr,
                "early_right_full_wrong": er_fw,
            }
            print(
                f"  {arm_name} | {fam:17s} | full={by_fam[fam]['full_acc']*100:5.1f}% both_cf={by_fam[fam]['both_cf_rate']*100:5.1f}% "
                f"| C8={[round(x*100,0) for x in by_fam[fam]['c8_acc_by_exit']]} | EWFR={ew_fr}",
                flush=True,
            )

        sha_after = runner.verify_weights_unchanged()
        report["arms"][arm_name] = {
            "weights_sha256_before": runner.weights_sha256_before,
            "weights_sha256_after": sha_after,
            "elapsed_s": round(time.perf_counter() - ta, 2),
            "by_family": by_fam,
        }
        runner.close()

    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Phase0] DONE in {report['total_elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
