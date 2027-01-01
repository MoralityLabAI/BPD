#!/usr/bin/env python3
"""BD-EXIT-01 Phase 0: Competence, Early-Exit Depth Resolution & Prefix-Cache Parity Probe.

Runs on `dev` split ONLY (NEVER touches `confirm`!) using trained checkpoints `30m_q1_ord` and
`30m_q2_ord` (`AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bac`).

Verifies:
  1. Bit-exact SHA-256 verification of `30m_q1_ord` (`00f03ac8...`) and `30m_q2_ord` (`947c2e5b...`).
  2. Exact parity (`max_abs_diff < 1e-4`) between prefix-cached single-token stage evaluation and
     full-sequence forward pass (validating exact O(1) causal local JVP computation!).
  3. Full-depth accuracy (`v=35 -> C8`) per family AND counterfactual root-flip accuracy (`both_correct`).
  4. Early-exit accuracy profile across all 8 stage exits `k in 0..7` (`v_k = 7 + 4k`) for BOTH:
       - Live truncated-loop + real Coda `C8` execution (`pred_c8(k)`), AND
       - Zero-cost pre-Coda logit lens (`pred_lens(k)`).
  5. Direct evidence of depth resolution + false-convergence instances (`early_wrong_full_right`)!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DELI_DIR = REPO_ROOT / "research" / "deli-overlay-01"
for _p in (HERE, DELI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deli_overlay.resources import enforce_zero_gpu_env  # noqa: E402
from runner import EXIT_VISITS, TrainedGimmeBF16Runner  # noqa: E402
from tasks import FAMILIES, generate_bd_exit_cohorts  # noqa: E402


def run_phase0(q1_dir: Path, q2_dir: Path, tok_dir: Path, roots_per_fam: int = 8, device: str = "cuda") -> dict[str, Any]:
    if device == "cpu":
        enforce_zero_gpu_env()
        torch.set_num_threads(1)
    t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    act_ids = tok.encode(" ACTIVE", add_special_tokens=False)
    void_ids = tok.encode(" VOID", add_special_tokens=False)
    assert len(act_ids) == 1 and len(void_ids) == 1
    cand = (int(act_ids[0]), int(void_ids[0]))

    cohorts = generate_bd_exit_cohorts()
    dev_roots = []
    for fam in FAMILIES:
        fam_r = [r for r in cohorts["splits"]["dev"] if r["family"] == fam][:roots_per_fam]
        dev_roots.extend(fam_r)

    report: dict[str, Any] = {
        "schema": "bd-exit-01-phase0-competence-probe-v2",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": device,
        "gpu_used": device.startswith("cuda"),
        "roots_per_family": roots_per_fam,
        "total_roots": len(dev_roots),
        "total_plays": len(dev_roots) * 2,
        "token_ids": {"ACTIVE": cand[0], "VOID": cand[1]},
        "arms": {},
    }

    for arm_name, mdir in (("30m_q1_ord", q1_dir), ("30m_q2_ord", q2_dir)):
        t_a = time.perf_counter()
        if torch.cuda.is_available() and device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        runner = TrainedGimmeBF16Runner(arm_name, mdir, device=device)
        print(f"[Phase0] Loaded {arm_name} (sha={runner.weights_sha256[:16]}) on {device}...", flush=True)

        fam_stats: dict[str, Any] = {}
        exit_c8_correct = {k: 0 for k in range(len(EXIT_VISITS))}
        exit_lens_correct = {k: 0 for k in range(len(EXIT_VISITS))}
        fc_events_by_exit = {k: 0 for k in range(len(EXIT_VISITS) - 1)}
        n_full_correct = 0
        max_cache_parity_err = 0.0
        parity_checked = False

        for fam in FAMILIES:
            f_roots = [r for r in dev_roots if r["family"] == fam]
            f_full_corr = 0
            f_both_corr = 0
            f_c8_corr = [0] * len(EXIT_VISITS)
            f_fc = [0] * (len(EXIT_VISITS) - 1)

            for r in f_roots:
                pair_ok = []
                for pk in ("orig", "cf"):
                    play = r["plays"][pk]
                    gt = int(play["gt_label"])
                    ids = tok(play["prompt"], return_tensors="pt", add_special_tokens=True)["input_ids"].to(runner.device)
                    cos, sin = runner.rope(ids.shape[1])
                    with torch.no_grad():
                        h = runner.embed(ids)
                        # Run Prelude P4 (visits 0..3)
                        for v_idx in range(4):
                            h, _ = runner.run_physical_block(h, runner.physical_order[v_idx], cos, sin)
                        m_c8_l, m_lens_l = [], []
                        for k in range(len(EXIT_VISITS)):
                            check_cache = not parity_checked
                            h_in_last = h[:, -1:, :].clone()
                            stage_caches = []
                            for offset in range(4):
                                v_idx = 4 + 4 * k + offset
                                h, c = runner.run_physical_block(
                                    h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=check_cache
                                )
                                if check_cache and c is not None:
                                    stage_caches.append(c)
                            if check_cache:
                                h_cached = runner.run_stage_last_token_cached(h_in_last, stage_caches)
                                err = float((h_cached[0, 0] - h[0, -1]).abs().max().item())
                                max_cache_parity_err = max(max_cache_parity_err, err)
                            ml, _, _ = runner.readout_candidate_margins(h[0, -1], cand)
                            mc, _, _ = runner.run_coda_from_state(h, cos, sin, cand)
                            m_lens_l.append(ml)
                            m_c8_l.append(mc)
                        parity_checked = True

                    full_ok = int((m_c8_l[-1] > 0.0) == bool(gt))
                    pair_ok.append(full_ok)
                    f_full_corr += full_ok
                    n_full_correct += full_ok
                    for k in range(len(EXIT_VISITS)):
                        ok_c8 = int((m_c8_l[k] > 0.0) == bool(gt))
                        ok_ln = int((m_lens_l[k] > 0.0) == bool(gt))
                        f_c8_corr[k] += ok_c8
                        exit_c8_correct[k] += ok_c8
                        exit_lens_correct[k] += ok_ln
                        if k < len(EXIT_VISITS) - 1 and full_ok == 1 and ok_c8 == 0:
                            f_fc[k] += 1
                            fc_events_by_exit[k] += 1
                f_both_corr += int(pair_ok[0] == 1 and pair_ok[1] == 1)

            n_p = len(f_roots) * 2
            fam_stats[fam] = {
                "n_plays": n_p,
                "full_depth_acc": round(f_full_corr / n_p, 4),
                "both_polarities_correct_rate": round(f_both_corr / len(f_roots), 4),
                "c8_acc_by_exit": [round(x / n_p, 4) for x in f_c8_corr],
                "early_wrong_full_right_counts": f_fc,
            }
            print(
                f"  {arm_name} | {fam:31s} | full={fam_stats[fam]['full_depth_acc']*100:5.1f}% "
                f"(both={fam_stats[fam]['both_polarities_correct_rate']*100:5.1f}%) | "
                f"C8 exits={[round(x*100,0) for x in fam_stats[fam]['c8_acc_by_exit']]} | fc={f_fc}",
                flush=True,
            )

        n_tot = len(dev_roots) * 2
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 2)
            if (torch.cuda.is_available() and device.startswith("cuda"))
            else 0.0
        )
        runner.verify_weights_unchanged()
        report["arms"][arm_name] = {
            "weights_sha256": runner.weights_sha256,
            "elapsed_s": round(time.perf_counter() - t_a, 2),
            "peak_vram_mb": peak_vram_mb,
            "prefix_cache_max_abs_err": float(f"{max_cache_parity_err:.3e}"),
            "overall_full_depth_acc": round(n_full_correct / n_tot, 4),
            "overall_c8_acc_by_exit": [round(exit_c8_correct[k] / n_tot, 4) for k in range(len(EXIT_VISITS))],
            "overall_lens_acc_by_exit": [round(exit_lens_correct[k] / n_tot, 4) for k in range(len(EXIT_VISITS))],
            "early_wrong_full_right_total": [fc_events_by_exit[k] for k in range(len(EXIT_VISITS) - 1)],
            "by_family": fam_stats,
        }
        print(
            f"  [{arm_name}] OVERALL full={report['arms'][arm_name]['overall_full_depth_acc']*100:.1f}% | "
            f"C8={[round(x*100,1) for x in report['arms'][arm_name]['overall_c8_acc_by_exit']]} | "
            f"lens={[round(x*100,1) for x in report['arms'][arm_name]['overall_lens_acc_by_exit']]} | "
            f"cache_err={max_cache_parity_err:.2e} | peak_vram={peak_vram_mb} MiB",
            flush=True,
        )
        del runner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_dir = HERE / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase0_competence_probe.json"
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Phase0] DONE in {report['total_elapsed_s']}s -> {out_p.name}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--roots-per-fam", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()
    run_phase0(args.q1_dir, args.q2_dir, args.tok_dir, args.roots_per_fam, device=args.device)


if __name__ == "__main__":
    main()
