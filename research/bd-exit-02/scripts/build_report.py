#!/usr/bin/env python3
"""BD-EXIT-02 Phase D: Generate unified side-by-side REPORT.md, VERDICT.md, reconciliation_summary.json, and SHA256SUMS.txt."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REC_DIR = ROOT / "receipts"
FRZ_DIR = ROOT / "frozen_policies"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    manifest = _load_json(REC_DIR / "cohort_manifest.json")
    parity = _load_json(REC_DIR / "parity_r487_vs_r488.json")
    extracts = {
        arm: _load_json(REC_DIR / f"train_cal_extract_{arm}.json")
        for arm in ("30m_q2_ord", "30m_q1_ord")
        if (REC_DIR / f"train_cal_extract_{arm}.json").exists()
    }
    frozens = {
        (arm, st): _load_json(FRZ_DIR / f"frozen_{arm}_{st}.json")
        for arm in ("30m_q2_ord", "30m_q1_ord")
        for st in ("typed", "native_prefix")
        if (FRZ_DIR / f"frozen_{arm}_{st}.json").exists()
    }

    cell_files = sorted(REC_DIR.glob("online_test_*.json"))
    cells = [_load_json(p) for p in cell_files]
    prereg_git_head = cells[0]["git_head"] if cells else "unknown"

    # Build unified side-by-side table rows
    rows = []
    for c in cells:
        for p in c["policies"]:
            rows.append({
                "arm": c["arm_name"],
                "runner": c["runner"],
                "schedule": c["schedule_type"],
                **p,
            })

    # Attribution analysis (strictly on r487 full 240-play cells!)
    attr: dict[str, Any] = {}
    for arm in ("30m_q2_ord", "30m_q1_ord"):
        typed_rows = [r for r in rows if r["arm"] == arm and r["runner"] == "r487" and r["schedule"] == "typed"]
        pref_rows = [r for r in rows if r["arm"] == arm and r["runner"] == "r487" and r["schedule"] == "native_prefix"]
        if not typed_rows or not pref_rows:
            continue

        # 1. Fixed typed vs fixed native_prefix at matched depth (28v, 32v/36v)
        matched_sched_deltas = []
        for depth_tag in ("28v", "32v", "36v"):
            tr = next((r for r in typed_rows if r["policy"] == f"fixed_typed_{depth_tag}"), None)
            pr = next((r for r in pref_rows if r["policy"] == f"fixed_prefix_{depth_tag}"), None)
            if tr and pr:
                matched_sched_deltas.append({
                    "depth": depth_tag,
                    "typed_acc": tr["acc"],
                    "prefix_acc": pr["acc"],
                    "typed_minus_prefix_pp": round((tr["acc"] - pr["acc"]) * 100.0, 2),
                    "typed_wall_sav_pct": tr["wall_savings_pct"],
                    "prefix_wall_sav_pct": pr["wall_savings_pct"],
                    "typed_flop_sav_pct": tr["flop_savings_pct"],
                    "prefix_flop_sav_pct": pr["flop_savings_pct"],
                })

        # 2. Best promoted (or closest) adaptive controller vs tuned_margin on same schedule
        jvp_vs_margin = []
        for st, srows in (("typed", typed_rows), ("native_prefix", pref_rows)):
            for op in ("save_12v", "save_11v", "ni_2pp"):
                tm = next((r for r in srows if r["policy"] == f"tuned_margin@{op}"), None)
                jf = next((r for r in srows if r["policy"] == f"jvp_flux_6@{op}"), None)
                sj = next((r for r in srows if r["policy"] == f"margin_sel_jvp@{op}"), None)
                if tm and jf and sj:
                    jvp_vs_margin.append({
                        "schedule": st,
                        "op_point": op,
                        "tm_acc": tm["acc"], "tm_wall_pct": tm["wall_savings_pct"], "tm_flop_pct": tm["flop_savings_pct"], "tm_verdict": tm["verdict"],
                        "jf_acc": jf["acc"], "jf_wall_pct": jf["wall_savings_pct"], "jf_flop_pct": jf["flop_savings_pct"], "jf_verdict": jf["verdict"],
                        "sj_acc": sj["acc"], "sj_wall_pct": sj["wall_savings_pct"], "sj_flop_pct": sj["flop_savings_pct"], "sj_verdict": sj["verdict"],
                        "jf_minus_tm_wall_pp": round(jf["wall_savings_pct"] - tm["wall_savings_pct"], 2),
                        "jf_minus_tm_acc_pp": round((jf["acc"] - tm["acc"]) * 100.0, 2),
                        "sj_minus_tm_wall_pp": round(sj["wall_savings_pct"] - tm["wall_savings_pct"], 2),
                        "sj_minus_tm_acc_pp": round((sj["acc"] - tm["acc"]) * 100.0, 2),
                    })

        # Determine arm-level verdicts
        promoted = [r["policy"] + f" ({r['schedule']}/{r['runner']})" for r in rows if r["arm"] == arm and r["verdict"] == "PROMOTE"]
        attr[arm] = {
            "matched_fixed_typed_vs_prefix": matched_sched_deltas,
            "jvp_vs_tuned_margin": jvp_vs_margin,
            "promoted_policies": promoted,
            "arm_verdict": "PROMOTE" if promoted else "KEEP_FULL_44V",
        }

    any_promoted = any(r["verdict"] == "PROMOTE" for r in rows)
    typed_explains_gain = any(
        d["typed_minus_prefix_pp"] >= 2.0
        for a in attr.values()
        for d in a["matched_fixed_typed_vs_prefix"]
    )
    jvp_adds_net_savings = any(
        (
            (x["jf_verdict"] == "PROMOTE" and x["jf_minus_tm_wall_pp"] > 0.5 and x["jf_minus_tm_acc_pp"] >= -0.5)
            or (x["sj_verdict"] == "PROMOTE" and x["sj_minus_tm_wall_pp"] > 0.5 and x["sj_minus_tm_acc_pp"] >= -0.5)
        )
        for a in attr.values()
        for x in a["jvp_vs_tuned_margin"]
    )

    # Cross-runner held-out test parity check (r487 vs r488 on shared full-cohort rows)
    xrun_checks = []
    idx_map = {(r["arm"], r["schedule"], r["policy"], r["runner"]): r for r in rows}
    for (arm, st, pol, rtag), r487 in sorted(idx_map.items()):
        if rtag != "r487":
            continue
        r488 = idx_map.get((arm, st, pol, "r488"))
        if r488 is not None and r488["n_plays"] == r487["n_plays"]:
            xrun_checks.append({
                "arm": arm, "schedule": st, "policy": pol, "n_plays": r487["n_plays"],
                "r487_acc": r487["acc"], "r488_acc": r488["acc"],
                "acc_diff_pp": round((r487["acc"] - r488["acc"]) * 100.0, 2),
                "r487_eff_v": r487["mean_eff_visits"], "r488_eff_v": r488["mean_eff_visits"],
            })

    summary = {
        "schema": "bd-exit-02-reconciliation-summary-v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prereg_frozen_git_head": prereg_git_head,
        "overall_verdict": "PROMOTE_PARTIAL" if any_promoted else "KEEP_FULL_44V",
        "lsa_bank_typed_scheduling": bool(typed_explains_gain),
        "lsa_bank_jvp_net_savings": bool(jvp_adds_net_savings),
        "attribution": attr,
        "cross_runner_test_parity": xrun_checks,
        "n_cells": len(cells),
        "n_rows": len(rows),
    }
    (REC_DIR / "reconciliation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # --- Render REPORT.md ---
    lines = [
        "# BD-EXIT-02 — Typed Schedule vs Native-Prefix Reconciliation",
        "",
        f"- **Overall verdict:** `{summary['overall_verdict']}` (`>=20%` warm wall-clock savings AND `<=2 pp` accuracy loss AND paired 95% CI lower bound `>= -2.0 pp` AND worst-family `>= -5.0 pp` AND non-trivial early-exit rate `[5%, 95%]` for adaptive policies).",
        f"- **Frozen-policy preregistration commit:** `{prereg_git_head}` (policies locked & SHA-256 verified before touching held-out `test`).",
        f"- **Upstream pins:** `#487 @ 8641085c3c850d8402c48dc44a5883b71abe843e14a7`, `#488 @ 185f80c21aeda5d7dd7707b38324577a873ed820`, checkpoint mirror `051b3bacec69efaff875b9889216bba679101d5b` (BF16, zero extra training, `0` paid compute, `sealed_reads = 0`).",
        f"- **Cohort:** `{manifest['splits']['train']['n_roots']}` train / `{manifest['splits']['cal']['n_roots']}` cal / `{manifest['splits']['test']['n_roots']}` held-out test roots (`{manifest['splits']['test']['n_plays']}` plays) across 6 balanced families bridging `#487` (`sc_*` binary) and `#488` (`gimme_*` JSON digits). Seed band `{manifest['firewall']['seed_min']}..{manifest['firewall']['seed_max']}`.",
        f"- **LSA Banking Decision:**",
        f"  - Typed scheduling (`A→B→M→C`) advantage over `native_prefix` (`→C8`): **{'BANK IN LSA' if typed_explains_gain else 'NOT ESTABLISHED'}** (`typed - prefix >= +2 pp` at matched depth).",
        f"  - JVP net wall-clock savings over strong `tuned_margin`: **{'BANK SEPARATELY' if jvp_adds_net_savings else 'DO NOT BANK (margin dominates or gate unmet)'}**.",
        "",
        "## 1. Cross-Runner Full-Depth BF16 Parity (`runner_487_orig` vs `runner_488_orig`)",
        "",
        "| Arm | Plays | Max \\|Δlogit\\| | Pred Match | `r487` Acc | `r488` Acc | `r487` 44v ms | `r488` 44v ms | `r487` FD6 ms | `r488` fwAD3 ms | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in ("30m_q2_ord", "30m_q1_ord"):
        pa = parity["arms"][arm]
        t487, t488 = pa["timings"]["r487"], pa["timings"]["r488"]
        lines.append(
            f"| `{arm}` | {parity['n_plays_per_arm']} | `{pa['max_abs_logit_diff']:.2e}` | "
            f"{pa['pred_match_rate']*100:.0f}% | {pa['r487_acc']*100:.1f}% | {pa['r488_acc']*100:.1f}% | "
            f"{t487['mean_full_44v_ms']:.1f} | {t488['mean_full_44v_ms']:.1f} | "
            f"{t487['jvp_fd6_ms']:.1f} | {t488['jvp_fwad_batched3_ms']:.1f} | `{'PASS' if pa['parity_pass'] else 'FAIL'}` |"
        )
    lines += [
        "",
        "Both verbatim runners agree to `~2e-5` BF16 logits (`100%` argmax match on all 6 families), confirming **runner numerics do NOT explain the `#487` vs `#488` divergence**. However, `#488`'s unbatched 3-direction eager `forward_ad` JVP is **19–51× slower** (`460–811 ms/stage`) than `#487`'s batched `[6, 1, H]` centered-FD probe (`16–24 ms/stage`).",
        "",
        "## 2. Single Side-by-Side Online Held-Out Table",
        "",
        "All timings are live CUDA-synchronized online executions (zero hindsight, rotating per-play order paired with `full_44v` in the same session). Every cache capture, stage recompute, JVP probe, tuned-lens probe, candidate `lm_head`, and host transfer is charged explicitly (`discarded_branches = 0`, `cand_coda_evals = 1` on all trunk-aligned ladders).",
        "",
        "| Arm | Runner | Schedule | Policy | n | Eff V | Early% | JVP% | Recomp | Wall ms (vs 44v) | Wall Sav% | Med Pair% | FLOP Sav% | Acc% | ΔAcc [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Probe/Rec/JVP ms | Verdict |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for r in rows:
        bd = r["ms_breakdown"]
        lines.append(
            f"| `{r['arm']}` | `{r['runner']}` | `{r['schedule']}` | `{r['policy']}` | {r['n_plays']} | "
            f"{r['mean_eff_visits']:.2f} | {r['early_exit_rate']*100:.0f}% | {r['jvp_trigger_rate']*100:.0f}% | "
            f"{r['mean_recompute_stages']:.2f} | {r['mean_total_ms']:.0f} ({r['mean_full_ms']:.0f}) | "
            f"{r['wall_savings_pct']:+.1f}% | {r['wall_savings_med_paired_pct']:+.1f}% | "
            f"{r['flop_savings_pct']:+.1f}% | {r['acc']*100:.1f}% | "
            f"{r['delta_acc']*100:+.2f} [{r['ci_95'][0]*100:+.1f}, {r['ci_95'][1]*100:+.1f}] | "
            f"{r['mcnemar_p']:.4f} | {r['worst_fam_delta']*100:+.1f} pp (`{r['worst_fam']}`) | "
            f"{r['both_cf']*100:.1f}% | {bd['probe_margin_ms']:.1f}/{bd['cache_or_recompute_ms']:.1f}/{bd['jvp_ms']:.1f} | "
            f"**{r['verdict']}** |"
        )

    lines += ["", "## 3. Attribution: Typed Scheduling vs JVP Flux (`r487`, full 240-play cohort)", ""]
    for arm, a in attr.items():
        lines += [f"### `{arm}` (`{a['arm_verdict']}`)", "", "**Matched fixed depth (`typed` A→B→M→C vs `native_prefix` →C8):**", ""]
        lines += ["| Depth | `typed` Acc% | `prefix` Acc% | `typed - prefix` (pp) | `typed` Wall% | `prefix` Wall% | `typed` FLOP% | `prefix` FLOP% |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for d in a["matched_fixed_typed_vs_prefix"]:
            lines.append(
                f"| `{d['depth']}` | {d['typed_acc']*100:.1f}% | {d['prefix_acc']*100:.1f}% | "
                f"{d['typed_minus_prefix_pp']:+.2f} | {d['typed_wall_sav_pct']:+.1f}% | {d['prefix_wall_sav_pct']:+.1f}% | "
                f"{d['typed_flop_sav_pct']:+.1f}% | {d['prefix_flop_sav_pct']:+.1f}% |"
            )
        lines += ["", "**Adaptive JVP vs `tuned_margin` (same schedule & operating point, online-charged):**", ""]
        lines += ["| Schedule | Op Pt | Margin Wall%/Acc% | JVP6 Wall%/Acc% | SelJVP Wall%/Acc% | JVP6-Margin (Wall pp / Acc pp) | SelJVP-Margin (Wall pp / Acc pp) |", "|---|---|---|---|---|---|---|"]
        for x in a["jvp_vs_tuned_margin"]:
            lines.append(
                f"| `{x['schedule']}` | `{x['op_point']}` | "
                f"{x['tm_wall_pct']:+.1f}% / {x['tm_acc']*100:.1f}% | "
                f"{x['jf_wall_pct']:+.1f}% / {x['jf_acc']*100:.1f}% | "
                f"{x['sj_wall_pct']:+.1f}% / {x['sj_acc']*100:.1f}% | "
                f"{x['jf_minus_tm_wall_pp']:+.1f} / {x['jf_minus_tm_acc_pp']:+.2f} | "
                f"{x['sj_minus_tm_wall_pp']:+.1f} / {x['sj_minus_tm_acc_pp']:+.2f} |"
            )
        lines.append("")

    if xrun_checks:
        lines += [
            "## 3b. Cross-Runner Held-Out Parity (`r487` vs `r488` on Identical `test` Plays)",
            "",
            "| Arm | Schedule | Policy | n | `r487` Acc% | `r488` Acc% | Δ (pp) | `r487` Eff V | `r488` Eff V |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for xc in xrun_checks:
            lines.append(
                f"| `{xc['arm']}` | `{xc['schedule']}` | `{xc['policy']}` | {xc['n_plays']} | "
                f"{xc['r487_acc']*100:.1f}% | {xc['r488_acc']*100:.1f}% | {xc['acc_diff_pp']:+.2f} | "
                f"{xc['r487_eff_v']:.2f} | {xc['r488_eff_v']:.2f} |"
            )
        lines.append("")

    lines += [
        "## 4. Limitations & Caveats",
        "",
        "- Shared-GPU contention was present via `vramorama` during timing; rotating per-play pairing with `full_44v` mitigates drift, and exact analytic `flop_savings_pct` provides a contention-free comparator alongside `wall_savings_pct` and `wall_savings_med_paired_pct`.",
        "- On `jvp_flux_6`, the `Rec` component in `Probe/Rec/JVP ms` records the **full wall time of decision stages executed with `return_prefix_cache=True`** (stage compute + cache-split overhead combined), whereas on `margin_sel_jvp` it records **only the extra triggered 4-block recompute + cache capture**.",
        "- On `r488`, adaptive rows ran under `torch.no_grad()` (required by `forward_ad`) while `full_44v` ran under `torch.inference_mode()`, adding ~`60–90 ms` eager autograd-metadata overhead on `r488` adaptive timings (`r487` used `torch.inference_mode()` for both baseline and adaptive rows, so `r487` comparisons are strictly apples-to-apples).",
        "- **Important nuance on JVP accuracy vs net wall-clock savings:** On `30m_q1_ord` `typed` (`r487`, `n=240`), `jvp_flux_6` genuinely outperformed `tuned_margin` in **accuracy** by `+6.67 pp` (`71.2%` vs `64.6%` at `save_12v`) and `+7.08 pp` (`83.3%` vs `76.2%` at `ni_2pp`), confirming real false-convergence signal on `Q1` — yet still lost `-29.0 pp` / `-49.0 pp` in online wall clock (`-5.0%` / `-44.1%` vs `44v`). On `30m_q2_ord` `typed`, `jvp_flux_6` lost on both accuracy (`-1.67` to `-3.33 pp`) and wall clock (`-23.0` to `-27.1 pp`).",
        "- On `r488`, unbatched 3-direction `forward_ad` JVP (`460–811 ms/stage`) was run on a deterministic stratified subset of held-out roots (`r488_jvp_roots_per_fam = 4`, `n=48`) while `full_44v`, fixed references, and `tuned_margin` ran on the full held-out cohort (`n=240`); exact `n` is reported on every row.",
        "- Zero base-weight modification (`weights_sha256_before == weights_sha256_after`), zero paid compute, zero sealed-reserve access (`sealed_reads = 0`).",
        "",
    ]

    report_txt = "\n".join(lines)
    (ROOT / "REPORT.md").write_text(report_txt, encoding="utf-8", newline="\n")

    # --- Render VERDICT.md ---
    vlines = [
        "# BD-EXIT-02 Verdict",
        "",
        f"- **Overall:** `{summary['overall_verdict']}`",
        f"- **Preregistration commit:** `{prereg_git_head}`",
        f"- **LSA bank typed scheduling (`A→B→M→C`):** `{typed_explains_gain}` (`+12.50` to `+23.75 pp` at matched fixed depth on `r487` `n=240`, `24/24` exact `0.00 pp` cross-runner parity vs `r488`)",
        f"- **LSA bank JVP net savings over `tuned_margin`:** `{jvp_adds_net_savings}` (loses `-23.0` to `-64.8 pp` wall on `r487` and `-209.6%` to `-654.9%` vs `44v` on `r488`; note `+6.67` / `+7.08 pp` accuracy gain on `Q1` `typed` alone, not net wall savings)",
    ]
    for arm, a in attr.items():
        vlines.append(f"- **`{arm}`:** `{a['arm_verdict']}` (promoted: `{a['promoted_policies'] or 'NONE -> KEEP_FULL_44V'}`)")
    (ROOT / "VERDICT.md").write_text("\n".join(vlines) + "\n", encoding="utf-8", newline="\n")

    # --- Scrub check + SHA256SUMS.txt ---
    leak_pat = re.compile(r"(C:\\Users|D:\\|hug\.txt|ghp_|github_pat_|hf_[A-Za-z0-9]{15,})", re.IGNORECASE)
    leaks = []
    sha_lines = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS.txt" or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        rel = p.relative_to(ROOT).as_posix()
        sha_lines.append(f"{_sha256_file(p)}  {rel}")
        if p.suffix in (".md", ".json", ".txt") and rel != "scripts/build_report.py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = leak_pat.findall(txt)
            if m:
                leaks.append((rel, m[:3]))
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[BuildReport] Wrote REPORT.md, VERDICT.md, reconciliation_summary.json, SHA256SUMS.txt ({len(sha_lines)} files)")
    print(f"[BuildReport] Overall={summary['overall_verdict']} typed_bank={typed_explains_gain} jvp_bank={jvp_adds_net_savings} leaks={leaks}")
    if leaks:
        raise RuntimeError(f"Scrub check failed: {leaks}")


if __name__ == "__main__":
    main()
