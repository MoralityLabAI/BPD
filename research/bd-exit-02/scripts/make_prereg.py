#!/usr/bin/env python3
"""Generate PREREGISTRATION.md locked with SHA-256 digests BEFORE touching held-out `test`."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "receipts"
FRZ = ROOT / "frozen_policies"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((REC / "cohort_manifest.json").read_text(encoding="utf-8"))
    parity = json.loads((REC / "parity_r487_vs_r488.json").read_text(encoding="utf-8"))
    extracts = {
        arm: json.loads((REC / f"train_cal_extract_{arm}.json").read_text(encoding="utf-8"))
        for arm in ("30m_q2_ord", "30m_q1_ord")
    }
    lines = [
        "# BD-EXIT-02 Preregistration (Locked BEFORE Held-Out `test` Execution)",
        "",
        f"- **Locked at (UTC):** `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        "- **Upstream pins:**",
        "  - `#487 @ 8641085c3c850d8402c48dc44a5883b71abe843e14a7` (`runner_487_orig.py` SHA-256 `" + parity["runner_487_sha256"] + "`)",
        "  - `#488 @ 185f80c21aeda5d7dd7707b38324577a873ed820` (`runner_488_orig.py` SHA-256 `" + parity["runner_488_sha256"] + "`)",
        "  - Checkpoint mirror `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bacec69efaff875b9889216bba679101d5b` (zero extra training, BF16, zero paid compute).",
        "- **Firewall:** `sealed_reads = 0`, fresh seed band `" + f"{manifest['firewall']['seed_min']}..{manifest['firewall']['seed_max']}" + "` disjoint from `#487`, `#488`, and all sealed reserves.",
        f"- **Splits:** `train` = `{manifest['splits']['train']['n_roots']}` roots / `{manifest['splits']['train']['n_plays']}` plays (`{manifest['splits']['train']['sha256']}`), "
        f"`cal` = `{manifest['splits']['cal']['n_roots']}` roots / `{manifest['splits']['cal']['n_plays']}` plays (`{manifest['splits']['cal']['sha256']}`), "
        f"`test` (UNTOUCHED) = `{manifest['splits']['test']['n_roots']}` roots / `{manifest['splits']['test']['n_plays']}` plays (`{manifest['splits']['test']['sha256']}`).",
        "",
        "## Frozen Policy Digests (Calibrated on `train`/`cal` ONLY)",
        "",
        "| File | `bundle_sha256` | `cal` full acc | `tuned_margin@ni_2pp` (FLOP sav / acc) | `jvp_flux_6@ni_2pp` (FLOP sav / acc) | `margin_sel_jvp@ni_2pp` (FLOP sav / acc) |",
        "|---|---|---:|---|---|---|",
    ]
    for arm in ("30m_q2_ord", "30m_q1_ord"):
        for st in ("typed", "native_prefix"):
            fp = FRZ / f"frozen_{arm}_{st}.json"
            b = json.loads(fp.read_text(encoding="utf-8"))
            ops = b["operating_points"]
            def _fmt(m: str) -> str:
                cm = ops[m]["ni_2pp"]["cal_metrics"]
                return f"{cm['flop_savings_frac']*100:+.1f}% / {cm['acc']*100:.1f}%"
            lines.append(
                f"| `{fp.name}` | `{b['bundle_sha256']}` | {b['cal_full_acc']*100:.1f}% | "
                f"{_fmt('tuned_margin')} | {_fmt('jvp_flux_6')} | {_fmt('margin_sel_jvp')} |"
            )

    lines += [
        "",
        "## Train/Cal Competence & Parity Receipt Digests",
        "",
        f"- `receipts/parity_r487_vs_r488.json` SHA-256 `{_sha256_file(REC / 'parity_r487_vs_r488.json')}` "
        f"(Q2 max |Δlogit| `{parity['arms']['30m_q2_ord']['max_abs_logit_diff']:.2e}`, Q1 `{parity['arms']['30m_q1_ord']['max_abs_logit_diff']:.2e}`, 12/12 argmax match each).",
    ]
    for arm in ("30m_q2_ord", "30m_q1_ord"):
        ex = extracts[arm]
        lines.append(
            f"- `receipts/train_cal_extract_{arm}.json` SHA-256 `{_sha256_file(REC / f'train_cal_extract_{arm}.json')}` "
            f"(weights `{ex['weights_sha256_before'][:16]}`, `train` full `{ex['splits']['train']['schedules']['typed']['full_acc']*100:.1f}%`, "
            f"`cal` full `{ex['splits']['cal']['schedules']['typed']['full_acc']*100:.1f}%`)."
        )

    lines += [
        "",
        "## Decision Rules (Frozen Before Held-Out `test`)",
        "",
        "- **Promotion (`PROMOTE` vs `KEEP_FULL_44V`):** ALL must hold on live online held-out `test` execution (paired with `full_44v` in the same session, rotating per-play order):",
        "  1. `wall_savings_pct >= 20.0%` (mean CUDA-synced total wall time including every probe, cache capture, stage recompute, JVP, candidate `lm_head`, and host transfer)",
        "  2. `delta_acc >= -0.02` (`<= 2 pp` loss vs `full_44v`)",
        "  3. `paired_root_bootstrap_95ci_lower >= -0.02` (2,000-rep root-cluster bootstrap noninferiority vs `full_44v`)",
        "  4. `worst_family_delta >= -0.05` across all 6 families",
        "  5. `0.05 <= early_exit_rate <= 0.95` for adaptive controllers (prohibits trivial all-exit / all-continue)",
        "- **Attribution & LSA Banking:**",
        "  - Bank **typed scheduling** in LSA if fixed `typed` (`A→B→M→C`) beats matched-depth fixed `native_prefix` (`→C8`) by `>= +2.0 pp`.",
        "  - Bank **JVP** separately if `jvp_flux_6` or `margin_sel_jvp` achieves `PROMOTE` AND beats `tuned_margin` by `> +0.5 pp` net wall-clock savings with `>= -0.5 pp` accuracy delta at the same schedule & operating point.",
        "- **Online test crossing:** `runner ∈ {r487, r488}` × `schedule ∈ {typed, native_prefix}` × `arm ∈ {30m_q2_ord, 30m_q1_ord}`. "
        "Because `r488`'s verbatim unbatched 3-dir `forward_ad` JVP measures `460–811 ms/stage` (19–51× slower than `r487` FD6), "
        "`r488` `jvp_flux_6` / `margin_sel_jvp` run on a deterministic stratified subset (`first 4 roots/family = 48 plays`) while `full_44v`, fixed references, and `tuned_margin` run on all `240` plays on both runners; exact `n` is printed on every row. "
        "Operating points executed online: `save_12v` (matching `#487`'s 12v-saved / `~32–33v` region alongside fixed `32v` references) and `ni_2pp` (best `cal` noninferiority point).",
        "",
    ]
    (ROOT / "PREREGISTRATION.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"[MakePrereg] Wrote PREREGISTRATION.md ({len(lines)} lines)")


if __name__ == "__main__":
    main()
