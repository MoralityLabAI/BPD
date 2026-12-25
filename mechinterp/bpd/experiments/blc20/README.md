# BLC-20 — Stagecraft: Anti-Goodhart 3D Scoring, Paired Counterfactual Twins & Independent Authorship

Built on **`BLC-19 @ 5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0`**, BLC-20 formalizes the **Three-Dimensional Anti-Goodhart Stagecraft Contract** for direct handoff into **`CB22-BLC`** and **`EvalMath`**:
1. **Dim 1 — Semantic Extraction Fidelity:** Positive recall, **negative-constraint specificity**, AUROC, multi-span verbatim provenance validity, and hard anti-Goodhart feasibility gating (`NegSp >= 0.50`, `AUROC > 0.55`).
2. **Dim 2 — Verified Solution Fidelity:** Separate `SAT` and `UNSAT` verified rates PLUS **Minimal-Edit Paired Counterfactual Flip Accuracy** on $(W^+, W^-)$ twins differing by one nested compositional toggle.
3. **Dim 3 — Complete End-to-End Cost:** Cold ($Q=1$) and amortized ($Q=64, 1024$) extraction + verification + solve latency.

## Four Unfamiliar Compositional Regimes
- **`N1_repealed_protocol` (`C3 x C1`):** Later-act countermand revoking vs affirming a numbered 2-hop Protocol Pact.
- **`N2_perjured_supersession` (`C2 x C3`):** Sworn authority vs impeached perjurer attesting a Decree repeal.
- **`N3_corroborated_indirect` (`C2 x C1`):** Single vs two-warden corroboration of a 2-hop Protocol Mandate.
- **`N4_independent_prose`:** Independently authored connected literary prose (`epistolary_director_letter`, `tribunal_dossier_narrative`) with zero shared BLC-17/18/19/20 templates — strictly blind to ALL deterministic parsers (`0.000` flip, `1.000` abstention).

## Headline Results (`64` Roots = `512` Twin Pairs / `1,024` Plays + Dual-Model XDNA2 NPU)
- **Anti-Goodhart Enforcement:** `goodhart_overconstrain_exact` scores `1.000 UNSAT` (`50%` naive 1D) yet **`0.000` `NegSp`**, **`0.000` PairFlip**, formally **disqualified** from the certified `MAM-02` 3D frontier.
- **Frozen `comp_full` (`99.7%` in BLC-19) Demoted to Reference:** Scores **`0.000` (`0/384`)** paired flip on `N1`–`N3` and **`0.000` (`Abst=1.000`)** on `N4_independent_prose`.
- **Dual-Model Live XDNA2 NPU (`0 MiB` GPU VRAM, `8` Twin Pairs across `N1`–`N4`):** `Dory 1.0-4B` (`PosR=1.000, NegSp=0.000, AUROC=0.490, GOODHART_FLAGGED, BinFlip=0/8`) vs `Nanbeige 4.2-3B` (`PosR=0.250, NegSp=0.875, AUROC=0.771, FEASIBLE, BinFlip=0/8, DirFlip=2/8`) — proving both Dim 1 and Dim 2 are indispensable.
- **Direct Handoff Artifact:** `receipts/e2e_eval/cb22_evalmath_handoff.json` (`evalmath_preflight.py` untouched at `bc45006d...`, BLC-17's `72`-world reserve untouched at `evaluated: false`).

## Reproduction
```bash
python -u mechinterp/bpd/experiments/blc20/qualify_blc20.py
python -u mechinterp/bpd/experiments/blc20/run_blc20_eval.py
python -u mechinterp/bpd/experiments/blc20/run_blc20_npu_twins.py
python -u mechinterp/bpd/experiments/blc20/generate_manifest.py
python -m unittest -v mechinterp/bpd/experiments/blc20/test_blc20.py
```
