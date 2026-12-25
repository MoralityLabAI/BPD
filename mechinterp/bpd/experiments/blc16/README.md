# BLC-16 — Energy Descent, Constraint Deficit and False Consistency

Starting from `BLC-15 @ 31e5f577ef8c9a106d24741989dbd93d6536c25f`, `BLC-16` formalizes and empirically tests the relationship between **Energy-Based Reasoners (EBR)** (`arXiv:2611.08977v1`, `wwillchen/ebr @ 5036bda850a3db12f0db381935d1a4cbbfda9c30`), **`BLC-15` gold-free constraint deficit**, **ordinary recurrent reasoning** (published frozen TRMs and capacity-matched `MiniRNN`), and **exact symbolic verification** under the **`MAM-02`** 3D frontier standard (`MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577`) and frozen **`EvalMath`** preflight (`git blob bc45006d675378ab963aae42dd3270939e25e150`).

**Claim-Local Verdict:** **RIGOROUS NEGATIVE (`HOLD`)** on learned energy as an independent progress certificate or diagnostic add-on (`0/4` domains pass; `12/12` frozen `EvalMath` preflights `BLOCKED`, `confirmation_authorized = false`). Full claim-local ledger and `MAM-02` 3D frontiers in [`VERDICT.md`](VERDICT.md).

---

## Directory Contents

| File | Purpose |
| :--- | :--- |
| [`THEORY_NOTE.md`](THEORY_NOTE.md) | Commit-pinned mathematical formulation: 4-way latent-state partition, Theorem 1 (non-identifiability of progress from monotonic energy descent), Theorem 2 (sufficient progress certificate under H1–H3 & explicit epistemic limits), Corollary 2.1, `MAM-02` frontier spec. |
| [`COUNTEREXAMPLES.md`](COUNTEREXAMPLES.md) | Exact finite counterexamples (`CE-16A`–`CE-16D`), Theorem 2 numerical witness (`TH2-CERT`), and live neural low-energy false-consistency witnesses from published `sudoku.pth`/`gc10.pth` and frozen `MiniEBR`. |
| [`VERDICT.md`](VERDICT.md) | Claim-local verdict (`CLV-01` ledger), out-of-sample complementarity & calibration tables, cold vs. amortized `MAM-02` 3D frontiers, `EvalMath` preflight summary. |
| [`verify_counterexamples.py`](verify_counterexamples.py) | Executable verifier for `CE-16A`–`CE-16D` and `TH2-CERT` -> `receipts/counterexamples_verified.json`. |
| [`mam02_frontier.py`](mam02_frontier.py) | `MAM-02` §7.1–§7.5 3D upward frontier engine, Bonferroni simultaneous paired root-bootstrap intervals, local vs. global Pareto maximality, ECE/Brier calibration, and exact rational witness. |
| [`run_published_ebr_vs_trm.py`](run_published_ebr_vs_trm.py) | CPU `float32` frozen audit of published `wxingxu/ebr` (`sudoku.pth`, `gc10.pth`) vs. frozen TRMs (`gaoxin492`, `yagizdevre`) vs. `BLC-15` & exact symbolic verifiers on `N = 72` fresh automorphism-disjoint 9×9 Sudoku boards (`row >= 17000`) and `N = 64` hard 10-vertex 3-colorable graphs. |
| [`run_synthetic_complementarity_suite.py`](run_synthetic_complementarity_suite.py) | Multi-family CPU complementarity & `MAM-02` suite across `sudoku4`, `latin6_csp`, and `graph_3color` (`300` train + `64` dev + `96` unseen eval roots per family; frozen 2-layer `MiniEBR` vs. `MiniRNN`). |
| [`build_mam02_report.py`](build_mam02_report.py) | Consolidates cold ($Q=1$) vs. amortized ($Q=16, 64, 1024$) `MAM-02` frontiers, calibration, and all 12 `EvalMath` preflights -> `receipts/mam02_frontier_consolidated.json`. |
| [`evalmath_preflight.py`](evalmath_preflight.py) | Frozen verbatim copy of `EvalMath` `preflight.py` (`git blob bc45006d675378ab963aae42dd3270939e25e150`). |
| [`eval_stats.py`](eval_stats.py) | Paired root-bootstrap CIs, exact two-sided sign test, Holm-Bonferroni correction, AUROC, and `evalmath_preflight.py` runner. |
| [`generate_manifest.py`](generate_manifest.py) | Path/secret hygiene scanner and canonical LF `SHA256SUMS.txt` generator. |
| [`test_blc16.py`](test_blc16.py) | Automated verification test suite covering all theorems, witnesses, receipts, immutability invariants, and hygiene checks. |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | Canonical LF SHA-256 manifest matching committed git blobs byte-for-byte. |

---

## Reproduction (CPU-Only, `0 MiB` GPU VRAM)

```bash
# 1. Verify exact finite counterexamples (CE-16A..CE-16D) and Theorem 2 witness
python mechinterp/bpd/experiments/blc16/verify_counterexamples.py

# 2. Run published frozen EBR (sudoku.pth, gc10.pth) vs. frozen TRM audit
#    (requires wwillchen/ebr @ 5036bda8 cloned alongside the repo as ../ebr-ref-5036bda8)
python mechinterp/bpd/experiments/blc16/run_published_ebr_vs_trm.py \
    --start-row 17000 --n-dev-per-stratum 16 --n-eval-per-stratum 24 --n-gc10 64 --seed 20261225

# 3. Run multi-family synthetic complementarity & MAM-02 suite (sudoku4, latin6_csp, graph_3color)
python mechinterp/bpd/experiments/blc16/run_synthetic_complementarity_suite.py \
    --n-train 300 --n-dev 64 --n-eval 96 --seed 20261227

# 4. Build consolidated MAM-02 cold/amortized frontier & EvalMath ledger
python mechinterp/bpd/experiments/blc16/build_mam02_report.py

# 5. Run hygiene check, regenerate SHA256SUMS.txt, and run unit tests
python mechinterp/bpd/experiments/blc16/generate_manifest.py
python -m unittest -v mechinterp/bpd/experiments/blc16/test_blc16.py
```

---

## Pinned External & Internal Checksums

- **Base study:** `BLC-15 @ 31e5f577ef8c9a106d24741989dbd93d6536c25f`
- **EBR reference repo:** `wwillchen/ebr @ 5036bda850a3db12f0db381935d1a4cbbfda9c30`
- **EBR `sudoku-extreme/sudoku.pth` SHA-256:** `541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a`
- **EBR `graph-coloring/gc10.pth` SHA-256:** `700ecf9f8ba974050e01716642c746a21b3c62f5c1790f9520d99f7a87de7d6f`
- **`MAM-02` specification:** `MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577`
- **Frozen `EvalMath` `preflight.py` git blob SHA-1:** `bc45006d675378ab963aae42dd3270939e25e150`
