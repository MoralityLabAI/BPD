# BD-BEHOLDER-01: Ground-Truth Representation vs Computation Pairs

CPU-first (`0 MiB` GPU VRAM, `$0.00` paid compute) synthetic benchmark and matched-exposure observer qualification suite pinning Astra's `RSITopology@b2bc6bfff489c2cb32d8029b6f3cef705a17e407`, `BPD #480` (`024613e37214d545fec556aa512e4931dad4f56f`), and `BPD #482` (`4c89d3d3f01c224104c5072cc787a1f1f64b881a`).

## Key Documents

- [REPORT.md](REPORT.md) — Full methodology, Astra witness audit, algebraic verification, `ORACLE_Exact_Bilinear_21d` ceiling, Gate 1 invariant recovery, Gate 2 live counterfactual interventions, and the Representation-vs-Intervention Pareto Wire Law.
- [VERDICT.md](VERDICT.md) — Candid qualification verdict (`MIXED / CONDITIONAL_NEGATIVE_FOR_SINGLE_WIRE_BEHOLDER`) and dual-channel wire gate before real-model expansion.
- [PREREGISTRATION.json](PREREGISTRATION.json) — Frozen benchmark spec, commit pins, splits, exposure budget, and qualification gates.
- [receipts/reproducible_receipt.json](receipts/reproducible_receipt.json) — Consolidated machine-readable receipt tying all pins, audits, and headline metrics together.
- [SHA256SUMS.txt](SHA256SUMS.txt) — Cryptographic SHA-256 inventory of all code, docs, and receipts.

## Directory Layout

```text
research/bd_beholder_01/
├── PREREGISTRATION.json
├── README.md
├── REPORT.md
├── VERDICT.md
├── SHA256SUMS.txt
├── run_bd_beholder_01.py
├── bd_beholder_01/
│   ├── __init__.py
│   ├── astra_pins.py            # SymPy exact witness & Bezout Sylvester verification + KP/Sylvester generator
│   ├── evalmath_preflight.py    # Verbatim pinned EvalMath preflight (git blob bc45006d...)
│   ├── generator.py             # 462-root / 2,772-pair chart-deconfounded matrix-sequence generator
│   ├── observers.py             # 13 matched-exposure CPU observers (Tier A + Tier B intrinsic bilinear)
│   └── evaluation.py            # Gate 1 equi-dim invariant probing + Gate 2 live rollout interventions
├── receipts/
│   ├── reproducible_receipt.json
│   ├── astra_pin_verification.json
│   ├── dataset_manifest.json
│   ├── root_catalog.json
│   ├── exposure_and_capacity_audit.json
│   ├── oracle_and_family_audit.json
│   ├── gate1_invariant_recovery.json
│   ├── gate2_live_counterfactual_interventions.json
│   └── evalmath/                # 104 calibrated pilot + preflight JSON pairs (N=60-63 >= 59)
└── tests/
    └── test_bd_beholder_01.py   # Deterministic algebraic, exposure, causality, hygiene & SHA-256 tests
```

## Reproducing From Scratch (CPU-Only)

Requires Python `3.10+`, `numpy`, `scipy`, `scikit-learn`, `sympy`, `torch` (CPU), and `pytest`.

```bash
# 1. Run full deterministic CPU benchmark (~27 min on CPU, 0 MiB GPU VRAM)
python research/bd_beholder_01/run_bd_beholder_01.py --epochs 30 --batch-size 64 --seed 42

# 2. Run algebraic, exposure, causality, hygiene & SHA-256 verification suite
pytest research/bd_beholder_01/tests/test_bd_beholder_01.py -v
```
