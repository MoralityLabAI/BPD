# BAE-05-NANBEIGE — Prospective Cross-Architecture Causal Observer Qualification

WP1 preparation lock, matched cross-architecture calibration geometry (`Basil-1B`, `Qwen3.5-0.8B`, `Inkling-2-Mini`), and fail-closed execution harness for frozen `Nanbeige/Nanbeige4.3-3B` BF16 (`P_0 R_22^2 C_0 + InterLoopRMSNorm`, HF revision `1839e48bbb22c1991b1b7ff53122a26d981fc82d`).

## Status

- **WP1 CPU Preparation & Lock:** **COMPLETE** (`PREREGISTRATION.json` SHA-256 `72fd31f315de2360294106ff86ffca147fce24da77a205a3dcc5d097c03e064e`).
- **Prospective Nanbeige Execution (WP2–WP4):** **STRICTLY LOCKED** (`prospective_nanbeige_opened = false`, `confirmation_cohort_opened = false`, `0 MiB` GPU VRAM) awaiting Astra's frozen conformal-distortion prediction (`receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json`) and one exclusive VRAMorama lease on a SHA-verified `1839e48bbb22` checkpoint.

## Contents

- [`WP1_STATUS_AND_REPORT.md`](WP1_STATUS_AND_REPORT.md) — Full WP1 lock report, local shard-1 & `5.50 GiB` VRAM audit, empirical Inkling polar conformal distortion table, codec/FLOP tables, and CPU dry-run results.
- [`ASTRA_INTEGRATION_SPEC.md`](ASTRA_INTEGRATION_SPEC.md) — Exact lock schema and qualification contract for Astra's conformal-distortion prediction and optional `C-BAE` experimental arm.
- [`PREREGISTRATION.json`](PREREGISTRATION.json) — Cryptographically self-hashed WP1 preregistration manifest.
- [`checkpoint_and_lsa_lock.py`](checkpoint_and_lsa_lock.py) — Canonical HF `1839e48bbb22` SHA-256 verifier, 44-visit mapping, LSA table, and fail-closed Astra gate.
- [`stagecraft_roots.py`](stagecraft_roots.py) — Fresh 4-way benign Stagecraft cohort (`[990001..990160]`, 160 roots, verified counterfactual pairs + meaning-preserving rewrites + off-target specificity probes).
- [`geometry_and_conformal.py`](geometry_and_conformal.py) — Matched calibration geometry, polar-decomposition Jacobian conformal distortion (rotation strictly separated from anisotropy), inter-loop RMSNorm Jacobian, and cross-arch selector.
- [`codecs_and_observers.py`](codecs_and_observers.py) — Bit-exact `256/512 B` codecs, all WP3 observers (equal-byte + iso-param/FLOP tiers + gated `C-BAE`), exact FLOP accounting, paired root tests, and separate GAUGE-05 output-confidence controls.
- [`nanbeige_bf16_harness.py`](nanbeige_bf16_harness.py) — Fail-closed 4-gate live BF16 RTX 5080 harness (Astra gate, SHA gate, exclusive VRAMorama gate, BF16 backward feasibility blocker with no silent quantized fallback) + CPU dry-run qualification.
- [`verify_wp1_lock.py`](verify_wp1_lock.py) & [`test_bae05_nanbeige.py`](test_bae05_nanbeige.py) — Offline receipt/leak verifier and unit test suite (`7/7` passing).

## Offline Verification (0 MiB GPU, 0 Network)

```bash
python mechinterp/bpd/experiments/bae05_nanbeige/verify_wp1_lock.py
python -m pytest mechinterp/bpd/experiments/bae05_nanbeige/test_bae05_nanbeige.py -v
```
