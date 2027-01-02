# `CATERPILLAR-CACHE-01` — Boundary-Gated Per-Layer Residual Reuse in Frozen-Weight Looped Models

Independent clean-room investigation of **Caterpillar caching** (reusing cached per-layer residual updates from prior visits through the same physical weights inside frozen-weight looped Transformers, gated online by **BAE/BPD boundary reliability observers** that require exact recomputation whenever reuse is unreliable).

## Clean-Room & Accounting Boundary

- **Zero FoldRT code read or copied:** While motivated at the conceptual level by public observations that frozen-weight recurrent models exhibit pass-to-pass convergence (e.g., FoldRT's public OpenBind-0 figures — `3.30×` at 8-bit / `2.67×` at 16-bit strict fixed-work, `4.84×` approximate recurrent reuse across 10 nominal recycles, and `67.4×` reduced-work vs original author implementations; *FoldRT benchmarks are not replayed here*), FoldRT uses a custom source-available license with restrictions. Every line of PyTorch/BF16 recurrent caching, boundary observation, and gating code in this directory was authored clean-room atop our existing `BPD` / `DELI-OVERLAY-02` harness.
- **Strict accounting separation:** Every table separates:
  1. **Strict fixed-work (`FULL_EXACT`):** `44/44` visits on Qwen Q2 (`24/24` on Aleph) = `1.000×` reference.
  2. **Approximate recurrent reuse (`CATERPILLAR-CACHE`):** Reusing cached per-layer residual updates `h += alpha * cached_delta[phys]` along an online-causal tail ladder, gated by BAE/BPD boundary observers requiring exact recomputation when unreliable.
  3. **Reduced-work skipping (`SKIP`):** Zero-update layer skipping (`Delta = 0`) and simple residual-norm skipping.

## Directory Map

- `PREREGISTRATION.json` — Locked protocol (`2027-01-02T00:08:00Z`), checkpoint SHA-256 pins, disjoint seed bands, and Gates A–E.
- `REPORT.md` — Full quantitative report across Qwen3.5-0.8B `100M_Q2_ord`, `30M_Q2_ord` (sealed `confirm`, `120` disjoint roots / `240` plays; live CUDA wall-clock; multi-token `KV-JSON` decode), and cross-architecture validation on trained `Aleph-A-1B` (`ALEPH_SCHEDULE_R2`, `24v`).
- `VERDICT.md` — Candid scientific verdict separating strong wins from Anti-Goodhart caveats and deployment limits.
- `caterpillar_cache_01/` — Clean-room package:
  - `cohorts.py` — Disjoint `CF5` (`train=100`, `cal=60`, `dev=40`, `confirm=120` roots; `2027900001..2027900320`) and multi-token `KV-JSON` (`json_dev=16`, `json_confirm=32` roots; `2027950001..2027950048`) providers with `SealedReserveFirewall`.
  - `qwen_caterpillar_runner.py` — Pure BF16 Qwen Q2 runner (`0.00e+00` hook parity) with visit-indexed hybrid cache & per-layer residual reuse.
  - `aleph_caterpillar_runner.py` — Pure BF16 TiedAleph (`ALEPH_SCHEDULE_R2`, `24v`) runner with signed per-block residual reuse.
  - `features_and_gates.py` — 20d online-causal BPD observables, unsupervised `BoundaryBAE` + matched `CTRL_SHUFFLED_BAE` sham, conformal risk & budget calibrators, paired root bootstrap, and Holm-Bonferroni correction.
  - `evalmath_preflight.py` — Verbatim pinned EvalMath preflight script (exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`).
- Phase scripts (`phase0_physics_probe.py`, `phase0b_layer_and_aleph_probe.py`, `phase1_extract_train_cal_dev.py`, `phase2_fit_and_freeze_gates.py`, `phase3_evaluate_sealed_confirm.py`, `phase3b_evalmath_dev_preflight.py`, `phase4_aleph_cross_arch.py`).
- `receipts/` — Machine-readable receipts (`reproducible_receipt.json`, `phase0*.json`, `extraction_*.json`, `frozen_caterpillar_gates.json`, `confirm_evaluation.json`, `evalmath_dev_preflight_summary.json`, `evalmath/*.json`, `aleph_cross_arch_validation.json`).
- `tests/test_caterpillar_cache_01.py` — Deterministic CPU-only verification suite (pins, firewall, BAE exposure parity, UTC seal order, path/secret hygiene, `SHA256SUMS.txt`).
- `SHA256SUMS.txt` — Cryptographic manifest covering all committed code, receipts, and docs.

## Reproducing Verification (CPU-Only)

```bash
pytest research/caterpillar_cache_01/tests/test_caterpillar_cache_01.py -v
```

## Full GPU Pipeline (via `vramorama`)

```bash
# Phase 0: Dev-only per-layer physics probe (sealed_reads = 0)
vramorama run --vram 2800M --owner caterpillar-p0 -- python -u research/caterpillar_cache_01/phase0_physics_probe.py
vramorama run --vram 2800M --owner caterpillar-p0b -- python -u research/caterpillar_cache_01/phase0b_layer_and_aleph_probe.py

# Phase 1: Extract train/cal/dev boundary banks for 100M_Q2_ord & 30M_Q2_ord
vramorama run --vram 2800M --owner caterpillar-p1 -- python -u research/caterpillar_cache_01/phase1_extract_train_cal_dev.py

# Phase 2: Fit & freeze BAE/BPD gates strictly on train+cal (CPU only, sealed_reads = 0)
python -u research/caterpillar_cache_01/phase2_fit_and_freeze_gates.py

# Phase 3B: EvalMath schema-v1 planning preflight on cal+dev (100 dev roots, CPU only)
python -u research/caterpillar_cache_01/phase3b_evalmath_dev_preflight.py

# Phase 3: Extract & evaluate sealed confirm once + live CUDA wall-clock + KV-JSON decode
vramorama run --vram 2800M --owner caterpillar-p3 -- python -u research/caterpillar_cache_01/phase3_evaluate_sealed_confirm.py

# Phase 4: Cross-architecture validation on trained Aleph-A-1B (144 non-sealed prompts)
vramorama run --vram 2800M --owner caterpillar-p4 -- python -u research/caterpillar_cache_01/phase4_aleph_cross_arch.py
```
