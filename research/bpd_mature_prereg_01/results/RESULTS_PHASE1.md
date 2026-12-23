# BPD-MATURE-PREREG-01 Phase 1 Result: `STOP_HOST_INCOMPETENT`

- **Code commit:** `09c5e0e6105f015e7df7cce90756e2fc9f8308f4` (frozen prereg: `0f531cf5fc51cf1005015873bd8c6cf9df530839`, unchanged)
- **GPU lease:** `vramorama` lease `b53af69f` (`6,144 MiB`, queued behind `pid:11840` and `agonist-bpd-alloc-and-basil-v5`, admitted after `39m`, completed with zero resets/errors; lease released cleanly).
- **Checkpoint:** `aleph_a_1b_s104_native_bf16.safetensors` (`adapter_bf16` FP32 LoRA, `rank=8`, `alpha=16`, `grad_checkpoint=True`). Peak PyTorch VRAM: **`2,114.92 MiB` allocated / `2,186.0 MiB` reserved**.
- **Seals intact:** `heldout_projects` (`[43001..43064]`), `confirm` (`[44001..44128]`), `DataOrc confirm p6..p9`, and `Distillfall held_out_test` were never opened. `A1..A3` and BPD atlas fitting were **not** launched.

## Gate Outcome (`dev_pilot`, `n=64` independent roots, `448` greedy-decoded items)

| Check | Frozen Gate (`G_COMP`) | Observed | Status |
|---|---:|---:|---|
| `json_schema_validity` | `>= 0.9800` | **`1.0000`** (`448/448`) | PASS |
| `curation_exact_match` | `>= 0.6000` | **`0.6302`** | PASS |
| `reasoning_exact_match` | `>= 0.6000` | **`0.5469`** | **FAIL** |
| `dependency_graph_reasoning` | `>= 0.3000` | **`0.9531`** (`61/64`) | PASS |
| `state_tracking_counterfactual` | `>= 0.3000` | **`0.4922`** | PASS |
| `allocation_feasibility` | `>= 0.3000` | **`0.2500`** (`16/64`) | **FAIL** |

- **Bridge SFT (`fit_atlas`, `448` steps = `2` epochs, `lr=2e-4`, `364.52s`):** loss `3.9445 -> 0.1454`.
- **Separate `FUSE` parity check (`FUSE=OFF` in scientific arms):** `loss_abs_diff = 0.0`, `logit_max_abs_diff = 0.0`, `grad_max_abs_diff = 0.0` (`passed: true`). Note `fuse_on_hits = 0` and `fuse_on_misses = 0` because weights and activations were both already `bfloat16` (no cast triggered), so this verifies zero-diff bypass rather than cast-reuse speedup.
- **Decision:** **`STOP_HOST_INCOMPETENT`**.

## Scientific Takeaway & Next Decision

1. The preregistered `G_COMP` gate worked exactly as designed: it stopped compute before fitting a BPD atlas or launching `A0..A3` on a host failing tight-cap arithmetic (`allocation_feasibility = 25.0%`), independently reproducing the exact `allocation_v2` bottleneck observed in `DataOrc v3` (`36.36%`).
2. `Aleph-A-1B` already achieved `100%` compact JSON validity and `95.3%` DAG prerequisite reasoning after a `364s` `2`-epoch LoRA bridge on only `2.19 GiB` VRAM — so the gap is specifically **tight-cap arithmetic + multi-step mod-4 state tracking**, not schema formatting.
3. **Next options (require a separate amended Phase 1b preregistration — do NOT relax `G_COMP`):**
   - Strengthen `fit_atlas` arithmetic/state-tracking coverage (more training roots/steps on `fit_atlas` only, keeping `dev_pilot` untouched until re-gating `G_COMP`), **or**
   - Evaluate a mature recurrent checkpoint already competent on tight-cap arithmetic (`>= 60%` reasoning, `>= 30%` per family) before unlocking `A0..A3`.
