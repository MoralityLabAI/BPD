# DQC-LOOP-01: Dual-Space Dimensional Quarantine

Research bundle for `DQC-LOOP-01` on `MoralityLabAI/BPD` (`research/dqc-loop-01`, Draft PR `#368`).

## Status & Key Artifacts

- **Full Research Report:** [RESULTS.md](RESULTS.md) — *Dual-Space Dimensional Quarantine: Confinement Width and Recursive Fidelity in Looped Neural Networks*
- **Protocol & Pre-Native Contract:** [PROTOCOL.md](PROTOCOL.md) | [ADAPTER_CONTRACT_AND_AMENDMENT.json](ADAPTER_CONTRACT_AND_AMENDMENT.json)
- **Integrity Manifest:** [BUNDLE_MANIFEST.json](BUNDLE_MANIFEST.json) (SHA-256 of every shareable file; zero weights, credentials, or sealed cohorts)
- **Confirmation / Sealing Status:** `confirmation_authorized = false`, `heldout_sealed = false`, `sealed_cohorts_touched = false` (developmental study only)

## Modules

1. [gym.py](gym.py) & [witnesses_extended.py](witnesses_extended.py) — Exact finite synthetic witnesses (Tier 1; `native_scored = 0`).
2. [native_adapters.py](native_adapters.py) — Native Prelude/Core/Coda/Continuation adapters and matrix-free JVP/VJP/FD audits for `RecurrentCircuitNet` and both local SHA-locked 7M Sudoku TRMs (`gaoxin492`, `yagizdevre`).
3. [dqc_atlas_and_confinement.py](dqc_atlas_and_confinement.py) — Multi-depth Observability Atlas (§3) and 10-arm Causal Confinement developmental pilot + pinned EvalMath strict preflight (§4) on 12 FIT + 12 fresh independent DEV roots.
4. [trm_observability_atlas.py](trm_observability_atlas.py) — Conditional fixed-checkpoint 7M Sudoku TRM observability atlas (`gaoxin492` & `yagizdevre`).
5. [dqc_weight_geometry_and_frc.py](dqc_weight_geometry_and_frc.py) — Weight-to-trajectory functional geometry $\delta y_T = K_T J_D \delta z$ including conditional native Anchored Theta-200M (§5) and Fidelity Recursive Complexity / empirical confinement frontier $W_V(d,T,k)$ (§6).
6. [generate_plots.py](generate_plots.py) — Zero-dependency pure-Python vector SVG plotting suite ([plots/](plots/)).
7. [test_dqc_loop01.py](test_dqc_loop01.py) — Automated `unittest` verification suite (`7/7` passing).

*(Original preparation baseline preserved verbatim: `gym.py` SHA-256 `8ec1398c173c79d7498202c81abbf89681ae678594f997863c550c7de3d698e5`, preparation receipt [synthetic_receipt.json](synthetic_receipt.json).)*
