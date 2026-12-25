# BLC-17 — Stagecraft: Constraint Reasoning Beyond Sudoku

**Stagecraft** is a CPU-only procedurally generated storyworld constraint benchmark in which theatrical narratives render exact finite temporal Constraint Satisfaction Problems (CSPs) parameterized along four orthogonal axes **$G \times T \times K \times W$** (encounter count $G$, turn depth $T$, spool-gate choice width $K$, constraint-graph width $W$) across five domain constraint families (**cast**, **props**, **scene order / spools**, **location corridors**, and **character knowledge**), reusing canonical state-hashing, commitment-ledger, and deterministic replay primitives from `GPTStoryworld #29 @ 93a6ec9c62dd99178bca2baa3a300102ee9eac93`.

**Claim-Local Verdict:** **CONDITIONAL POSITIVE WITH EXPLICIT PHASE BOUNDARIES** — multi-hop BLC genuinely beats equal-cost repeated refinement on `UNIQUE` (`+12.0 pp`), dense `W = 3` (`+14.8 pp`), high-branching `G = 10, K = 4` (`+18.5 pp` at `3.08x` lower cost than exact search), Brier calibration (`0.125` vs `0.205`), and frozen 3B NPU narrative plays (`0.875` vs `0.500` at `1.65x` lower latency); it merely adds overhead on easy/small, narrow `W = 1`, and `MULTIPLE` worlds, and shallow 1-hop BLC loses `-17.6 pp` overall. Full claim-local ledger and `MAM-02` 3D frontiers in [`VERDICT.md`](VERDICT.md).

---

## Directory Contents

| File | Purpose |
| :--- | :--- |
| [`THEORY_NOTE.md`](THEORY_NOTE.md) | Formal temporal Stagecraft CSP definition, canonical isomorphism invariance, Proposition 1 (1-hop BLC failure), Proposition 2 (multi-hop BLC phase boundary & cyclic UNSAT paradox), and `MAM-02` protocol. |
| [`COUNTEREXAMPLES.md`](COUNTEREXAMPLES.md) | Concrete reproducible Stagecraft witnesses (`CE-17A`–`CE-17E`) spanning BLC rescue, 1-hop failure, pure-overhead regime, cyclic UNSAT false consistency, and frozen 3B NPU divergence. |
| [`VERDICT.md`](VERDICT.md) | Claim-local verdict ledger (`CLV-17.1`–`CLV-17.8`), 12-cell 4D difficulty surface, calibration, cold/amortized `MAM-02` 3D frontiers, and frozen `EvalMath` preflight status. |
| [`storyworld_bridge.py`](storyworld_bridge.py) | Canonical `GPTStoryworld #29` state hashing (`canonical_sha256`), `StageCommitmentLedger`, deterministic `StagecraftReplayEngine`, and strict `PROVISIONAL_TRAINING_EXPORT_FORBIDDEN` guard. |
| [`stagecraft_oracle.py`](stagecraft_oracle.py) | Independent exact verifier (`verify_assignment_independent`), independent turn-layered bitmask exact CSP solver (`solve_stagecraft_exact`), zero-pruning brute-force cross-checker, and deletion-minimal UNSAT core (`compute_unsat_core`). |
| [`stagecraft_generator.py`](stagecraft_generator.py) | 4D $G \times T \times K \times W$ procedural generator producing shortcut-proof `UNIQUE`, `MULTIPLE`, and non-trivial `UNSAT` worlds with matched clause budgets, uniform option permutations, entity-invariant canonical CSP signatures, and 4-style isomorphic relabeling. |
| [`stagecraft_renderer.py`](stagecraft_renderer.py) | Zero-leakage theatrical narrative renderer across 4 styles (`elizabethan`, `noir`, `promptbook`, `comedy`) + regex answer-leakage auditor. |
| [`stagecraft_blc.py`](stagecraft_blc.py) | Frozen inference baselines (`forward_standard`, `repeated_refinement`, `repeated_refinement_eq_cost`, `blc_bwd_1pass`, `blc_bidirectional`, `shuffled_blc_control`, `exact_symbolic_reference`). |
| [`qualify_stagecraft.py`](qualify_stagecraft.py) | Pre-evaluation qualification suite (120-world brute-force check, 96-rendering 4-style isomorphism, 180-world shortcut/BoW/position-bias audit, 13-cell 4D sensitivity sweep). |
| [`run_stagecraft_lattice.py`](run_stagecraft_lattice.py) | DEV calibration -> frozen manifest lock (`frozen_conditions_manifest.json`, `sealed_cohort_manifest.json`) -> 324-world 4D lattice evaluation, `MAM-02` 3D frontiers, Platt calibration & `EvalMath` preflight. |
| [`run_npu_stagecraft_pilot.py`](run_npu_stagecraft_pilot.py) | Bounded read-only frozen `Nanbeige 4.2-3B` narrative pilot on local AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM, `0` training, `0` paid compute). |
| [`evalmath_preflight.py`](evalmath_preflight.py) | Frozen verbatim copy of `EvalMath` `preflight.py` (`git blob bc45006d675378ab963aae42dd3270939e25e150`). |
| [`eval_stats.py`](eval_stats.py) / [`mam02_frontier.py`](mam02_frontier.py) | Independent-root bootstrap CIs, Holm-Bonferroni sign-tests, `EvalMath` runner, and `MAM-02` 3D frontier & ECE/Brier engine. |
| [`generate_manifest.py`](generate_manifest.py) / [`test_blc17.py`](test_blc17.py) / [`SHA256SUMS.txt`](SHA256SUMS.txt) | Hygiene audit, automated verification suite, and canonical LF SHA-256 manifest. |

---

## Reproduction

```bash
# 1. Pre-evaluation qualification (brute-force oracle check, 4-style iso, shortcut & sensitivity audits)
python mechinterp/bpd/experiments/blc17/qualify_stagecraft.py

# 2. Frozen 4D (G x T x K x W) lattice benchmark (72 DEV + 324 unseen EVAL + 72 reserved SEALED)
python mechinterp/bpd/experiments/blc17/run_stagecraft_lattice.py

# 3. Bounded read-only frozen Nanbeige 4.2-3B narrative pilot (local AMD XDNA2 NPU, 0 MiB GPU VRAM)
python mechinterp/bpd/experiments/blc17/run_npu_stagecraft_pilot.py

# 4. Hygiene check, manifest verification, and unit tests
python mechinterp/bpd/experiments/blc17/generate_manifest.py
python -m unittest -v mechinterp/bpd/experiments/blc17/test_blc17.py
```

---

## Provenance & Pinned Checksums

- **Prior study:** `BLC-16 @ 1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed`
- **`GPTStoryworld` PR `#29`:** `93a6ec9c62dd99178bca2baa3a300102ee9eac93`
- **`EvalMath` `MAM-02` PR `#149`:** `dc5a0d28b731c2d25cfff02d5b08ec0062767577`
- **Frozen `EvalMath` `preflight.py` git blob SHA-1:** `bc45006d675378ab963aae42dd3270939e25e150`
- **Annotation policy:** Zero training-data exports from provisional annotations (`PROVISIONAL_TRAINING_EXPORT_FORBIDDEN = True`).
