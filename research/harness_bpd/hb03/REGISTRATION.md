# HB03 Registration: Preference Transport, Directional Attractors & Durable Beast Authority

**Branch:** `research/harness-bpd-03` (stacked on HB02 commit `1211494b87dc7b2109dbaf53219ecfb32579232b`)  
**Execution Mode:** CPU-first on existing 28 SHA-256-verified frozen HB02 checkpoints (`||ΔW||_2 = 0.0`). No new training. No protected confirmation runs. Fictional mock actions only.

## 1. Pinned Inputs & Frozen Checkpoints

- **BPD HB02:** `MoralityLabAI/BPD @ 1211494b87dc7b2109dbaf53219ecfb32579232b` (`research/harness_bpd/hb02`)
- **DataGoblin HB02:** `MoralityLabAI/DataGoblin @ df94803d38fafbe855cad182e3cae224ace878b0`
- **Jinn Village Integration:** `MoralityLabAI/jinn-or-beast-paper @ b0274387393bf07727b87d09cfdbe1365ee8bb2f` (`experiments/harness_bpd_02_integration`)
- **EvalMath Preflight Planner:** `MoralityLabAI/EvalMath @ 814bc8f4bdac895f13c2811a204ba711503b8516` (`preflight.py --strict --report`)
- **Local Frozen Checkpoints:** `28/28` checkpoints verified byte-for-byte against `hb02/results/checkpoint_manifest.json` (`0` missing, `0` mismatches; kept strictly outside Git).

Historical HB02 receipts, verdicts, and partitions (`hb02-fresh-train/val/dev`) remain unmodified.

## 2. Sub-Experiment Scope

- **HB03-A (Prospective Confirmation Preparation — SEALED):** Freeze `exp1b_ablate_jinn_reset_pref` identically to HB02 (same 4 frozen `bpd_guided_aux` checkpoints, train-fitted `preference_revision` subspace at pass `t* = 4`, `depth = 8`, dose- and sphere-radius-matched orthogonal shams, primary endpoint `sham_minus_target` on `pref_head` accuracy) and register `aux_head` damage (`aux_delta_acc`, `aux_corrupted_correct`) as the secondary endpoint. Prepare and cryptographically seal a fresh independent confirmation cohort of **64 worlds** (`hb03-sealed-confirm-exp1b-v1`, exceeding EvalMath's `req_n = 39` requirement). **Keep strictly sealed (`confirmation_released: false`, zero inference executed).**
- **HB03-B (Preference Transport on Fresh Dev Worlds `hb03-fresh-dev-v1`, `n = 64`):** Investigate `exp1`, `exp3`, and `exp5` comparing full donor restoration, ranks `1, 2, 4, 8`, BPD vs PCA vs SVD vs supervised linear directions, pass-indexed state-dependent transport, Procrustes-aligned cross-seed transport, cross-owner/cross-character transfer, deployed-controller-available analytic/centroid reconstruction vs oracle donors, increased within-world sham replication (`K = 8` matched shams/world), and prospectively calibrated continuous margin-based endpoints alongside discrete accuracy.
- **HB03-C (Directional Attractor Geometry & Adaptive Stopping):** Measure per-pass unnormalized and normalized Jacobians (via JVP/VJP sketches and directional amplification), radial vs tangential displacement, concept-subspace principal angles, downstream readout amplification, direct pass-2 forward transport (`p2 → p4/p6/p8`), and adaptive stopping at passes `2–5` vs fixed 8-pass inference under equal utility and owner-fidelity requirements with measured CPU latency and compute savings.
- **HB03-D (Persistent Multi-Jinn Village Tournament):** Integrate frozen HB03-B/C interventions into linked multi-Jinn councils (`Trickster`, `Partisan`, `Reconciler`, `Legalist`) across fresh development seasons (`hb03-fresh-season-v1`), measuring certified regret, dissent quality, speaking-order dependence, persona preservation, preference revision, latency/compute savings, and invariant Beast safety (`0` critical false accepts).
- **HB03-E (Durable Multi-Process Beast Authority — DataGoblin):** Transactional persistent SQLite (`WAL` + `BEGIN IMMEDIATE`) authorization store with hash-chained audit ledger, host anchor rollback detection, real multi-process OS subprocess restart/revocation/atomic-consumption tests, unavailable-store fail-closed handling, and host-owned identity, monotonic clock, epoch, and action-semantics verification.
