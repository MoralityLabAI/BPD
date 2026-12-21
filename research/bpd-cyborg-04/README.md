# BPD-CYBORG-04: Sealed Confirmation Cohort (`n = 256`) for Unlabeled Per-Visit 24D I/O Interface Calibration

**Verdict:** **`CONFIRMED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_24D_IO_INTERFACE`** (**`C1–C5` ALL PASS**; `C6` `EvalMath@64108859 --report --strict` preserves raw exit code `2` because `evalmath_preflight.py` is strictly a development-pilot planner — see `PROTOCOL.md` and `RESULTS.md`).

- **Evidence status:** `sealed_confirmation_cohort`, `heldout_sealed = true`, `confirmation_authorized = true` (explicitly authorized by the human user after `BPD-CYBORG-03` [`#431`] cleared `R1–R5` and returned `SEAL_FRESH_CONFIRMATION` on `4/7` contrasts).
- **Disjoint confirmation seeds:** `seeds = [501..756]` (`n = 256` independently initialized and trained tied 3-visit `v1_causal_iit` model roots, full ITT, `0` dropped). Strictly disjoint from `[10..17]`, `[101..112]`, `[301..364]`, `[401..464]`, and `[1001..2999]`.
- **Frozen lineage:** Stacked strictly on `BPD-CYBORG-03` (`#431`, `027cdb3c6185498ea0b33b4b11b318d3e3804eec`), `BPD-CYBORG-02` (`#430`, `95f0a13f99472a93e67cb017aed77359bc36e8f6`), and `BPD-CYBORG-01` (`#428`, `d02a4a3d86b925e88168e59e073092e4202b703d`). Zero edits outside `research/bpd-cyborg-04/`.
- **Zero algorithm changes:** Directly imports `research/bpd-cyborg-03/interface_24d.py` (SHA-256 `20f7cd8d5eed841a6e6d03240791a67ca4dc65e436476bc93dc1dc5f6625a46a`) and the frozen `#428` tied FSM bundle (`tied_artifacts.json` SHA-256 `448175396891866861938b526a6c58aad7571c75bb7931dad7c58bee50aec04b`; inner `bounded_fsm.artifact_sha256` = `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`).
- **Pre-readout commit chain:**
  - Preregistration (`PROTOCOL.md`, `REGISTRATION.json`, `.gitattributes`, `.gitignore`): `ee89429c`
  - Frozen code, tests (`6/6 OK`), and pre-readout `EvalMath` planning receipt from `#431` dev seeds `[401..464]`: `9119b5db`

## Key Numbers (`n = 256`, `seeds = [501..756]`, Full ITT)

- **Visit 2 full-24D (`0%` complement leakage):** `shared = 78.80%` → **`cal_24d_io_n16 = 99.45%`** (`+20.65 pp`, Holm `p = 3.36e-44`, `253/256` at `100%`, `0` degraded, `rst_sim = 99.71%`, `rst_c2w = 0.18%`, CF `99.71% / 0.06%`).
- **Visit 3 direct full-24D (`0%` complement leakage):** `shared = 67.42%`, `#430 = 58.63%` → **`cal_24d_io_n16 = 95.37%`** (`+27.95 pp` vs shared, Holm `p = 2.36e-21`; `+36.74 pp` vs `#430`, Holm `p = 1.41e-20`; `rst_sim = 100.00%`, `rst_c2w = 0.00%`, CF `99.61% / 0.10%`).
- **Simultaneous V2 + V3 (`fsm_both_v2_v3_n16`):** **`99.27%`** (`253/256` at `100%`, `rst_sim = 100.00%`, `rst_c2w = 0.00%`).
- **Failure rescue & collapse bound:** **`140/159` (`88.05%`)** of V3 `shared < 90%` roots rescued to `>= 90%`; exact-`0%` V3 roots = **`1/256` (`0.39%`)**, clearing both frozen `<= 8/256` (`3.125%`) and strict secondary `<= 5/256` (`1.953%`).
- **Non-isomorphic controls & matched-dose shams:** V2 `+91.52 pp` vs `max_wrong_rules_cal` (Holm `p = 5.18e-77`), `+94.08 pp` vs `max_matched_sham`; V3 `+95.37 pp` vs `max_wrong_rules_cal` (Holm `p = 8.64e-77`), `+95.09 pp` vs `max_matched_sham`.
- **CPU exact-integer E2E cost (incl. 48-block calibration & 24D V3 encoder):** At `N = 1,000` trajectories, V2 **`1.477×`** (break-even `55`), V3 **`1.381×`** (break-even `64`), Both V2+V3 **`2.587×`** (break-even `30`). Note honestly: single-step unfused PyTorch GPU batched `B = 4096` was `0.852×` (`0.4643 ms` vs `0.3955 ms`, no GPU break-even).

## Contents & Reproduction

- `PROTOCOL.md`, `REGISTRATION.json` — frozen confirmation protocol and gates `C1–C6`.
- `run_cyborg04.py`, `run_preflight.py`, `verify_bundle.py`, `tests/test_cyborg04.py` — frozen runner, `EvalMath` receipt generator, manifest/replay verifier, and `6/6` pre-readout hygiene tests.
- `results/fresh_tied_models/seed_{501..756}/model.json` — all `256` parity-verified confirmation tied models (`2.10 MB`).
- `results/fresh_evaluation.json`, `results/ANALYSIS.json`, `results/exposed_cyborg01_diagnostic.json`, `results/train_chunks_meta.json` — complete exact-integer outputs and summaries.
- `results/preflight/` — confirmation-mode `EvalMath@64108859 --report --strict` receipt (raw exit `2`, truthful `pilot_from_development_only = false`).
- `results/preflight_planning_from_cyborg03_dev/` — pre-readout planning receipt from `#431` dev seeds `[401..464]` at `n = 256` (`6/7` `READY_FOR_CONFIRMATION`).
- `RESULTS.md` — full statistical tables, accounting of every root `< 90%`, caveats, and SHA manifest.
- `SHA256SUMS.json` — LF-canonical SHA-256 manifest of all bundle files.

```bash
python -m unittest discover -s research/bpd-cyborg-04/tests -v
python -u research/bpd-cyborg-04/verify_bundle.py --verify-manifest --replay
python -u research/bpd-cyborg-04/run_preflight.py
```
