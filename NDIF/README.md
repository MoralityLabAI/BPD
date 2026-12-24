# BPD / NDIF — Looped Lens Phase 2 Scientific Track (`Inkling-2-Mini`)

- **Repository & Branch:** `MoralityLabAI/BPD` (`research/ndif-p2-05-block-state-readout`, continuing `research/ndif-p2-04-layer-blind-voting@e9b38e6486872c8b7670f4dfa0c6290d84a58fd8`)
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, authorized NDIF remote execution, `0` local model weights, `$0.00` paid API, `0` automatic leaderboard uploads)
- **Pinned Methodological Anchors:**
  - `EvalMath MAM-01`: `MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18` (`docs/multivariate_assurance_maxima.md`)
  - `BPD–PKNT-GAUGE-03`: `MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1` (`research/bpd_pknt_gauge_03/REPORT.md`)
  - Official Looped Lens Phase 2 scoring rules: `ndif-team/looped-lens-challenge@59aa1a3038aea47f30c37bd6b146395f754531c6` (`README.md#scoring`)
- **Originating `Distillfall` Commit Pins (preserved untouched):**
  - `NDIF-P2-01`: `patrickdugan/Distillfall@ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6`
  - `NDIF-P2-02`: `patrickdugan/Distillfall@8f27f43da28071dc43edec5ae0d18203f32be646`
  - `NDIF-P2-03` (unrestricted causal/all-position diagnostic): `patrickdugan/Distillfall@5fbb581cf17c4cb8652d15c66119d92f3d55dba6`
  - `NDIF-P2-03-MAM` (multi-objective floor audit): `patrickdugan/Distillfall@6b242d42297aee597b6975d9614a47e670388c9d`
  - `NDIF-P2-04` (measurement-control study + note): `patrickdugan/Distillfall@ddf43c2a847efccb2635f3daeef644af41976bb4` & `a3090e2be45c8a37d9937c825f75d173a11ca3bb`

---

## Centerpiece Research Note

- **[NDIF / EvalMath Research Note: Layer-Blind Token-Vote Metrics Can Systematically Mismeasure Temporally Staged Computation](docs/NDIF_EVALMATH_LAYER_BLIND_VOTING_NOTE.md)**
  - **Core scoped finding (`NDIF-P2-04`, fresh zero-overlap benign roots, `n = 60` `SFDI` + `n = 60` `SIDF`):** On identical `read_pos` traces of frozen zero-weight `logit_clean`, the separate visit-indexed construct control (`v44`/`v47`, `official_contest_score = False`) recovers **`56.7%` (`34/60`, CP95 `[0.432, 0.694]`)** `SFDI` and **`75.0%` (`45/60`, `[0.621, 0.853]`)** `SIDF` (`2/4` families clearing `>=50%` on both; `0/60` on `orth_sham` and `oracle` `SFDI`). On those exact same traces, every tested official layer-blind plurality schedule (`early_coda` `34/3`, `coda_bridge` `0/5` with `74/74` tie collapses, `coda_dual` `0/45`, `starter` `0/42`) and the layer-blind reciprocal-rank Borda control (`1/rank`: `coda_bridge` `1/15`, `coda_dual` `0/43`; `MC5` `1–0`, $p_{\text{Holm}} = 1.000$) fail to preserve both constructs (`0/4` families; `MC1`–`MC4`, `MC6` all $p_{\text{Holm}} < 10^{-9}$).
  - **Explicit qualifications:** Strictly scoped to `Inkling-2-Mini`, the four tested two-step task families (`arith_mul_sub`, `state_var_mul_sub`, `arith_sub_add`, `state_sym_lookup`), and the tested layer-blind scoring rules. Does **not** establish a universal limitation, causal circuit, or $\mathrm{GL}_d$ gauge (`GAUGE-03`). Official contest scoring rules and all prior `HOLD` verdicts remain unchanged.

---

## Bundle Index & Evidence Tiers

| Track | Report | Package & Receipts | Evidence Tier & Lane | Status / Verdict |
|---|---|---|---|---|
| **NDIF-P2-05** | [NDIF_P2_05_BLOCK_STATE_QUALIFICATION_REPORT.md](docs/NDIF_P2_05_BLOCK_STATE_QUALIFICATION_REPORT.md) | `ndif_p2_05/`, `runs/ndif-p2-05/`, `tests/test_ndif_p2_05.py` | Fixed-schedule (`[20..44]`), fixed official scorer qualification of `coda_self_decode_19` vs banked `ilb_core_orth01` on `464` fresh prompts (`10` domains) | **`HOLD_RETAIN_BANKED_6_OF_10_CANDIDATE`** (`2/5` floors; `+46.9 pp` `DIRECT_FINAL` & `+31.25 pp` practice loop recall, but `SFDI` `23/50` vs `25/50` due to `8/10` ties on `arith_div_add`) |
| **Research Note** | [NDIF_EVALMATH_LAYER_BLIND_VOTING_NOTE.md](docs/NDIF_EVALMATH_LAYER_BLIND_VOTING_NOTE.md) | Anchor receipts in `runs/ndif-p2-04-mc/` & `runs/ndif-p2-03-mam/` | Scientific measurement-control synthesis (`official_contest_score = False`) | Complete & pinned |
| **NDIF-P2-04** | [NDIF_P2_04_MEASUREMENT_CONTROL_REPORT.md](docs/NDIF_P2_04_MEASUREMENT_CONTROL_REPORT.md) | `ndif_p2_04_mc/`, `runs/ndif-p2-04-mc/`, `tests/test_ndif_p2_04_mc.py` | Fresh-root prospective measurement control (`184` new pair roots, `0/990` prior overlap) | Aggregation-elimination confirmed; `state_sym_lookup` separated |
| **NDIF-P2-03-MAM** | [NDIF_P2_03_MAM_REPORT.md](docs/NDIF_P2_03_MAM_REPORT.md) | `ndif_p2_03_mam/`, `runs/ndif-p2-03-mam/`, `tests/test_ndif_p2_03_mam01.py`, `tests/test_ndif_p2_03_pipeline.py` | Multi-objective contest-lane floor audit (`MAM-01`) + separate diagnostic | `HOLD_NO_CONTEST_CANDIDATE_CLEARS_MULTI_OBJECTIVE_FLOORS` (`0/16` admissible) |
| **NDIF-P2-03 (Causal)** | [NDIF_P2_03_REPORT.md](docs/NDIF_P2_03_REPORT.md) | `ndif_p2_03/`, `runs/ndif-p2-03/`, `tests/test_ndif_p2_03.py` | Banked weight-free candidate (`0.60` local practice) + **separate unrestricted** all-position scan & matched-sham causal patching (`CONTEST_INTERFACE_COMPLIANT = False`) | Banked candidate preserved; two spatially opposite circuits identified |
| **NDIF-P2-02** | [NDIF_P2_02_REPORT.md](docs/NDIF_P2_02_REPORT.md) | `ndif_p2_02/`, `runs/ndif-p2-02/`, `tests/test_ndif_p2_02.py` | Counterbalanced paired dev/confirm study of low-sample learned maps vs weight-free baseline | `HOLD` (`0/28` unseen intermediate recovery by learned maps) |
| **NDIF-P2-01** | [NDIF_P2_01_REPORT.md](docs/NDIF_P2_01_REPORT.md) | `ndif_p2_01/`, `runs/ndif-p2-01/`, `tests/test_ndif_p2_01.py` | Phase 2 starter reproduction, weight-free `ilb_core_orth01`, counterfactual & block-patch controls | Banked weight-free candidate (`0/16` same-final counterfactual fidelity) |

All receipt, split, source, and report checksums are pinned in [`SHA256SUMS.txt`](SHA256SUMS.txt). Banked zero-weight Phase 2 candidates (`ilb_core_orth01` retained at `6/10` and `coda_self_decode_19` banked with its `HOLD` and negative portability record; further 10-visit schedule tuning paused pending organizer feedback) are indexed in [`BANKED_CANDIDATES.md`](BANKED_CANDIDATES.md).

---

## Replay & Verification

### Offline unit & invariant verification (no NDIF key or GPU required)
Verified locally in `torch 2.15.0+cpu`, `transformers 5.24.1`, `nnsight 0.8.4`, `pytest 9.1.1`:

```bash
PYTHONPATH=NDIF pytest -q NDIF/tests
```

Expected: **`30 passed`** across all 7 test suites (`test_ndif_p2_01.py`, `test_ndif_p2_02.py`, `test_ndif_p2_03.py`, `test_ndif_p2_03_mam01.py`, `test_ndif_p2_03_pipeline.py`, `test_ndif_p2_04_mc.py`, `test_ndif_p2_05.py`), including zero-overlap verification of `NDIF-P2-04` (`184` pair roots) and `NDIF-P2-05` (`464` fresh prompts across 10 domains against all `1,358` prior prompts).

### Hosted NDIF replay (`NDIF-P2-04`, authorized key required, `$0.00` billing)
```bash
PYTHONPATH=NDIF python -m ndif_p2_04_mc.ndif_runner --stage all --out-dir NDIF/runs/ndif-p2-04-mc
```

Note: Confirmation receipts in `NDIF/runs/` are frozen historical one-shot records (`confirm_measurement_control_receipt.json` SHA-256 `e1c140b2466131a9265c6fc60d48ba82f18618542c127962405a6ca53298536e`). Do not overwrite frozen receipts in place; redirect any replay to a new output directory.

---

## Next Unresolved Scientific Decision

The unresolved **`state_sym_lookup` family** (`0/10` on behaviorally solved `SFDI` pairs across all four tested zero-weight single-position lenses and all 16 visits) and **pre-Coda visits `18..41` (`0/60` at `v36`)** constitute a separate scientific question from the layer-blind aggregation finding:
- A null readout under tested zero-weight single-position lenses proves a limitation of those readout methods, **not** an information-theoretic ceiling.
- Resolving whether symbolic lookup intermediates are stored in a non-unembedded latent state at `read_pos` during loop passes (analogous to Circuit A in `NDIF-P2-03`) versus mediated at earlier prompt positions (analogous to Circuit B) requires a fresh-root, matched-sham causal patching and frozen-Coda unpacking protocol (separate scientific lane, `CONTEST_INTERFACE_COMPLIANT = False`), preceded by an `EvalMath` mechanistic-resolution preflight per `AGENTS.md`.
- Keep all existing BPD sealed cohorts (`NC09 Fixed12`, `AMM11`, etc.) and official Phase 2 leaderboard submissions untouched.
