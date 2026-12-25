# BLC-07 through BLC-13 Forensic Receipt Recovery & Audit

**Audit Receipt:** [`receipts/blc07_to_blc13_recovery.json`](receipts/blc07_to_blc13_recovery.json)  
**Replay Script:** [`recover_receipts.py`](recover_receipts.py)  
**Repository Base (`origin/main`):** `f0b81303` (`MoralityLabAI/BPD`)

---

## 1. Provenance Audit: Literal `BLC-10`–`BLC-13` Gap vs. Verified Post-`BLC-09` Lineage

A complete forensic scan across `MoralityLabAI/BPD` (all local and remote branches, tags, open/closed PRs, and `origin/main` tree), `MoralityLabAI/DataGoblin`, `MoralityLabAI/Compactification-Theory`, `MoralityLabAI/LoopedTransformers`, `MoralityLabAI/EvalMath`, `patrickdugan/Distillfall`, and HuggingFace (`AlephFunk`) established:

- **No literal `BLC-10`, `BLC-11`, `BLC-12`, or `BLC-13` directories, branches, commits, or PRs exist** (`literal_blc10_to_13_found = false`).
- Every canonical `BLC-07`–`BLC-09` archive on `main`, its companion `BLC-08 boundary_recount` (PR `#255`), the `BPD-T03` BLC/CTC native TRM tournament (PR `#249`), the three `DataGoblin` verified training-intake PRs (`#298`–`#300`), and the **four consecutive post-`BLC-09` BLC-path continuation studies** (`matched_path_rlt01`, `hidden_path_rlt02`, `random_key_rlt03`, `clustered_key_rlt04` on unmerged `origin/research/*` branches, Dec 20–21, 2026) **were recovered and cryptographically verified**.

### Cryptographic & Replay Verification Summary

| Study / Bundle | Source Commit / Ref | Canonical LF Git-Blob SHA-256 | Offline Unit / Replay Checks |
|---|---|---:|---|
| `BLC-07` hosted archive (PR `#239`/`#240`) | `2ff58ec3` (`origin/main`) | **15/15 PASS** | `6/6` unit tests PASS |
| `BLC-08` cloud CPU archive (PR `#241`/`#242`) | `bf5bbc65` (`origin/main`) | **21/21 PASS** | `8/8` unit tests PASS |
| `BLC-08` boundary recount (PR `#255`) | `7e1b4f92` (`origin/main`) | **12/12 PASS** | `3/3` tests PASS; `recount_boundaries.py` **exact JSON match** |
| `BLC-09` (`09A` + `09B`, PR `#243`/`#244`) | `98e656de` (`origin/main`) | **10/10 PASS** | `4/4` unit tests PASS |
| `BPD-T03` BLC/CTC tournament (PR `#249`) | `5cf6e599` (`origin/main`) | Committed `T03_COMPARISON.json` loaded | 49,920 rows audited in PR `#249` |
| Post-`BLC-09` #1: `matched_path_rlt01` | `4f554f84` (`origin/research/matched-path-rlt-01`) | **32/32 PASS** | `effects.json` verified |
| Post-`BLC-09` #2: `hidden_path_rlt02` | `7efbffdc` (`origin/research/hidden-path-rlt-02`) | **25/25 PASS** | 320 dev families ceiling verified |
| Post-`BLC-09` #3: `random_key_rlt03` | `27e45022` (`origin/research/random-key-rlt-03`) | **23/23 PASS** | `effects.json` verified |
| Post-`BLC-09` #4: `clustered_key_rlt04` | `d7063c04` (`origin/research/clustered-key-rlt-04`) | **22/22 PASS** | `effects.json` verified |
| **Total verified** | — | **160/160 PASS (`0` fail)** | **21/21 unit tests + exact recount replay** |

*(Platform note: Windows `core.autocrlf=true` converts checked-out text files to CRLF; verifying against canonical LF git blobs via `git cat-file blob` confirms `160/160` byte-exact SHA-256 agreement. `BLC-14` pins LF via `.gitattributes`.)*

---

## 2. Strongest Reproducible POSITIVE Results

1. **`BLC-09B` — Externally Indexed Inverse-Table Representation Recovery (`98e656de`, PR `#244`):**
   - At depth 4, cap 512 (`N = 64` roots): `inverse_indexed` scored **`64/64` (`100.0%`)** vs. `inverse_search` **`35/64` (`54.7%`)** — a **`+45.3125 pp`** gain (`95%` root bootstrap CI `[32.81, 57.81] pp`), cutting failure-inclusive tokens/correct by **`2.61×`** (`1,197.2 -> 459.3`) with **`0/64`** accuracy discordances vs. `forward` (`64/64`). At depth 8, cap 512: **`31/32` vs. `0/32` (`+96.9 pp`)**.
   - *Scope limit preserved:* Row reversal and table inversion are **external symbolic preprocessing**, not a native learned adjoint; `EvalMath` remained `REDESIGN_OR_PILOT_ONLY` (behavioral repeatability sham, `heldout_unsealed`, `approx_worlds_for_80pct_power = 404`).
2. **`BLC-07` — Clean Forward Traversal & Causal/Nuisance Discrimination up to Depth 8 (`2ff58ec3`, PR `#240`):**
   - Forward traversal exact accuracy: `63/64` (depth 2–4), `60/64` (depth 5–6), `8/8` (depth 8), with matched causal-edit change (`63/64`, `60/64`, `8/8`), nuisance preservation (`63/64`, `59/64`, `8/8`), and **`0/64`** incompatible-meet false matches. Exported `3,584` independently verified train-only targets to `DataGoblin` PR `#298` with `0` train/dev graph overlap.
3. **`BLC-08` — Zero False Accepts & Two Cap-Limited External-Boundary Recoveries (`bf5bbc65`, `7e1b4f92`, PR `#242`/`#255`):**
   - Across `512/512` scored cells, `0` malformed completions and `0` false accepts occurred; `2` verified cells at depth 12, cap 1,024 (`202612051803`, `202612051807`) succeeded via 4-row external boundary passing where full-chain hit `length` truncation.
4. **Post-`BLC-09` (`matched_path_rlt01`, `random_key_rlt03`) — Single-Lookup Warm-Up & Algebraic Centering Repair (`4f554f84`, `27e45022`):**
   - Single-lookup warm-up lifted all `8/8` seeds to reliable layered permutation reading; subtracting a shared key mean restored patch-reader accuracy on shared-offset similar keys from `13/1,024` to `1,024/1,024` (ordinary) and `44/768` to `768/768` (dense), though uniform/shuffled controls matched the warm-up ceiling and shared-offset centering failed on clustered unequal offsets in `clustered_key_rlt04`.

---

## 3. Strongest Reproducible NEGATIVE Results (Preserved Intact)

1. **`BLC-07` — Bidirectional Prompting & Backward-Demo Degradation (`2ff58ec3`, PR `#240`):**
   - **Primary depth 5–6 (cap 1,024):** Bidirectional prompting scored **`16/64` (`25.0%`)** vs. explicit forward CoT **`28/64` (`43.75%`)** — **`-18.75 pp`** (`95% CI [-34.4, -3.1] pp`) and **`-167.5`** reasoning tokens saved (i.e., `+167.5` *more* reasoning tokens consumed, `[-222.5, -114.3]`).
   - **Depth 2–4:** Bidirectional **`11/64`** vs. forward CoT **`33/64`** (**`-34.375 pp`** `[-50.0, -17.2]`, **`-265.3`** tokens saved).
   - **In-context supervision (depth 5–6):** Backward-derived intermediate state demonstration scored **`0/64`** vs. prefix demonstration **`2/64`** (`-3.1 pp`, `0` jointly exact pairs).
   - **EvalMath:** `REDESIGN_OR_PILOT_ONLY` (`mean_pilot_effect = -0.1875`, `upper_sham_quantile = 1.0`, native strict preflight exit `1`).
2. **`BLC-08` — External Chunking & Inverse-Check Failure Under Matched Completion Ceilings (`bf5bbc65`, `7e1b4f92`, PR `#242`/`#255`):**
   - **Primary depth 16, cap 2,048:** `chunk_inverse` **`0/8`** vs. `chunk_repeat` **`0/8`** (`+0.0 pp`, failing `+8 pp` design threshold), while `full` (`8/8`, `1,282.2` tok/exact) beat `chunk` (`8/8`, `1,867.4` tok/exact).
   - **Full 128-cell sweep:** `full` **`84/128`** (`1,887.7` tok/exact) > `chunk` **`68/128`** (`1,937.3`) > `chunk_repeat` **`36/128`** (`3,512.9`, `0` wins / `48` losses vs. `full`) > `chunk_inverse` **`18/128`** (`6,165.0`, `0` wins / `66` losses vs. `full`, `110/128` truncated).
   - **Boundary recount (`7e1b4f92`):** Only `2/128` compact-only wins vs. `18/128` full-only wins; on fresh depth-16 allocation, `full` (`1,191.25` tok/exact, `1` call) beat fixed-8 (`1,392.25`, `2` calls) and adaptive (`1,768.75`, `3.375` calls).
   - **Supplied-candidate checker discrimination (cap 512):** `repeat` detected **`8/8`** wrong (`995.5` tok/wrong) vs. `inverse` **`1/8`** (`10,802.0` tok/wrong, `14/16` truncated).
3. **`BLC-09A` — Cycle-Consistency Training Fails & Admits Wrong-but-Consistent Solutions (`69b27e7a`, PR `#243`):**
   - Across `64` independent roots (`320` fits), cycle training (`4,763/8,192` at depth 6) trailed teacher-forced inverse (`4,841/8,192`) by **`-0.952 pp`** (`[-3.88, +0.72] pp`), trailed shuffled-return `sham2` (`4,878/8,192`), missed competence gates (`80%` / `70%`), and suffered `73.44 pp` EvalMath sham floor (`REDESIGN_OR_PILOT_ONLY`).
   - Crucially, **`218/4,096` (`5.32%`)** depth-6 cycle predictions (and `230/4,096` trace, `210/4,096` forced) were **wrong yet roundtrip-consistent** — direct empirical proof that symbolic consistency does not certify neural competence.
4. **`BPD-T03` — Linear Transition Blowup & Negligible Gain Over Zero Predictor (`5cf6e599`, PR `#249`):**
   - Fitted `v2` transition had spectral radius `> 1` on `10/12` comparison roots (up to `5.30e29` 62-step induced norm). Stabilized `v2c` improved over the zero-effect predictor by only **`+0.141%`** on `blc_permutation` and was **worse than zero** on `sudoku4` (`3.167e-7` vs. `3.045e-7`), with depth-64 exact competence `5/16` (`blc_permutation`) and `0/16` (`sudoku4`); all `36/36` EvalMath comparisons returned `REDESIGN_OR_PILOT_ONLY`.
5. **Post-`BLC-09` Matched-Path Lineage (`matched_path_rlt01`–`clustered_key_rlt04`):**
   - `matched_path_rlt01` (`4f554f84`): FLAN-T5 internal patch responses (`0/768` depth 5–6) trailed input-edit responses (`3/768`, `-0.39 pp`, Holm `p = 0.50`).
   - `hidden_path_rlt02` (`7efbffdc`): All `80/80` students including terminal-only reached `320/320`; zero isolated teacher-patch advantage.
   - `random_key_rlt03` (`27e45022`): Patch vs. input-edit difference `0.00 pp` (`128` ties, Holm `p = 1.0`).
   - `clustered_key_rlt04` (`d7063c04`): Adaptive gain vs. learned constant `+0.098 pp` (`1/128` win, Holm `p = 1.0`), vs. rotated gain `+0.049 pp` (`1/128`, Holm `p = 1.0`); EvalMath returned `TARGET_BELOW_EFFECT_FLOOR` / `PILOT_EFFECT_BELOW_FLOOR`.

---

## 4. Direct Consequence for `BLC-14`

Every historical negative result converges on two structural lessons that define `BLC-14`:
1. **Do not prompt or retrain the neural model to perform unindexed backward search** (`BLC-07`/`08`/`09A` negative results preserved). Keep the forward recurrent model **completely frozen**.
2. **Test independently verified external backward constraints at strictly matched computation and observer capacity**, comparing `forward_only`, `backward_only`, `joint`, and `shuffled_constraint` across `N = 64 >= 59` independent roots under Dark Fibers observability and calibrated EvalMath sham bounds—explicitly separating symbolic consistency from neural competence.
