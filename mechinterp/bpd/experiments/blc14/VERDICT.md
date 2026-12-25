# BLC-14 Verdict: Bidirectional Latent Compactification

**Study ID:** `BLC-14`  
**Status:** **BOUNDED / CONDITIONAL NEGATIVE AT MATCHED COMPUTATION (WITH ONE LOW-COMPETENCE SUB-FIBER BOUNDARY POSITIVE)**  
**Confirmation Authorization:** `false` (`heldout_unsealed`; zero historical sealed confirmation cohorts opened or touched)  
**Companion Documents:**
- Theory Note: [`THEORY_NOTE.md`](THEORY_NOTE.md) (Dark Fibers observability + EvalMath independent-root protocol)
- Historical Receipt Recovery (`BLC-07`–`BLC-13`): [`RECEIPTS_RECOVERY.md`](RECEIPTS_RECOVERY.md) (`160/160` canonical LF SHA-256 verified)
- Experiment Receipts:
  - Historical recovery: [`receipts/blc07_to_blc13_recovery.json`](receipts/blc07_to_blc13_recovery.json)
  - CPU Phase 1 (preregistered primary, `192` roots): [`receipts/cpu_phase1/cpu_phase1_summary.json`](receipts/cpu_phase1/cpu_phase1_summary.json)
  - CPU Phase 1B (fresh-root non-saturated diagnostic, `192` roots): [`receipts/cpu_phase1b_diagnostic/cpu_phase1b_summary.json`](receipts/cpu_phase1b_diagnostic/cpu_phase1b_summary.json)
  - Frozen 7M TRM Phase 2 Sudoku Pilot (`gaoxin492` + `yagizdevre`, `120` automorphism-disjoint boards): [`receipts/trm_phase2_pilot/trm_phase2_summary.json`](receipts/trm_phase2_pilot/trm_phase2_summary.json)

---

## 1. Executive Verdict

At **strictly matched computation** and **matched observer capacity**, without modifying the frozen model:

1. **Primary Verdict (`NEGATIVE / FALSIFIED FOR GENERAL BIDIRECTIONAL SYNERGY`):** Independently verified local/partial backward constraints **do not** generally add three-way synergistic predictive value (`joint > forward_only`, `joint > backward_only`, `joint > shuffled_constraint`) to forward recurrent-state observations across benign Sudoku and logic fixtures:
   - **CPU Phase 1 (preregistered primary, `192` independent roots):** `0/7` tasks passed three-way synergy or EvalMath clearance; **Phase 2 Qualification Gate = `FAIL` (`sudoku=False, logic=False`)**.
   - **CPU Logic Lane (Phase 1 + Phase 1B combined, `256` independent roots across `blc_perm_logic`, `blc_perm_sdpa_d8`, `horn_dag_logic`, `horn_dag_term_d6`):** `0/6` tasks beat `forward_only` at matched computation (`d_fwd` from `-0.17 pp` to `+1.12 pp`, Holm $p \ge 0.175$). **Frozen `Basil-1B BF16` logic pilot was DISQUALIFIED and HELD.**
   - **Frozen 7M Attention-TRM Sudoku Pilot (`gaoxin492` + `yagizdevre`, `N = 72` full-automorphism-disjoint eval boards each, `float32` CPU, `0 MiB` GPU VRAM, `0` weight edits):** `0/16` projection and matched-capacity (`D = 16`) verification tasks achieved three-way synergy or EvalMath clearance. Because both frozen TRMs already internalize 1-hop given peer legality to **`99.97%–100.00%`** by outer step `s = 1`, exact Dark Fibers sub-fiber projection onto `m1` yields **`+0.0000` (`0/72` wins)** at the same step and **loses significantly** to spending one additional forward ACT step (`-0.40 pp` to `-12.04 pp` on `gaoxin492`; `-3.01 pp` to `-8.55 pp` on `yagizdevre`).
2. **Sharp Boundary Condition (`CONDITIONAL LOW-COMPETENCE POSITIVE`):** On CPU Phase 1B's weak 9×9 recurrent network (`TiedSudoku9RNN`, `27.6%` competence, `27.7%` 1-hop given-peer violation rate), exact Dark Fibers multiplicative sub-fiber projection onto the 1-hop peer mask (`s9_proj_m1`, `64` fresh roots) achieved genuine three-way synergy (`joint = 39.36%` > `backward_only = 35.28%` > `forward_only = 27.59%` > `shuffled = 19.33%`; `d_fwd = +11.77 pp`, Holm $p = 3.25 \times 10^{-19}$; `d_bwd = +4.08 pp`, Holm $p = 1.67 \times 10^{-7}$; EvalMath `PILOT_SIGNAL_ABOVE_FLOOR` clearing calibrated `sham95 = 9.80 pp`). This positive **disappeared completely** whenever either:
   - the external constraint was stronger than the weak neural network (`s9_proj_sc`: `backward_only = 57.75%` > `joint = 50.41%`, `-7.33 pp`), or
   - the frozen neural model was competent enough to internalize the local constraint natively (both 7M Attention-TRMs: `g_cons = 100.0%`, `d_same = +0.0000`, `d_next < 0`).
3. **Preserved Historical Negative Prompting Result (`BLC-07`/`08`):** Unindexed reverse-search prompting hurts accuracy (`-18.75 pp` / `-34.38 pp` in `BLC-07`; `18/128` vs. `84/128` in `BLC-08`) and consumes more tokens; `BLC-09B`'s `+45.31 pp` recovery is external table indexing, not native neural inversion.
4. **Symbolic Consistency $\neq$ Neural Competence (`CONFIRMED ACROSS EVERY MODEL SCALE`):** Every benchmark demonstrated large false-consistency gaps ($\Delta_{\text{FC}} = \mathbb{P}(\Phi = 1) - \mathbb{P}(\hat{y} = y^*)$) where frozen models satisfied local symbolic constraints while predicting wrong answers—including **`21.9%` (`gaoxin492`) and `31.6%` (`yagizdevre`)** given-peer false consistency (and **`9.8%` / `14.2%`** full proposed-board conflict-free false consistency) on `S4_stalled` 9×9 Sudoku at outer step `16`.

---

## 2. Historical Recovery Verdict (`BLC-07` through `BLC-13`)

Forensic audit ([`RECEIPTS_RECOVERY.md`](RECEIPTS_RECOVERY.md)) verified `160/160` canonical LF SHA-256 sums and `21/21` offline tests + bit-exact `recount_boundaries.py` replay:

- **Literal numbering gap:** No literal `BLC-10`–`BLC-13` directories, branches, commits, or PRs exist across `MoralityLabAI/BPD`, sibling repos, or HuggingFace (`literal_blc10_to_13_found = false`). The verified post-`BLC-09` lineage consists of `BLC-08 boundary_recount` (PR `#255`), `BPD-T03` (PR `#249`), `DataGoblin` verified intake PRs (`#298`–`#300`), and the four matched-path branches (`matched_path_rlt01`–`clustered_key_rlt04`).
- **Strongest reproducible positive:** `BLC-09B` (`98e656de`) externally indexed inverse table (`64/64` vs. `35/64`, `+45.31 pp`, `2.61×` fewer tokens/correct at depth 4 cap 512; `31/32` vs. `0/32` at depth 8), strictly bounded as external representation preprocessing (`EvalMath`: `REDESIGN_OR_PILOT_ONLY`).
- **Strongest reproducible negatives (preserved):** `BLC-07` bidirectional prompting (`-18.75 pp` depth 5–6, `-34.375 pp` depth 2–4; backward demo `0/64`), `BLC-08` chunk/inverse truncation (`chunk_inverse` `18/128` vs. `full` `84/128`; checker `1/8` vs. `8/8`; boundary recount `2` vs. `18` unique wins), `BLC-09A` cycle-training deficit (`-0.952 pp` vs. teacher-forced; `218/4,096 = 5.32%` wrong-but-consistent roundtrips), `BPD-T03` linear blowup (`rho > 1` on `10/12` roots; `v2c` `+0.141%` over zero on permutation, worse than zero on `sudoku4`), and `rlt01`–`rlt04` (`0` isolated FLAN-T5 patch advantage; adaptive gain `+0.098 pp`, Holm $p = 1.0$).

---

## 3. Quantitative Experiment Summary

### 3.1 CPU Phase 1 — Preregistered Primary Suite (`N = 64` roots/family, `192` roots total)

| Task (`D_obs`) | `forward_only` | `backward_only` | `joint` | `shuffled` (mean) | `joint - fwd` (Holm $p$) | `joint - bwd` (Holm $p$) | `joint - shuf` (Holm $p$) | 3-Way Synergy | Failure Mode / Mechanism |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `sudoku4_s1_all` (`24`) | `0.9748` | `0.9605` | `0.9420` | `0.9308` | `-0.0328` (`2.6e-18`) | `-0.0185` (`2.9e-9`) | `+0.0112` (`6.6e-6`) | **FAIL** | Capacity split hurts near-saturated forward (`97.5%`) |
| `sudoku4_s1_ambig` (`24`) | `0.9499` | `0.9128` | `0.8894` | `0.8808` | `-0.0605` (`4.2e-17`) | `-0.0234` (`3.5e-5`) | `+0.0086` (`5.1e-3`) | **FAIL** | Same capacity split on peer-ambiguous cells |
| `sudoku4_s2_auc` (`16`) | `0.9360` | **`0.9964`** | `0.9949` | `0.8341` | `+0.0588` (`8.9e-14`) | `-0.0015` (`3.5e-2`) | `+0.1607` (`3.3e-19`) | **FAIL** | **External symbolic substitution** (`bwd > joint`) |
| `perm_p1_acc` (`24`) | `0.6851` | `0.5005` | `0.6963` | `0.4958` | `+0.0112` (`1.75e-1`) | `+0.1958` (`1.2e-2`) | `+0.2004` (`2.7e-3`) | **FAIL** | Bimodal 0/100 cliff; null vs. `fwd`; full symbolic = `1.00` |
| `perm_p2_auc` (`16`) | `0.5079` | `0.5021` | `0.4887` | `0.5166` | `-0.0192` (`5.32e-1`) | `-0.0134` (`1.00`) | `-0.0279` (`1.00`) | **FAIL** | Pure null |
| `dag_l1_acc` (`24`) | `0.9109` | `0.4983` | `0.9158` | `0.9038` | `+0.0049` (`2.10e-1`) | `+0.4175` (`3.3e-19`) | `+0.0120` (`1.8e-4`) | **FAIL** | Non-invertible backward cone; `41/64` ceiling ties |
| `dag_l2_auc` (`16`) | `0.5502` | `0.5282` | `0.5467` | `0.5451` | `-0.0035` (`1.00`) | `+0.0185` (`4.2e-1`) | `+0.0016` (`1.00`) | **FAIL** | Pure null |

*Primary Gate Receipt:* `phase2_pilot_qualified = False (sudoku=False, logic=False)`. Preserved unmodified.

### 3.2 CPU Phase 1B — Fresh-Root Non-Saturated Diagnostic (`N = 64` fresh roots/family, `192` roots total)

| Task | `forward_only` | `backward_only` | `joint` | `shuffled` (mean) | `joint - fwd` (Holm $p$) | `joint - bwd` (Holm $p$) | EvalMath (`vs_fwd`, cal. `sham95`) | 3-Way Synergy | Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|:---:|---|
| `s9_proj_m1` (9×9 `p*m1`) | `0.2759` | `0.3528` | **`0.3936`** | `0.1933` | **`+0.1177`** (`3.3e-19`) | **`+0.0408`** (`1.7e-7`) | **`PILOT_SIGNAL_ABOVE_FLOOR`** (`0.1177 > 0.0980`) | **PASS** | Low-competence RNN (`27.6%`, `27.7%` peer errors) helped by `m1` |
| `s9_proj_sc` (9×9 `p*sc*m1`) | `0.2759` | **`0.5775`** | `0.5041` | `0.1875` | `+0.2282` (`3.3e-19`) | **`-0.0733`** (`2.3e-16`) | `PILOT_SIGNAL_ABOVE_FLOOR` | **FAIL** | Weak RNN degrades stronger 1-hop scarcity prior |
| `s9_cons_auc` (all cells, `16`) | `0.5867` | **`0.8639`** | `0.8578` | `0.5574` | `+0.2711` (`3.3e-19`) | `-0.0061` (`3.4e-2`) | `PILOT_SIGNAL_ABOVE_FLOOR` | **FAIL** | External symbolic substitution (`bwd > joint`) |
| `s9_cons_pl_auc` (peer-legal, `16`) | `0.5614` | **`0.7856`** | `0.7811` | `0.5291` | `+0.2197` (`3.3e-19`) | `-0.0045` (`1.7e-1`) | `PILOT_SIGNAL_ABOVE_FLOOR` | **FAIL** | External symbolic substitution even inside peer-legal slice |
| `p8_acc` (SDPA perm d=8) | `0.7097` | `0.4983` | `0.7080` | `0.4984` | `-0.0017` (`7.4e-1`) | `+0.2097` (`3.3e-19`) | `NO_POSITIVE_PILOT_SIGNAL` | **FAIL** | Logic negative; `d4=48.9%` vs. `d8=48.5%` |
| `d6_acc` (Horn DAG term d=6) | `0.7415` | `0.5017` | `0.7454` | `0.7250` | `+0.0039` (`7.8e-1`) | `+0.2437` (`2.1e-17`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.0039 < 0.1719`) | **FAIL** | Non-saturated (`75.8%`) logic still null vs. `fwd` |

*Diagnostic Gate Outcome:* `sudoku=True` (`s9_proj_m1` only), `logic=False` -> **Basil-1B BF16 logic pilot DISQUALIFIED / HELD**; **Conditional Frozen 7M TRM Sudoku Pilot** authorized to test whether `s9_proj_m1` survives at high neural competence.

### 3.3 Phase 2 Conditional Sudoku Pilot — Frozen 7M Attention-TRM (`N = 72` automorphism-disjoint eval boards, `48` `train_obs`, CPU `float32`, `0` weight edits)

Both independent pretrained checkpoints (`gaoxin492` SHA-256 `932b5e0d...` and `yagizdevre` SHA-256 `d6772339...`, `6,828,034` params, state-dict SHA-256 bit-identical before and after execution) replicated the exact same negative outcome at matched computation:

| Checkpoint | Task | `fwd_same` ($s$) | `fwd_next` ($s+1$) | `backward_only` | `joint` | `shuffled` | `joint - fwd_next` (Holm $p$) | `joint - bwd` (Holm $p$) | EvalMath (`vs_fwd`, cal. `sham95`) | 3-Way Synergy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|:---:|
| `gaoxin492` | `proj_m1_s1` | `0.6599` | **`0.7803`** | `0.2867` | `0.6599` | `0.3514` | `-0.1204` (`2.8e-6`) | `+0.3732` (`1.3e-21`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.224`) | **FAIL** |
| `gaoxin492` | `proj_m1_s2` | `0.7803` | **`0.8139`** | `0.2867` | `0.7803` | `0.3748` | `-0.0336` (`4.1e-2`) | `+0.4935` (`1.3e-21`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.259`) | **FAIL** |
| `gaoxin492` | `proj_m1_s4` | `0.8461` | **`0.8501`** | `0.2867` | `0.8461` | `0.3912` | `-0.0040` (`6.6e-1`) | `+0.5594` (`1.3e-21`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.196`) | **FAIL** |
| `gaoxin492` | `proj_sc_s1` | `0.6599` | **`0.7803`** | `0.4620` | `0.6606` | `0.3517` | `-0.1196` (`7.1e-6`) | `+0.1986` (`1.0e-16`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.224`) | **FAIL** |
| `gaoxin492` | `proj_sc_s2` | `0.7803` | **`0.8139`** | `0.4620` | `0.7805` | `0.3733` | `-0.0334` (`4.1e-2`) | `+0.3185` (`9.2e-16`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.259`) | **FAIL** |
| `gaoxin492` | `verify_s2` (`1-Brier`, `D=16`) | — | **`0.8787`** | `0.8723` | `0.8687` | `0.8470` | `-0.0100` (`5.9e-3`) | `-0.0036` (`1.3e-2`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.029`) | **FAIL** |
| `gaoxin492` | `verify_s4` (`1-Brier`, `D=16`) | — | `0.9009` | `0.9094` | `0.9103` | `0.8920` | `+0.0094` (`8.4e-11`) | `+0.0009` (`2.9e-1`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.009 < 0.023`) | **FAIL** |
| `yagizdevre` | `proj_m1_s1` | `0.6440` | **`0.7292`** | `0.2867` | `0.6440` | `0.3476` | `-0.0853` (`8.2e-2`) | `+0.3573` (`1.3e-21`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.268`) | **FAIL** |
| `yagizdevre` | `proj_m1_s2` | `0.7292` | **`0.7955`** | `0.2867` | `0.7292` | `0.3645` | `-0.0662` (`4.4e-7`) | `+0.4425` (`1.3e-21`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.321`) | **FAIL** |
| `yagizdevre` | `proj_m1_s4` | `0.8217` | **`0.8518`** | `0.2867` | `0.8217` | `0.3887` | `-0.0301` (`1.5e-2`) | `+0.5350` (`1.3e-21`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.297`) | **FAIL** |
| `yagizdevre` | `proj_sc_s2` | `0.7292` | **`0.7955`** | `0.4620` | `0.7302` | `0.3636` | `-0.0653` (`1.0e-7`) | `+0.2682` (`1.5e-13`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.321`) | **FAIL** |
| `yagizdevre` | `verify_s2` (`1-Brier`, `D=16`) | — | **`0.8644`** | `0.8473` | `0.8436` | `0.8211` | `-0.0208` (`4.9e-2`) | `-0.0037` (`2.9e-1`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.035`) | **FAIL** |
| `yagizdevre` | `verify_s4` (`1-Brier`, `D=16`) | — | **`0.8957`** | `0.8927` | `0.8866` | `0.8576` | `-0.0092` (`1.5e-4`) | `-0.0062` (`1.3e-3`) | `NO_POSITIVE_PILOT_SIGNAL` (`sham95=0.054`) | **FAIL** |

*Verification AUROC summary (`pooled_auc_all` / `per_board_nondeg`):*
- `gaoxin492`: `verify_s2` `fwd=0.8837` > `bwd=0.8559` > `joint=0.8464` > `shuf=0.7656` (nondeg `n=38`: `fwd=0.6847` > `joint=0.6586`); `verify_s4` `joint=0.9154` $\approx$ `bwd=0.9142` > `fwd=0.9043` (nondeg `n=24`: `joint=0.6163`, `d_bwd=+0.0086, p=0.54`, `d_fwd=+0.0440, p=0.064`).
- `yagizdevre`: `verify_s2` `fwd=0.8534` > `bwd=0.8137` > `joint=0.8079` > `shuf=0.7435` (nondeg `n=46`: `fwd=0.7261` > `joint=0.6553`); `verify_s4` `fwd=0.8971` > `bwd=0.8824` > `joint=0.8696` (nondeg `n=29`: `fwd=0.6723` > `joint=0.5936`).

---

## 4. Symbolic Consistency vs. Neural Competence Audit (`P2-C` & CPU Separation)

Across every fixture scale, local symbolic consistency strictly over-estimates neural competence because models place substantial mass inside the **consistent-but-wrong sub-fiber**:

| Family / Model | Step / Slice | Neural Competence | Exact Solve | Symbolic Consistency ($\Phi = 1$) | False-Consistency Gap ($\Delta_{\text{FC}}$) | Errors Already Inside `m1` |
|---|---|---:|---:|---:|---:|---:|
| CPU `blc_perm_logic` (`N=64`) | depth 6 | `47.6%` | — | — | `8.15%` (roundtrip) | — |
| CPU `horn_dag_logic` (`N=64`) | depth 5 | `92.1%` | — | `94.7%` (local gate) | `5.49%` | — |
| CPU `horn_dag_term_d6` (`N=64`) | depth 6 | `75.8%` | — | `87.0%` (local gate) | `17.53%` | — |
| CPU `sudoku9_benign_cpu` (`N=64`) | step 2 | `27.2%` | — | `72.3%` (1-hop given) | `45.18%` | `~62%` |
| Frozen TRM `gaoxin492` (`N=72`) | step 1 (`all` / `S4_stalled`) | `66.0%` / `52.1%` | `5.6%` / `0.0%` | `100.0%` / `100.0%` (given); `61.7%` / `44.1%` (board) | `34.0%` / **`47.9%`** (given); `13.2%` / **`16.6%`** (board) | **`100.0%`** |
| Frozen TRM `gaoxin492` (`N=72`) | step 16 (`all` / `S4_stalled`) | `92.1%` / `78.1%` | `84.7%` / `58.3%` | `100.0%` / `100.0%` (given); `92.2%` / `78.9%` (board) | `7.9%` / **`21.9%`** (given); `3.4%` / **`9.8%`** (board) | **`100.0%`** |
| Frozen TRM `yagizdevre` (`N=72`) | step 1 (`all` / `S4_stalled`) | `64.4%` / `50.9%` | `4.2%` / `0.0%` | `99.97%` / `100.0%` (given); `56.7%` / `40.7%` (board) | `35.6%` / **`49.1%`** (given); `12.6%` / **`15.8%`** (board) | **`99.94%`** |
| Frozen TRM `yagizdevre` (`N=72`) | step 16 (`all` / `S4_stalled`) | `84.8%` / `68.4%` | `65.3%` / `37.5%` | `99.75%` / `100.0%` (given); `84.6%` / `69.8%` (board) | `15.0%` / **`31.6%`** (given); `6.5%` / **`14.2%`** (board) | **`98.36%`** |

---

## 5. Mechanistic Interpretation (Dark Fibers + EvalMath) & Scope Boundaries

1. **Why Dark Fibers Proposition 1 explains the entire curve:** Sub-fiber refinement $\mathcal{F}_{x,v,b}^{\leftrightarrow} \subseteq \mathcal{F}_{x,v}$ strictly reduces error *if and only if* the backward constraint $\beta_t$ carries target-predictive information **not already measurable** in the forward observer $\mathcal{O}_t^{\to}$.
   - In a weak model (`TiedSudoku9RNN`), 1-hop given peer constraints are *not* yet internalized (`27.7%` violations), so `m1` strictly refines the fiber (`+11.77 pp` three-way synergy).
   - In a competent frozen 7M Attention-TRM, 1-hop given peer legality is already `100%` internalized by step `s = 1`, and remaining errors sit deep inside the locally legal sub-fiber (`err_in_m1 = 100.0%`), where an extra multi-hop forward ACT step (`s+1`) outperforms both 1-hop backward projection (`m1`, `sc*m1`) and matched-capacity `D=16` local consistency observers.
   - Where local proposal-vs-proposal board conflicts *do* detect errors (`verify_s4` on `gaoxin492` `S4_stalled`: `bwd = 0.8237` vs. `fwd = 0.7934`), they act as an **external symbolic verifier**, not synergistic latent compactification (`joint - bwd = +0.0009`, $p = 0.289$, below EvalMath's `0.0234` sham floor, and failing replication on `yagizdevre`).
2. **Strict Non-Overlap with *Nietzsche's Key*:** Every metric in `BLC-14` (`empty_cell_accuracy`, `one_minus_brier`, `binary_auroc`, `given_peer_consistency_rate`, `board_peer_consistency_rate`, $\Delta_{\text{FC}}$) is strictly **gauge-invariant** under arbitrary per-visit invertible state reparameterizations (Theory Note Proposition 5). `BLC-14` makes **zero** claims about cross-visit representation stability, drift norms, or state transport across recurrent visits.
3. **What remains open (and what is closed):**
   - **Closed / Falsified:** (a) Unindexed bidirectional prompting on frozen LLMs (`BLC-07`/`08`); (b) cycle-consistency training as a competence proxy (`BLC-09A`); (c) 1-hop local backward constraints adding matched-compute predictive value on top of competent frozen 7M Sudoku TRMs (`BLC-14` Phase 2) or on non-bijective / tied-lookup logic benchmarks (`BLC-14` Phase 1 + 1B, `256` roots).
   - **Open (not tested here):** Higher-order *multi-hop* verified symbolic constraints (e.g., exact AC-3 / unit-propagation fixed point or conflict-clause nogoods) paired with stalled search steps (`s >= 4` on `S4_stalled` only) under a wall-clock-matched (rather than step-matched) budget where external propagation is `1000×` cheaper than an extra Transformer ACT step. Any such test must still beat `backward_only` (the pure symbolic propagator) and clear EvalMath calibrated sham bounds on freshly sealed roots.
