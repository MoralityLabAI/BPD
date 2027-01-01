# BD-EXIT-01 Preregistration — Calibrated Adaptive Loop Depth (Native Gimme Schemas)

**Frozen:** Before extracting or inspecting `cal` or `test` splits (`2027-01-01`).  
**Branch:** `research/bd-exit-01-native-gimme` (isolated from sibling `research/bd-exit-01` worktree)  
**Predecessor & Anchors:**
- **Astra 04–07:** `MoralityLabAI/RSITopology@b2bc6bfff489c2cb32d8029b6f3cef705a17e407` (`research/kdv-holonomy-01/resolution/PROOF.md`, `fixed/README.md`, `fixed/GAP.md`): *long resolution trajectories can retain fixed flux, so never equate stationary geometry with correctness.*
- **Deli-overlay #483:** `MoralityLabAI/BPD@f3fb60c732d026f2c48dc4438ff23164279de7da`
- **Checkpoints (`AlephFunk/qwen-gimme-02-30m-checkpoints@051b3bacec69efaff875b9889216bba679101d5b`):**
  - `30m_q2_ord` (nested `P4 ((A4)^2 B4 M4)^2 C8`, 44 visits): SHA-256 `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180`
  - `30m_q1_ord` (flat `P4 A4^4 B4^2 M4^2 C8`, 44 visits): SHA-256 `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d`

## 1. Phase-0 Competence Gate (`train` Slice Only, `4` Roots/Family)

All four exact math parity checks passed on both checkpoints (`wy_vs_seq_max_abs_err = 1.34e-07`, `prefix_cache_max_abs_err <= 3.58e-07`, `jvp_vs_fd_rel_err <= 6.64e-04`, `jvp_sparse_vs_full_rel_err <= 1.10e-06`).

- **Retained competent families (3):**
  1. `kv_recall` (`30m_q2_ord`: `87.5%` / `75.0% both_cf`; `30m_q1_ord`: `100.0%` / `100.0% both_cf`)
  2. `kv_early_prior` (`30m_q2_ord`: `100.0%` / `100.0% both_cf`; `30m_q1_ord`: `100.0%` / `100.0% both_cf`) — Astra 04–07 false-convergence stress family (2× early binding before late override)
  3. `logic_dependency` (`30m_q2_ord`: `75.0%` / `75.0% both_cf`; `30m_q1_ord`: `81.2%` / `75.0% both_cf`) — 7-node topological `i < j` DAG `ready_count` digit
- **Excluded at-chance family (1):**
  - `logic_state_cf` (`30m_q2_ord`: `18.8%` / `0.0% both_cf`; `30m_q1_ord`: `12.5%` / `0.0% both_cf` vs `20.0%` chance)

## 2. Disjoint-Root Splits (`sealed_reads == 0`)

Generated via `bd_exit_native/cohorts.py` using strictly fresh seed bands (`2027810001..`, `2027815001..`, `2027820001..`), disjoint from all prior Gimme/DELI/BAE/sealed bands:
- **`train`**: `20` roots/family × `3` families = `60` roots (`240` plays) — fits all scalers, L2-logistic weights, `reg_lambda` 4-fold root-grouped CV, and stationary-geometry quartiles.
- **`cal`**: `10` roots/family × `3` families = `30` roots (`120` plays) — calibrates exit thresholds `τ(B)` to target budgets `B ∈ {24, 28, 32, 36}` visits ONLY.
- **`test`**: `20` roots/family × `3` families = `60` roots (`240` plays) — untouched single-shot final evaluation.

## 3. Candidate Exit Grid & Real Coda Execution

Eight hybrid-period stage exits `k ∈ {0..7}` at `visit_idx ∈ (7, 11, 15, 19, 23, 27, 31, 35)`, each executed through the **real 8-block terminal coda `C8` (`phys 16..23`)**, yielding total visits `16, 20, 24, 28, 32, 36, 40, 44`. Online exit scores are strictly causal (zero peeking at future stages or gold labels).

## 4. Signals & Exact Causal JVP Transport Residual

1. **Matched local JVP transport residual (`k >= 1`, exact `torch.autograd.forward_ad` sparse last-token causal Jacobian of completed stage `F_k: h_{k-1} -> h_k` along incoming displacement tangent `u = normalize(h_{k-1} - h_{k-2})`):** `jvp_avail`, `jvp_transport_resid`, `jvp_gain`, `jvp_log_gain`, `jvp_cos`, `jvp_unit_resid`, `jvp_readout_gain`, `jvp_readout_resid` (projected onto unsupervised `normalize(W[top1] - W[top2])`).
2. **State displacement:** `disp_rel`, `disp_cos_step`, `disp_ratio`, `disp_dir_cos`, `same_phys_cos`, `has_prev_phys`.
3. **Pre-Coda logit margins (unsupervised):** `lens_cand_margin`, `lens_cand_prob_max`, `lens_cand_entropy`, `lens_vocab_margin`, `lens_pred_stable_1`, `lens_pred_run_len`, `lens_margin_delta`.
4. **Trajectory energy (Astra 04–07 flux proxies):** `energy_state`, `energy_kinetic`, `energy_path_cum`, `energy_efficiency`, `energy_norm_ratio`, `energy_flux_curl`.
5. **Depth indicator:** `exit_depth_frac = k / 7.0` (ablated explicitly in `full_no_depth`).

## 5. Policy Ladder, Ablations & Compute Accounting

- **Targets:** Primary `correct_match` (`pred_c8(k) == gold ∧ pred_c8(k) == pred_c8(7)`); secondary label-free `match_full` (`full_all_selfsup`, `full_no_jvp_selfsup`).
- **Comparators at equal compute (raw visits AND MAC-adjusted effective visits including sparse JVP & full-vocab lens costs; naive full-sequence JVP & eager Python wall-clock reported separately as caveats):**
  - Fixed depths `k=0..7` + exact adjacent fixed-depth mixture
  - Random exits (`100` seeds, truncated-geometric hazard matched to expected visits)
  - Ordinary recurrent convergence (`disp_rel <= τ`)
  - Margin-only (`lens_cand_margin >= τ` scalar AND 7-feature `margin_only` logistic)
  - Signal & LOO ablations (`jvp_only`, `displacement_only`, `energy_only`, `geom_no_margin`, `full_no_jvp`, `full_no_disp`, `full_no_energy`, `full_no_depth`, `full_all`, `full_all_selfsup`, `full_no_jvp_selfsup`).

## 6. Anti-Triviality Gate & Verdict Criteria

- **Anti-triviality gate:** Any policy with `frac_at_tmin >= 0.98`, `frac_at_tmax >= 0.98`, or `saved_visits_frac < 0.05` is explicitly rejected from winning claims.
- **`PASS`:** Non-trivial interior policy (`saved_eff_visits_sparse >= 0.10`), task preservation Δ vs `t_max` root-cluster 95% CI lower bound `>= -0.05`, worst-family regression `>= -0.10`, strictly lower `AURC` than fixed-depth mixture, random exits, and `ord_conv_disp`, AND either `full_all` beats `full_no_jvp` at equal compute OR `jvp_transport_resid`/`jvp_readout_gain` separates false convergence inside `low_disp_stationary` (`AUROC > 0.50`).
- **`CONDITIONAL`:** Beats fixed-depth/random/`ord_conv_disp` non-trivially while JVP marginal lift over `margin_only`/`full_no_jvp` is inconclusive/null or only holds under MAC-adjusted (not eager Python wall-clock) accounting.
- **`FAIL`:** Trivial collapse, worse than matched fixed-depth/random/margin-only baselines, or severe worst-family / false-convergence failure.

## 7. Astra 04–07 False-Convergence Audit

Freeze bottom-quartile thresholds of `disp_rel`, `energy_kinetic`, and `energy_efficiency` strictly on `train`. On `test` exits `k ∈ 1..6`, measure `wrong_rate`, `flip_later_rate`, `false_conv_any_rate`, and `lost_full_right_rate` inside stationary-looking subsets (overall and by family), and compute AUROC of every signal at detecting `false_conv_any` *conditioned on already looking stationary by `disp_rel <= q25`*.
