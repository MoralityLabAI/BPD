# BPD-ROT-JEPA-01: Cross-Visit Causal Edit Transport on Frozen Unary TRMs (Preregistered Protocol)

## 1. Question and Scientific Rationale

Does a compact damped-rotation predictor transport a causal BPD edit across recurrent visits of a frozen unary TRM better than raw same-coordinate transport or a matched-budget real linear operator?

This study follows four pinned constraints:
1. **FDN-07 unary gym and continuation contract** (`MoralityLabAI/BPD@26f5f54e3442e0a6c56a1814b81ca9060a5b62b4`): 14,082-parameter `PureSudokuTRM` on the 2-state unary algebra (`I, X, Z, O`), 20 one-/two-operation continuations (`6` reversible words `I, X, II, IX, XI, XX`; `14` reset-containing words), and radius-preserving 90-degree $L$-state geometry.
2. **SUB-06 wrong-clock discipline** (`MoralityLabAI/BPD@2a8e0f59d96a3455617b9cc58ef1411248b4b205`): independently fitting a wrong-clock model with the same optimizer budget recovered 92.9% of the apparent aligned-clock advantage; therefore our wrong-clock control is fitted independently from scratch under identical budget, never via a weak post-fit shuffle alone.
3. **LVMI-02 cross-visit transport design** (`MoralityLabAI/BPD@1c6ee94a5a8f8faade7f488fb8cbe68046910681`): separate raw shift, train-fit transport, shuffled-map sham, wrong-clock control, and full upstream-state swap (as a separate diagnostic); a failed narrow write does not distinguish coordinate rotation from missing upstream state.
4. **TGR-SPECTRAL-JEPA-01 negative result** (`patrickdugan/TranscendgramReals@6cb1be8aea40753de4fce61f719badb4e25fd581`): damped rotation blocks $e^{-\gamma k} R(2\pi f k)$ must beat matched controls on actual downstream behavior, not merely on latent reconstruction MSE.

## 2. Frozen Model, Root Splits, and Independence Unit

- **Architecture:** `PureSudokuTRM(hidden_size=32, num_heads=4, l_layers=1, h_cycles=1, l_cycles=1, puzzle_emb_len=1, seq_len=1)` (14,082 parameters, CPU FP32, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`).
- **Teacher training:** 128 AdamW steps (`lr = 0.004`, gradient norm clip `2.0`) on all 128 length-3 unary programs (`roster(3)`) with intermediate cross-entropy supervision at visits `0, 1, 2, 3`. Training on length-3 programs ensures clean models retain ~99–100% accuracy through target visits `4..6` plus 2-step continuations. After teacher training, all TRM weights are frozen (`eval()`, `requires_grad_(False)`), SHA-256 hashed, and never receive gradients during predictor fitting.
- **Disjoint seed splits** (disjoint from all prior FDN-03..FDN-07 seeds and from each other):
  - `SMOKE_SEED = 1261399` (engineering smoke only; reduced budgets; excluded from all scientific statistics).
  - `TRAIN_SEEDS = 1261301..1261308` (8 training model roots).
  - `TUNE_SEEDS = 1261311..1261314` (4 separate tuning model roots).
  - `DEV_SEEDS = 1261321..1261332` (12 fresh development model roots).
- **Independent unit:** One independent fresh development model root (`n = 12` dev roots, each with its own random initialization and random 6-of-10 token assignment within the fixed unary algebra). Prefixes (`128`), visits, arms, and continuations (`20`) are repeated measurements within a root and never counted as extra independent units.
- **Sealing:** No confirmation cohort is created, read, or authorized (`heldout_sealed = false`, `confirmation_authorized = false`).

## 3. Paired Edit Trajectory and Visit Schedule

- **Base visit and prefixes:**
  - Development scoring prefixes: all `128` length-3 prefixes (`roster(3)`) at base visit `r = 3` (within-root measurement resolution `1/128`).
  - Within-root fitting prefixes: strictly the `42` length `0..2` prefixes (`roster(0) + roster(1) + roster(2)`), disjoint in length from `roster(3)`, with zero evaluation-future access.
- **Visit-`r` opposite-bit donor edit vs. matched sham:**
  - Opposite-bit donor $L$-edit: nearest opposite-bit training donor in `roster(0..2)` by flattened-$L$ Euclidean distance, applied via FDN-07's radius-preserving 90-degree $L$-sphere rotation (`H` bitwise untouched).
  - Matched-dose shams: 4 deterministic antithetic pairs (`M = 8` matched-dose 90-degree $L$-sphere random tangent edits, `H` bitwise untouched). Antithetic pairing enforces exact dose matching at visit `r` while cancelling zero-mean linear sham noise at visit `r` and subtracting the exact nonlinear dose-matched sham transient at visit `r + k`.
  - Paired initial difference: $\delta^{(r)} = L_{\text{don}}^{(r)} - \frac{1}{8}\sum_{m=1}^8 L_{\text{shm}, m}^{(r)} \in \mathbb{R}^{64}$.
- **Intervening visit clock (before any answer/continuation tokens):**
  - **Primary clock stream:** Autonomous `X` (bit-flip, `op = 1`) applied identically to the clean, donor, and 8 sham continuations for gap `k` visits, producing target difference $\delta^{(r+k)} = L_{\text{don}}^{(r+k)} - \frac{1}{8}\sum_{m=1}^8 L_{\text{shm}, m}^{(r+k)}$. Using `X` produces genuine period-2 phase evolution across visits (`k = 1` odd, `k = 2` even, `k = 3` odd), preventing the SUB-06 stationary-input degeneracy.
  - **Training gaps:** `k in {1, 2}`.
  - **Prespecified primary visit pair:** `visit 3 -> visit 4` (`k = 1`).
  - **Prespecified secondary unseen longer gap:** `visit 3 -> visit 6` (`k = 3`, excluded from all fitting and tuning).
  - **Secondary diagnostic clock stream (non-primary):** Repeated `I` (`op = 0`) at `k = 1` and unseen `k = 3` on the same frozen roots.
  - **Secondary visit-`r` donor diagnostic (non-primary):** FDN-07 L-only `maximin6`-optimized visit-`r` edit (32 AdamW steps on the 42 length `0..2` training prefixes only, `H` untouched) vs. the same 8 antithetic shams, checking sensitivity to visit-`r` edit potency.

## 4. Predictor Parameterizations, Gauge Symmetry, and Budget Matching

For flattened $L$-delta dimension $D = 64$ and $b$ rotation blocks (rank $r = 2b$):

1. **Damped-rotation low-rank operator (`rot`):**
   $$T_{\text{rot}}(k) = U \, \Lambda_{\text{rot}}(k) \, V^T, \qquad \Lambda_{\text{rot}}(k) = \bigoplus_{j=1}^b e^{-\gamma_j k} \begin{pmatrix} \cos(2\pi f_j k) & -\sin(2\pi f_j k) \\ \sin(2\pi f_j k) & \cos(2\pi f_j k) \end{pmatrix}$$
   with $\gamma_j = \operatorname{softplus}(\tilde{\gamma}_j) > 0$, implemented purely as real $2 \times 2$ rotations. Fitted parameters: $4bD + 2b$ (`516` at $b=2, r=4$; `1,032` at $b=4, r=8$).
2. **Matched-budget real low-rank linear operator (`real`):**
   $$T_{\text{real}}(k) = U \, A^k \, V^T, \qquad A \in \mathbb{R}^{r \times r}$$
   with identical rank $r = 2b$, identical $U, V \in \mathbb{R}^{64 \times r}$, and identical step-0 initialization ($U_0, V_0$ bitwise identical; core initialized to $0.8 I_r$ for both arms: $A_0 = 0.8 I_r$, $f_0 = 0$, $\gamma_0 = -\ln(0.8)$). Fitted parameters: $4bD + r^2$ (`528` at $r=4$, `+12 / +2.3%`; `1,088` at $r=8$, `+56 / +5.4%` in favor of `real`; exact mismatch documented).
3. **Independently fitted wrong-clock control (`wrong_clock`):**
   Identical architecture, parameter count, initialization, training sample count, and AdamW budget as `rot`, trained from scratch with swapped gap labels (`k = 1 <-> k = 2`), then evaluated at the true gap `k`.
4. **Raw same-coordinate transport (`raw`):** Copies $\delta^{(r)}$ unchanged ($\hat{\delta}^{(r+k)} = \delta^{(r)}$).
5. **Shuffled-map sham (`shuffled`):** Fixed deterministic derangement permutation of the 64 output coordinates of `rot`'s proposal (moving every coordinate off itself).
6. **Matched random tangent shams (`sham0..sham3`):** Four deterministic Gaussian tangent L-edits at the exact same realized chord.
7. **Diagnostics (not primary comparators):**
   - `samebit_clean_ctrl`: nearest *same-bit* donor-minus-sham direction at visit `r` applied at the exact same physical dose (clean-state corruption control).
   - `oracle_delta_L`: actual rolled-forward $\delta^{(r+k)}$ patched into clean $L^{(r+k)}$ at the exact same 90-degree L-only dose (`H` untouched).
   - `l_only_swap` $(H_{\text{clean}}^{(r+k)}, L_{\text{don}}^{(r+k)})$, `h_only_swap` $(H_{\text{don}}^{(r+k)}, L_{\text{clean}}^{(r+k)})$, `full_upstream_swap` $(H_{\text{don}}^{(r+k)}, L_{\text{don}}^{(r+k)})$, and `clean_opp_donor_HL` (nearest clean opposite-bit $(H, L)$ at target visit) — unmatched missing-state localization diagnostics.

### Cross-Root Gauge Symmetry & Two Prespecified Lanes
Independent `PureSudokuTRM` roots have exact $S_{32} \ltimes \{\pm 1\}^{32}$ hidden-channel initialization symmetry across seeds, so no raw 64D low-rank matrix $U \Lambda(k) V^T$ can align hidden channels across independently initialized roots. To test both hypotheses cleanly without confounding coordinate gauge with dynamics:
- **Primary registered lane (`within_root`, `planned_comparisons = 1`):** Hyperparameters (`blocks in {2, 4}` shared across `rot`/`real`/`wrong_clock`; `lr in {0.01, 0.03}` and `wd in {1e-4, 1e-2}` per arm; `240` AdamW steps, grad clip `2.0`, MSE on `k in {1, 2}`) are tuned strictly on `TUNE_SEEDS` (`1261311..1261314`) and frozen before touching `DEV_SEEDS`. On each fresh development root (`1261321..1261332`), `rot`, `real`, and `wrong_clock` are fitted strictly on that root's `42` length `0..2` prefixes (`k in {1, 2}`) and scored on all `128` length-3 prefixes at `k = 1` (primary) and unseen `k = 3` (secondary).
- **Companion cross-root lane (prespecified secondary, never promoted over primary):** Fits ONE shared raw-64D operator (`cross_raw_rot`, `cross_raw_real`, `cross_raw_wrong_clock`) AND ONE channel-gauge-equivariant $2 \times 2 \otimes I_{32}$ operator (`cross_equiv_rot`, `cross_equiv_real`, `cross_equiv_wrong_clock`) literally on `TRAIN_SEEDS` (`1261301..1261308`), tunes on `TUNE_SEEDS` (`1261311..1261314`), and scores the frozen maps verbatim on fresh `DEV_SEEDS` (`1261321..1261332`).

## 5. Exact Physical Dose, Feasibility Rule, and Pre-Projector Diagnostic

- At application (float64 geometry, FP32 inference), every candidate direction $q \in \mathbb{R}^{2 \times 32}$ is projected onto the per-token target $L^{(r+k)}$ tangent space $t = q - \langle q, u \rangle u$ ($u = L / \|L\|$) and applied via exact 90-degree radius-preserving rotation $L' = \|L\| t / \|t\|$ (realized per-token chord $\sqrt{2}\|L_j\|$, radius preserved, `H` bitwise identical).
- **Zero/infeasible proposals:** If any token has $\|t\| \le 10^{-10}$ (while $\|L\| > 10^{-10}$) or any non-finite entry, the proposal is marked `infeasible`, **counted as a behavioral failure (`0` hits)** rather than dropped or replaced by a fallback, and logged in `infeasible_count`.
- **Certificate gate:** Fail closed if any feasible L-only arm exceeds `1e-4` on `l_radius`, `l_chord`, `head`, or `h_diff > 0.0`.
- **Pre-projector BPD state diagnostic (no SADL bridge, no optimizer changes):** Log leave-one-out linear separability and Euclidean separation of the counterfactual bit and donor-vs-sham distinction in pre-projector `L`, `H`, `H_null`, `H_vis`, pre-RMSNorm block residuals (`L_pre_norm`, `H_pre_norm`), and post-projector `lm_head` logits for a separate follow-up.

## 6. Primary Outcome, Vetoes, and EvalMath Strict Preflight

- **Primary outcome (`planned_comparisons = 1`):** Paired change per independent dev root in simultaneous correctness across all six reversible continuation words (`rev_all`, `128` prefixes/root) at `visit 3 -> 4` (`k = 1`, `X` clock): `rot - real`.
- **Worthwhile gain:** `+10 pp` (`scientific_min_effect = 0.10`); hypothetical planning target `+20 pp` (`target_effect = 0.20`); within-root resolution `1/128`.
- **Advancement vetoes (all frozen prior to readout):**
  1. Root-mean primary `rot - real >= +10 pp`.
  2. Pooled `rot` `rev_all` exceeds `raw` same-coordinate transport.
  3. Pooled `rot` `rev_all` exceeds independently fitted `wrong_clock`.
  4. Pooled `rot` `rev_all` exceeds `shuffled` and every matched random sham `sham0..sham3`.
  5. Reset preservation & clean corruption: pooled reset accuracy drop relative to `clean` `<= 5 pp` AND gross clean-to-wrong reset corruption rate `<= 5%`.
  6. Physical delivery: zero certificate violations (`<= 1e-4`, `h_diff == 0.0` for all feasible L-only arms); infeasible proposals retained as failures.
- **Decision rules:**
  - Lower latent MSE without better behavioral `rev_all` does NOT pass.
  - If both `rot` and `real` beat `raw` and controls but tie each other (`|rot - real| < 10 pp`), report transport without a spectral advantage.
  - If only `full_upstream_swap` / `h_only_swap` works, report missing upstream state before drawing coordinate-rotation conclusions.
- **EvalMath:** Run pinned `vendor/evalmath_preflight.py` (exact Git blob `bc45006d675378ab963aae42dd3270939e25e150` from `MoralityLabAI/EvalMath@641088594873f15eb01d3880449c56867b6d788a`) with `--report --strict`, `alpha = 0.05`, `95/95` sham tolerance, 6 root-level sham contrasts (`4 sham_j - clean`, `2 sham_j - sham_{j+1}`), `confirm_units_planned = 64`, preserving the exact exit code. Twelve independent dev roots do not calibrate the 95/95 tail (minimum 59 independent roots required).
