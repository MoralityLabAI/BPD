# BPD-CYBORG-01 Protocol: Replacing One Recurrent Update with an Executable Program

- **Experiment ID:** `BPD-CYBORG-01`
- **Repository / Branch:** `MoralityLabAI/BPD` (`research/bpd-cyborg-01`)
- **Pinned Base Commit:** `2aeb7e100130a404a17641c2dfd9247430383314` (`research/lean_mechinterp/lvmi02`)
- **Separation from `COMP-ROBUST-01`:** Strictly separate experiment family. `BPD-CYBORG-01` replaces one recurrent update in a frozen three-visit TRM with a small deterministic executable program (and audits complement flow so partial splices are not mistaken for replacing the full visit); `COMP-ROBUST-01` adversarially challenges the complement of an edit.
- **Prior Art Grounding:**
  - `AGENTS.md` (repository handoff, evidence classes, EvalMath resolution, and cohort-sealing rules)
  - Pinned LVMI-02 report (`research/lean_mechinterp/lvmi02/RESULTS.md`)
  - *Cyborg Language Models* (Michael Ivanitskiy, `https://miv.name/clm-website/`): replacing latent neural components with transparent executable code and verifying behavioral preservation rather than mere latent agreement
  - *Adversarial Ablation as a More Robust Metric for Mechanistic Interpretability* (Asher, Dec 2026, `https://asher.earth/blog/mechanistic_faithfulness`): auditing whether state still flows through the untouched complement when splicing a sub-slice

## 1. Research Question

> Can a tiny, stateful deterministic program replace one recurrent update in a frozen three-visit LVMI-02 TRM, preserve the complete predicted behavior across all four registered reversible continuations, and transfer to the next visit without refitting?

High latent agreement (low MSE or high cosine similarity to the native post-update activation) is strictly a **secondary diagnostic**, never a pass.

## 2. Fixture, Disjoint Root Splits, and Non-Leakage Rules

- **Fixture:** Frozen 3-visit LVMI-02 integer TRM checkpoints (`d_model=8, d_ff=24, n_tokens=4, n_classes=4, scale=64`; `tied` = 524 total params / 488 block params; `untied` = 1,500 total params / 488 params per block). Does NOT touch the 7.4 GiB Dory BF16 weights. Original files under `research/lean_mechinterp/lvmi02/` remain completely unmodified.
- **Fit roots (ONLY):** Original LVMI-02 `transport_fit` roots `seeds = [10..17]` (`n = 8` per architecture, `tied` and `untied` fit separately).
- **Development roots (ALL exposed retained, ITT):** Original LVMI-02 `development` roots `seeds = [101..112]` (`n = 12` `v1_causal_iit` per architecture for the main contrast, plus `n = 12` `task_only` per architecture retained separately as a clean-vs-intervention split diagnostic). Zero failed roots are dropped.
- **Confirmation / Sealed Data:** None created, accessed, or claimed (`heldout_sealed = false`, `confirmation_authorized = false`, `confirmation_seeds = []`).
- **Strict Non-Leakage Fitting Rule:** Every fitted arm (`bounded_fsm`, `simple_lookup`, `tiny_mlp_h8`, `tiny_mlp_h16`, and the distinct `alignment_map`) observes **only** unlabeled native single-step Visit-2 transitions `(H^{(1)}[3][0:2], embed_op(op_2)[3:7]) -> flatten_persistent(H^{(2)})` across `V1_PREFIXES` (8 prefixes) × `OP_NAMES` (12 ops) = `96` transitions per fit root (`768` transitions total per architecture). **Zero** target answers ($s_3$), **zero** future inputs ($\text{op}_3$), **zero** oracle state labels ($s_0, s_1, s_2$), **zero** Visit-3 forward passes, and **zero** development roots enter candidate fitting.

## 3. Candidate Update Site, Interfaces, and Complement-Flow Audit

- **Primary site (same-visit):** Visit 2 (`visit_index = 1`, mapping $H^{(1)}, \text{op}_2 \mapsto H^{(2)}$).
- **Transfer site (next-visit, zero retuning):** Visit 3 (`visit_index = 2`, moving the **exact same frozen Visit-2 program** to map $H^{(2)}, \text{op}_3 \mapsto H^{(3)}$ directly before the frozen linear readout head `head(H^{(3)}[3])`).
- **Shared Input Interface (identical for every fitted arm):**
  - Pre-update state slice: `H^{(v-1)}[3][0:2]` (`2` integers — the designated LVMI-02 causal subspace).
  - Current input: `embed_op(op_v)[3:7] = [a_rot, a_ref, bx, by]` (`4` integers — lossless active coordinates of Token 2).
- **Primary Write Interface (`full_bundle_24d` — 100% update takeover, 0% complement flow):**
  - Overwrites all `24` coordinates of the minimal causally upstream persistent state `(Token 0, Token 1, Token 3)` (proven complete in LVMI-02's Lean theorem `token2_not_causally_upstream`), completely bypassing the native `IntegerBlock` at that visit. Remaining visits and the readout head stay 100% frozen.
- **Companion Complement-Flow Audit (`narrow_2d_slice`):**
  - Replaces only `Token 3 [0:2]` (`2` integers) while leaving the `22D` complement `(Token 0, Token 1, Token 3[2:8])` computed by the native block.
  - Explicitly measures: (i) **complement-carry floor** (`zero_replace` and `identity_replace` survival on `Token 3 [0:2]`), and (ii) **complement-conflict override rate** (when a counterfactual state $s^* \neq s_{\text{native}}$ is spliced into `Token 3 [0:2]` while the untouched `22D` complement carries the native update). This prevents a partial slice splice from being mistaken for replacing the whole visit.

## 4. Candidate Program & Hard Controls (Matched Inputs, Data, Interface, Budget)

| Arm | Type | Read Input | Write Output | Size / Parameters | Fitting Budget & Exposure |
|---|---|---|---|---|---|
| `intact` | Frozen TRM baseline | Full `4x8` | Native `24D` | `488` block ints (`524` / `1500` total) | Frozen LVMI-02 checkpoint |
| `zero_replace` | Null control | None | `[0]*24` (or `[0,0]`) | `0` | None |
| `identity_replace` | Skip-visit control | `H^{(v-1)}` | `H^{(v-1)}` unchanged | `0` | None |
| `bounded_fsm` | **Candidate executable program** | `2D + 4D` | `24D` (or `2D`) | **`152` ints** (`8` centroids + `48` 2-bit rules + `96` prototype ints; `64` ints in 2D) | Deterministic unsupervised $K=4$ k-means++ (50 iters) on `768` fit-root Visit-2 transitions; **zero floats, zero matmuls, zero ReLUs** |
| `simple_lookup` | Flat memorize-cell control | `2D + 4D` | `24D` (or `2D`) | `1,160` ints (`8` centroids + `48×24` table; `104` ints in 2D) | Exact same $K=4$ encoder & `768` transitions, no 4-state bottleneck |
| `tiny_mlp_h8` | Size-matched learned control | `2D + 4D` | `24D` (or `2D`) | `272` ints (`6→8→24`, ReLU, `scale=64`) | `2,400` cosine AdamW steps (`lr=0.02→0.001`), MSE on exact same `768` transitions, seed `20261219` |
| `tiny_mlp_h16` | Native-block-matched hard learned control | `2D + 4D` | `24D` (or `2D`) | `520` ints (`6→16→24`, ReLU, `scale=64`) | Exact same `2,400`-step budget & `768` transitions |
| `matched_dose_shams` (`×4`) | Exact-dose structural sham | `2D + 4D` | `H_pre + P_k(Δ_fsm)` | `4` derangements (`70001..70004`) | Exact integer $L_2^2$ displacement match on 100% of cases |
| `matched_random_write` | Exact-dose isotropic random write | `2D + 4D` | `H_pre + rand(‖Δ_fsm‖²)` | Seed `80001` | Exact integer $L_2^2$ displacement match on 100% of cases |
| `fsm_v3_aligned` | **Distinct alignment arm** (Visit 3) | `24D → A_int → 2D + 4D` | `24D` | `152` + `50` alignment ints (`2×24 + 2`) | Ridge ($\lambda=0.1$) fit strictly on fit-root unlabeled `(H^{(2)}, c_pre2[q2_hat])`; **zero oracle labels, zero Visit-3 data** |
| `exact_task_oracle_diag` | **DIAGNOSTIC ONLY (privileged rule)** | `2D + 4D` | `24D` | Exact $\mathbb{Z}_4$ rule `(a*s+b) mod 4` + fit prototypes | Privileged task transition diagnostic only; never counted as a candidate arm |

## 5. Behavioral Scoring, Failure Gates, Timing, and EvalMath Contract

- **Independent statistical unit:** 1 independently trained 3-visit model root (`n = 12` per architecture). Repeated prefixes, continuations, or counterfactual pairs within a root never increase `n`.
- **Primary evaluation bank:** All `32` balanced prefixes `V1_PREFIXES × DEV_REVERSIBLE_OPS` (spanning all 4 `s1`, 2 distinct `op1` histories & both nuisances per `s1`, and all 4 reversible `op2 ∈ {ID, INC, DEC, ADD2}`), crossed with all 6 `DEV_OPS` (`{ID, INC, DEC, ADD2}` reversible + `{RST0, RST2}` reset). Exact `16`-prefix `V2_RECIPIENTS` parity and `48` opposite-state / `16` same-state counterfactual override pairs are reported alongside.
- **Primary outcome:** Joint (simultaneous) correctness across all four registered reversible continuations `{ID, INC, DEC, ADD2}` (`rev_sim_rate`).
- **Additional required metrics:** Exact wrong-to-right recovery and intact-to-wrong losses, reset joint correctness (`{RST0, RST2}`), reset clean-to-wrong corruption, same-state/alternate-history clean-to-wrong corruption, per-root paired effects with 10,000-resample root-bootstrap 95% CIs and Holm-adjusted exact root sign tests, actual pre-state radius $\|H_{\text{pre}}\|_2$, actual update displacement $\|\Delta\|_2$ and relative dose, secondary latent MSE/cosine diagnostics (segregated), and end-to-end latency (including state extraction and writes).
- **Planned Holm family (`m = 4`):**
  1. `tied V2`: `bounded_fsm − max_matched_sham`
  2. `tied V3 direct`: `bounded_fsm − max_matched_sham`
  3. `tied V2`: `bounded_fsm − tiny_mlp_h16`
  4. `tied V3 direct`: `bounded_fsm − tiny_mlp_h16`
- **Gates (`G1–G7`):**
  - `G1_preserve_behavior`: `mean(rev_sim_rate) >= 0.80` AND `mean(fsm − intact) >= -0.10`.
  - `G2_beat_nulls_and_shams`: `mean(fsm − max(zero, identity, max_sham)) > 0.15`, bootstrap 95% CI lower `> 0`, Holm sign `p < 0.05`.
  - `G3_hard_control_audit`: report all paired contrasts vs `simple_lookup`, `tiny_mlp_h8`, and `tiny_mlp_h16`.
  - `G4_reset_and_corruption`: `rst_sim_rate >= 0.90`, `reset_clean_to_wrong <= 0.05`, `same_state_clean_to_wrong <= 0.05`.
  - `G5_complement_audit`: `full_bundle_24d` has `0` complement dims leaked; `narrow_2d_slice` explicitly quantifies complement carry & conflict override.
  - `G6_cross_visit_transfer`: evaluate frozen Visit-2 program at Visit 3 with zero retuning (`v3_direct`) and separately with fit-root alignment (`v3_aligned`); if `v3_direct` misses `G1`, explicitly report direct transfer as a negative/partial result.
  - `G7_evalmath_strict`: run vendored pinned EvalMath `preflight.py` (`641088594873f15eb01d3880449c56867b6d788a`) with `--report --strict` and preserve exact v2 reports and exit code.
- **Timing & RTX 3050 Policy:**
  - Exact integer CPU deployment is timed end-to-end (`time.perf_counter_ns()`, single-threaded, 3 warmup + 25 timed passes over `192` evaluations/pass including state extraction, op encoding, transition execution, state write, and downstream frozen inference).
  - RTX 3050 CUDA (`PyTorch 2.6.0+cu124`) is used for matched PyTorch training/batched-inference benchmarks (after verifying `nvidia-smi` shows zero competing workloads and `< 3 GiB` cap, checking `.vramorama/leases`, and recording VRAM peaks and GPU temperature). No downloads, remote calls, paid compute, or external GPU fallback.
