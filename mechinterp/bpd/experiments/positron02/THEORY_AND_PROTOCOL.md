# POSITRON-02: Theory & Prospective Protocol for Grounded Recurrent Observability

**Program:** `POSITRON-02` — *Grounded Recurrent Observability*  
**Parent Anchor:** `POSITRON-01` @ `889e4cb6` (`research/positron01-learned-bidirectional-interpretability`, 12/12 kernel-checked Lean 4.35.0 theorems)  
**Pinned Foundations:**
- Unmodified `evalmath_preflight.py` — Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`
- `GAUGE-05` (`6352667aa22181283794f6631d0a584fad0ed58f`) — frozen Nanbeige BF16 collector parity, MAM-01 non-compensatory floors, and sorted-BLAKE3 split disjointness witness
- `BLC-22` (`7aa7e7d60e1a580189b1ce409b761715c1e5711e`) & non-sealed `BLC-23` (`3fea310d01490f039dc803e709331f0e533ef703`) — Stagecraft counterfactual quads and flip-vs-rewrite sensitivity (`M_SNR`)
- `NietzscheKey` (`d48c5360d06aa4918cc0512cb1929973fbf70de4`) — Perspectival Transition Atlas (`RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`) with explicit `UNKNOWN` abstention
- `EvalMath` MAM-02 multi-objective frontier (`MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`)

**Current Execution Envelope:** `DRY_RUN_CPU_QUALIFICATION_ONLY` (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`, `awaiting_approved_vramorama_lease = true`, `live_nanbeige_prospective_executed = false`, `confirmation_authorized = false`, `production_safety_claim = false`).

---

## 1. Scientific Extension from POSITRON-01 to POSITRON-02

`POSITRON-01` proved (in pure Lean 4.35.0 and on a synthetic 24-dim coupled recurrent system) that exact forward–backward adjoint conservation $\langle \lambda_k, v_k \rangle = \langle \lambda_0, v_0 \rangle$ and high static Euclidean reconstruction fidelity ($R^2 > 0.85$) neither imply state reversibility, nor semantic preservation, nor faithful causal perturbation attribution. Instead, grounded commutation requires:
1. Non-zero observability outside the dark fiber $K_s = \ker Dq(s)$,
2. Calibrated support boundaries emitting explicit `UNKNOWN` abstention outside support,
3. Calibrated probability uncertainty beating both terminal output confidence and permuted-intrinsic shams, and
4. Simultaneous clearance of non-compensatory behavioral, causal, calibration, and hardware-latency floors.

`POSITRON-02` operationalizes this full certificate on fresh, benign **Stagecraft counterfactual-quad worlds** mapped to the exact architectural contract of frozen **`Nanbeige/Nanbeige4.3-3B` BF16** (`22 layers × 2 loops = 44 visits`, `d = 3072`, `rope_theta = 120,000,000`, macro-stages at visits `[10, 21, 32, 43]`) across four diagnostic axes:

### 1.1 Missing-Support Observability (Mahalanobis + Observability-Gramian Chart)
Let $H_{\text{macro}} = (h^{(0)}, h^{(1)}, h^{(2)}, h^{(3)})$ denote a trajectory's 4 macro-stage states and let $V_{\text{adj}}$ denote the low-rank adjoint subspace extracted strictly from read-only VJP costates $\Lambda_m = J_{\Phi_m}^\top \dots J_{\Phi_2}^\top w_q$ on readout-blind calibration roots (`cal_readout_blind`, **zero oracle task labels**). Two complementary readout-blind invariants govern whether a new trajectory lies inside calibrated observable support:
1. **Scale-Invariant Residual Mahalanobis Distance ($D_M^2$):** Computed on unit-normalized trajectory means $\tilde{h} = \bar{h} / (\|\bar{h}\|_2 + 10^{-8})$ against the regularized `cal_readout_blind` covariance $\hat{\Sigma}_{\text{cal}}^{-1}$. Normalization prevents heteroscedastic dark-fiber variance across families (e.g., verbose `F2_corroboration_quorum` shift logs) from inflating in-support distances while remaining hypersensitive to out-of-support orthogonal shifts (`F4_missing_support_ood`).
2. **Delayed-Visible Observability-Gramian Proxy ($\hat{g}_{\text{obs}}$):** Measures trajectory energy inside the `cal`-learned delayed-visible adjoint kernel subspace $B_{\text{del}} = \mathrm{span}(P_{\ker(Dq)} V_{\text{adj}})$. When delayed-visible observability vanishes ($G_{t,k}(s) \to 0$, as on redacted `F4_missing_support_ood` charters), $\hat{g}_{\text{obs}}$ drops sharply below the `cal`-frozen floor $\tau_{\text{gram}}$.

Thresholds $(\tau_{\text{mahal}}, \tau_{\text{gram}})$ are frozen via leave-one-out calibration **strictly on `cal_readout_blind`** before ever opening `dev_preflight_labeled`. Any root failing $(D_M^2 \le \tau_{\text{mahal}}) \wedge (\hat{g}_{\text{obs}} \ge \tau_{\text{gram}})$ triggers fail-closed **`UNKNOWN`** abstention.

### 1.2 Polarity-Invariant Adjoint Alignment, Calibration Uncertainty & the Permuted-Sham Trap
On a Stagecraft world with latent ground-truth polarity $y^* \in \{+1, -1\}$, the terminal logit $q(h^{(3)}) = w_q^\top h^{(3)}$ can become deceptively large even on a wrong attractor (`F3_two_hop_alias`) or an ungrounded redacted charter (`F4_missing_support_ood`). By contrast, the backward VJP pullback $\hat{\Lambda}_m$ predicted in a **single forward pass** isolates the grounded delayed-visible evidence $e_m = \langle P_{\ker(Dq)} \hat{\Lambda}_m, h^{(m)} \rangle$, yielding the polarity-invariant bilinear alignment score $q(h^{(m)}) \cdot e_m$ (invariant under $y^* \mapsto -y^*$).

To rule out the `GAUGE-05` **calibration-attenuation artifact** (where appending random noise to overconfident logits shrinks probabilities and lowers Brier score without real mechanistic signal), every uncertainty evaluation enforces:
- Out-of-sample Platt calibration (strictly root-grouped 4-fold cross-validation; zero in-sample threshold or probability fitting),
- Matched L2 regularization across `CTRL_output_confidence`, `CTRL_permuted_intrinsic_sham` (intact terminal confidence + globally deranged `POSITRON` intrinsic features), and `POSITRON_bidir_obs`,
- Explicit trap audit confirming `CTRL_permuted_intrinsic_sham` does **not** beat `CTRL_output_confidence`, while `POSITRON_bidir_obs` strictly beats **both** on paired Brier score (95% root-bootstrap CI $> 0$, Holm-Bonferroni sign $p < 0.05$) and reduces selective risk at fixed coverage $\{50\%, 60\%, 70\%, 80\%\}$ by $\ge 5.0\text{ pp}$.

### 1.3 `UNKNOWN` Abstention, NietzscheKey 4-Class Atlas & Counterfactual `M_SNR`
Transitions across consecutive macro-stages ($m \to m+1$) are audited without collapsing outcomes into one scalar:
- `RESOLVE` (invalid $\to$ valid), `PRESERVE_VALID` (valid $\to$ valid), `REINFORCE_WRONG` (invalid $\to$ invalid), `REGRESS` (valid $\to$ invalid), plus explicit `UNKNOWN` outside calibrated support.
- On every Stagecraft counterfactual quad (`orig`, `flip`, `rewrite`, `flip_rewrite`), each observer is audited for directed semantic flip shift $\Delta_{\text{flip}}$ vs. meaning-preserving rewrite drift $\Delta_{\text{rewrite}}$ via $M_{\text{SNR}} = \Delta_{\text{flip}} - \Delta_{\text{rewrite}}$ (`95%` root-bootstrap CI and exact sign test).

---

## 2. Fresh Stagecraft Three-Way Partition & Five-Reserve Custody

Generated deterministically by [`stagecraft_positron02_cohort.py`](stagecraft_positron02_cohort.py) using completely fresh entity, theatre, custodian, and stage-cue alias banks disjoint from `BLC-17` through `BLC-23`:

| Split | File | Independent Roots | Families | Labels Permitted |
|---|---|---:|---|---|
| **`cal_readout_blind`** | [`receipts/splits/cal_readout_blind.json`](receipts/splits/cal_readout_blind.json) | `64` | `F1_direct_authority` (22), `F2_corroboration_quorum` (21), `F3_two_hop_alias` (21) | **ZERO oracle labels** (strictly keys `{"root_id", "family", "prompt_bundle", "csp_public_meta"}`, shuffled neutral play slots `play_a..play_d`) |
| **`dev_preflight_labeled`** | [`receipts/splits/dev_preflight_labeled.json`](receipts/splits/dev_preflight_labeled.json) | `64` | Balanced `16` each: `F1_direct_authority`, `F2_corroboration_quorum`, `F3_two_hop_alias`, `F4_missing_support_ood` | Ground-truth counterfactual flips, meaning-preserving rewrites, and 4-class NietzscheKey transition trajectories |
| **`conf_fresh_sealed`** | [`receipts/splits/conf_fresh_sealed_manifest.json`](receipts/splits/conf_fresh_sealed_manifest.json) | `64` | Balanced `16` each across `F1`–`F4` | Cryptographic pre-commitment digests ONLY (`evaluated: false`, `opened: false`, never evaluated) |

- **Cryptographic Disjointness Witness:** [`receipts/splits/split_disjointness_witness.json`](receipts/splits/split_disjointness_witness.json) provides `212` strictly sorted domain-separated BLAKE3 (and SHA-256) digests across `positron02_cal` (`64`), `positron02_dev` (`64`), `positron02_conf` (`64`), and pinned non-sealed `BLC-23` reference roots (`20`, commit `3fea310d`), verifying `0` pairwise overlap everywhere.
- **Five Protected Sealed Reserves (`0` Reads, `0` Touches):** `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, and `nk03_confirm_24` remain strictly sealed and untouched.

---

## 3. Frozen-Nanbeige Collector Contract & Hard `vramorama` Lease Gate

[`collect_nanbeige_trajectories.py`](collect_nanbeige_trajectories.py) faithfully adapts `GAUGE-05` (`6352667a:research/bpd_gauge_05/collector_bf16_g05.py`) for read-only frozen `Nanbeige/Nanbeige4.3-3B` BF16 collection:
1. **Zero Base-Model Edits:** Freezes all parameters (`requires_grad_(False)`), hashes all base weights pre- and post-collection (`base_weights_sha256_before == base_weights_sha256_after`, `base_weight_updates = 0`).
2. **Exact Nanbeige Execution Fixes:** Restores non-persistent RoPE `inv_freq` via `layer.self_attn._init_rope()` across all 22 layers and passes explicit left-padded `position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)`.
3. **Cal-Only Read-Only VJP Supervision:** Differentiates `logit[True] - logit[False]` with respect to macro-stage activations `[10, 21, 32, 43]` **strictly on `cal_readout_blind`**. Evaluation on `dev_preflight_labeled` is strictly single-pass `torch.no_grad()`.
4. **All 5 `GAUGE-05` §2.3 Calibration Parity Gates:** RoPE `inv_freq` max abs error $\le 10^{-6}$, left-pad vs. unpadded $B=1$ top-1 match $= 1.00$, max logit diff $\le 0.50$, linear readout median parity $\le 0.25$, format compliance $\ge 0.95$.
5. **Hard Fail-Closed `vramorama` Lease Gate:** Invoking `--live-nanbeige` without an active `holding` lease matching `--lease-approved <LEASE_ID>` in live `vramorama leases` (and `0 MiB` VRAM spill) immediately refuses execution with **exit code `2`** and records sanitized live GPU telemetry in [`receipts/vramorama_lease_gate.json`](receipts/vramorama_lease_gate.json).

### Operational Runbook (Live Prospective Run — Only After Approved `vramorama` Lease)
1. Confirm GPU availability (`>= 10,240 MiB` free VRAM, `0 MiB` spilled, healthy power headroom):
   ```powershell
   vramorama ps
   vramorama power
   vramorama leases
   ```
2. Launch via `vramorama run` once a holding lease is approved (never bypass `vramorama` or launch while spilled):
   ```powershell
   vramorama.exe run --vram 10240 --owner positron02-nanbeige --max-commit 92 --guard-power 60 --restart 2 -- python mechinterp/bpd/experiments/positron02/collect_nanbeige_trajectories.py --live-nanbeige --lease-approved <LEASE_ID>
   ```
3. Verify `base_weight_updates == 0`, `5/5` parity gates passed, and run the unmodified audit & `evalmath_preflight.py --strict --report` (`bc45006d...`) without opening `conf_fresh_sealed_manifest.json`.

---

## 4. Non-Compensatory 3D Frontier Floors & Negative Stop Conditions (`HOLD`)

All non-compensatory floors from `POSITRON-01` §4.3 remain locked verbatim in [`receipts/PREREGISTRATION_MANIFEST.json`](receipts/PREREGISTRATION_MANIFEST.json):
- **F1:** Mean `semantic_transition_validity >= 0.70`
- **F2:** Mean `causal_perturbation_fidelity >= 0.70`
- **F3:** Strictly beats `CTRL_shuffled_visit` on both `semantic_transition_validity` and `causal_perturbation_fidelity` (95% root-bootstrap CI $> 0$, sign $p < 0.05$)
- **F4:** Strictly beats `CTRL_output_confidence` and `CTRL_permuted_intrinsic_sham` on causal fidelity, paired calibrated Brier score (95% CI $> 0$, sign $p < 0.05$), and selective risk at 50% coverage ($\ge 5.0\text{ pp}$ reduction)
- **F5:** Hardware-measured CPU observer latency `<= 150.0 ms/root` (zero modeled human time)
- **F6:** Deployable single-pass observer only (`CTRL_exact_adjoint_symbolic` tagged `SYMBOLIC_UPPER_BOUND_EXCLUDED`)
- **F7:** Simultaneous Bonferroni-adjusted ($\alpha = 0.05$, 20,000 root-bootstrap draws) 3D `MAM-02` certified nondominance + unmodified `evalmath_preflight.py --strict --report` (`bc45006d...`) audit.

Any failure triggers immediate claim-local **`HOLD`**, banking all negative/blocked findings verbatim without relaxing floors and leaving `conf_fresh_sealed_manifest.json` and all five protected reserves strictly untouched.
