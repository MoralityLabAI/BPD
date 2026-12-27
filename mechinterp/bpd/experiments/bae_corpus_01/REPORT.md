# BAE-CORPUS-01 Report: Overnight Recurrent Interpretability Data Refinery

**Branch:** `research/bae-corpus-01` (base `a43a67314de04ad2c67d409cde6724f998d4907e`)  
**Completion:** `2026-12-28T04:30+08:00` (`3.5 h` ahead of the `08:00+08:00` stop deadline; GPU left idle at `0 MiB / 81°C`)  
**Corpus Scale:** **`896` hash-verified files (`2.1700 GiB`)** staged on `E:/bae_corpus_01_staging/` · **`34` frozen observer checkpoints** · **`512` active independent roots (`1,952` plays) + `256` unopened digest-only sealed roots** · **`0` paid API/GPU fallback**  
**Overall EvalMath Gate Status:** **`BLOCKED` (`16/16` unmodified `evalmath_preflight.py` `bc45006d...` checks, exit `2`)** — exploratory development & reusable scientific data asset; `confirmation_authorized = false`.

See also: [DATASET_CARD.md](DATASET_CARD.md) · [ASTRA_MANIFEST.json](ASTRA_MANIFEST.json) · [shard_manifest.json](shard_manifest.json) · [frozen_observers_manifest.json](frozen_observers_manifest.json)

---

## 1. Qualified Facts (Measured & Hash-Verified)

### 1.1 Extraction Integrity & RTX 3050 Resource Envelope (`4/4` Arms `weights_unchanged = true`)

All GPU phases executed sequentially in isolated OS processes under operator-authorized lease `BAE-CORPUS-01-3050-OVERNIGHT-20261227` (`vramorama` not installed; checked via `nvidia-smi`). Zero OOMs, zero quantization fallbacks, zero base-weight updates (`pre == post` SHA-256).

| Arm | `train / cal / dev` Shards | Plays Extracted | Peak VRAM (Alloc / Res MiB) | Max Temp / Cooldowns | Wall Time (s) | Finite / Train VJP / Cal+Dev VJP |
| :--- | :--- | ---: | ---: | :---: | ---: | :--- |
| **`30m_q1_ord`** | `64 / 24 / 34` | `1,952` | `1,552.15 / 1,594.0` | `86.0°C / 0` | `4,761.17`* | `100%` / `100%` / `0%` |
| **`30m_q2_ord`** | `64 / 24 / 34` | `1,952` | `1,554.25 / 1,596.0` | `86.0°C / 0` | `5,175.74`* | `100%` / `100%` / `0%` |
| **`stock_qwen08b`** | `64 / 24 / 34` | `1,952` | `1,548.84 / 1,590.0` | `86.0°C / 0` | `2,587.69` | `100%` / `100%` / `0%` |
| **`basil_1b`** (`d×r`) | `16 / 16 / 16` | `384` (`×3` `t`) | `1,978.36 / 2,022.0` | `89.0°C / 145` | `2,191.10` | `100%` / *(no bwd)* / *(no bwd)* |

*\*First launch stopped gracefully at `12` (`Q1`) and `4` (`Q2`) shards when `resume_temp_c = 78°C` proved below the laptop's `79–81°C` idle floor; recalibrating to `pause=86.5°C / resume=81.5°C / hard=91°C` resumed seamlessly with zero lost shards.*

### 1.2 Mathematical Corpus Geometry (`math_corpus/geometry_and_spectra.json`)

| Arm | `N_roots` | Stacked `eRank` | Redundancy Ratio | Mean-Var Frac | `VJP vs pert cos` (Visit, `rem`) | Curv Rel Err | Terminal `η²` (`Meaning / Rewrite / Family / Subtask`) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `stock_qwen08b` | `224` | `17.98` | `5.24×` | `0.9435` | `0.9003` (`v12, rem=11`) | `0.4354` | `0.0015 / 0.0307 / 0.2264 / 0.6387` |
| `30m_q1_ord` | `224` | `16.01` | `7.21×` | `0.9322` | `0.6340` (`v19, rem=24`) | `0.7741` | `0.0264 / 0.0458 / 0.1636 / 0.5931` |
| `30m_q2_ord` | `224` | `16.80` | `7.42×` | `0.9132` | **`0.6492`** (`v19, rem=24`) | **`0.7614`** | `0.0413 / 0.0388 / 0.1262 / 0.5502` |

- **Equal-horizon `Q1` vs `Q2` check (`rem = [24, 16, 12, 8]`, `N=224` fresh roots):** `Q2` matches or slightly exceeds `Q1` on first-order tangent alignment (`0.6492` vs `0.6340`), curvature error (`0.7614` vs `0.7741`), and observer causal fidelity (`bae_bidir F_Δ = 0.387±0.009` vs `0.373±0.003`). Cross-arm CKA at `rem = [24, 16, 12, 8]`: **`[0.6393, 0.8123, 0.7896, 0.8027]`**.
- **Basil-1B dual-clock variance decomposition (`t ∈ {0.20, 0.50, 0.80}` × `core_v0..v3`, `N=32` roots):**
  - **`diffusion_step_d_frac = 0.6542`**, **`recurrent_visit_r_frac = 0.2072`**, **`interaction_dr_frac = 0.1386`**.
  - Reproduces BAE-01's heavy-tail jump cleanly at `t = 0.50`: `prelude_exit` (`RMS=0.193, kurt_raw=1.49, kurt_ctr=1.71, eRank=9.41`) → `core_v0..v3` (`RMS=0.972..1.216, kurt_raw=599.7..660.2, kurt_ctr=35.1..130.6, eRank=8.50→7.02`) → `coda_exit` (`RMS=5.266, kurt_raw=55.3, kurt_ctr=32.5, eRank=11.70`) — a **`27.2×` RMS span**.

### 1.3 Frozen Model Behavioral Baseline (`scores/subtask_accuracy.json`, `dev`)

| Subtask (`n_plays`) | `stock_qwen08b` (`3c / A-V / unk`) | `30m_q1_ord` (`3c / A-V / unk`) | `30m_q2_ord` (`3c / A-V / unk`) |
| :--- | :--- | :--- | :--- |
| `stagecraft/C1_direct_clearance` (`64`) | `0.500 / 0.500 / 0.000` | `0.766 / 0.766 / 0.000` | `0.547 /` **`0.984`** `/ 0.453` |
| `stagecraft/C2_dual_corroboration` (`64`) | `0.500 / 0.500 / 0.000` | `0.594 / 0.594 / 0.000` | `0.500 / 0.500 / 0.031` |
| `stagecraft/C3_two_hop_alias` (`64`) | `0.500 / 0.500 / 0.000` | `0.500 / 0.500 / 0.000` | `0.500 / 0.500 / 0.031` |
| `stagecraft/C4_redacted_unobservable` (`64`) | `0.391 / — / 0.391` | **`1.000`** `/ — / 1.000` | **`1.000`** `/ — / 1.000` |
| `off_target_decoy/unrelated_memo` (`32`) | `0.000 / — / 0.000` | **`1.000`** `/ — / 1.000` | **`1.000`** `/ — / 1.000` |
| `prime_env/*` (4 subtasks, `64` each) | `0.344–0.500 / 0.407–0.500` | `0.469–0.500 / 0.463–0.531` | `0.422–0.500 / 0.407–0.500` |

### 1.4 Qwen Matched-Budget Observer Tournament (`3` seeds `1101/2202/3303`, `N_dev_obs_roots = 112`)

| Slice / Method (`params`) | `R²` | `inc_NMSE` | `F_Δ` | `cos` / `c_ctr` | `sign` | `ver_acc` | `Brier` | `ECE` | `AUC` | `conf90` | `rwGap` |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Q1` `bae_bidir`** (`371K`) | `0.9601` | `0.0524` | **`0.373±.003`** | **`0.611 / 0.611`** | `0.689` | `0.868` | **`0.0760`** | `0.053` | **`0.964`** | `0.884` | `-0.392` |
| `Q1` `centipede_coda_ctx` (`353K`) | `0.9580` | `0.0555` | `0.359±.001` | `0.601 / 0.600` | **`0.699`** | `0.866` | `0.0792` | **`0.046`** | `0.960` | `0.885` | `-0.282` |
| `Q1` `centipede_coda_last` (`352K`) | `0.9567` | `0.0575` | `0.347±.005` | `0.591 / 0.590` | `0.696` | `0.858` | `0.0821` | `0.066` | `0.960` | `0.875` | `-0.290` |
| `Q1` `bae_forward` (`379K`) | `0.9675` | `0.0441` | `0.000` | `0.000 / 0.000` | `0.000` | `0.862` | `0.0796` | `0.055` | `0.962` | `0.877` | `-0.541` |
| `Q1` `sae_per_visit` (`398K`) | `0.9636` | `0.0544` | `0.000` | `0.000 / 0.000` | `0.000` | `0.860` | `0.0815` | `0.047` | `0.958` | `0.874` | `-0.468` |
| `Q1` `ctrl_shuffled_visit` (`379K`) | `0.9622` | `0.0586` | `0.000` | `0.000 / 0.000` | `0.000` | `0.865` | `0.0765` | `0.055` | `0.964` | `0.884` | `-0.481` |
| `Q1` `ctrl_permuted_label` (`371K`) | `0.9376` | `0.0763` | `0.118±.010` | `0.360 / 0.358` | `0.620` | `0.527` | `0.2464` | `0.032` | `0.535` | `0.909` | `-0.482` |
| `Q1` `linear_ridge` (`3.15M`) | `0.9959` | `0.0082` | `0.000` | `0.000 / -` | `0.000` | `0.858` | `0.0798` | `0.063` | `0.962` | `0.897` | — |
| `Q1` `pca_traj` (`524K, 256B`) | `0.9895` | `0.0156` | `0.000` | `0.000 / -` | `0.000` | `0.861` | `0.0832` | `0.061` | `0.958` | `0.879` | — |
| `Q1` `ctrl_output_conf` (`2`) | `0.0005` | `1.0000` | `0.000` | `0.000 / -` | `0.000` | `0.669` | `0.2165` | `0.111` | `0.711` | `0.906` | — |
| **`Q2-eq24`** `bae_bidir` (`371K`) | `0.9537` | `0.0491` | **`0.387±.009`** | **`0.622 / 0.623`** | `0.700` | `0.868` | `0.0779` | `0.052` | `0.961` | `0.877` | `-0.416` |
| `Q2-eq24` `centipede_coda_ctx` (`353K`) | `0.9525` | `0.0505` | `0.374±.007` | `0.612 / 0.612` | `0.713` | `0.868` | `0.0750` | `0.046` | `0.963` | `0.892` | `-0.310` |
| `Q2-eq24` `centipede_coda_last` (`352K`) | `0.9515` | `0.0516` | `0.367±.008` | `0.606 / 0.607` | **`0.718`** | `0.868` | **`0.0744`** | `0.054` | **`0.964`** | `0.874` | `-0.302` |
| `Q2-eq24` `ctrl_permuted_label` (`371K`) | `0.9211` | `0.0730` | `0.018±.038` | `0.324 / 0.327` | `0.608` | `0.520` | `0.2451` | `0.056` | `0.537` | `0.906` | `-0.489` |
| **`Q2-role`** `centipede_coda_ctx` (`353K`) | `0.9544` | `0.0612` | **`0.389±.003`** | **`0.624 / 0.625`** | **`0.721`** | `0.867` | `0.0756` | `0.054` | `0.963` | `0.885` | `-0.314` |
| **`Stock`** `bae_bidir` (`371K`) | `0.9602` | `0.0552` | **`0.845±.001`** | **`0.920 / 0.922`** | **`0.856`** | `0.871` | **`0.0831`** | `0.047` | **`0.957`** | `0.893` | `-0.542` |
| `Stock` `centipede_coda_ctx` (`353K`) | `0.9605` | `0.0511` | **`0.845±.001`** | `0.919 / 0.921` | `0.855` | `0.853` | `0.0838` | `0.055` | `0.955` | `0.900` | `-0.429` |
| `Stock` `ctrl_permuted_label` (`371K`) | `0.9430` | `0.0702` | **`0.725±.017`** | **`0.853 / 0.854`** | `0.816` | `0.506` | `0.2493` | `0.011` | `0.517` | `0.940` | `-0.586` |

- **OOD / Off-Target Specificity (`H3_unit_perp_r16`):** `ood_auroc_unobs = 1.000` and `ood_auroc_decoy = 1.000` across **all 3 Qwen arms** and all methods.
- **Cross-Task Linear Transfer (asymmetric!):** `PrimeEnv → Stagecraft` achieves `AUROC = 0.811` (`Q1`), **`0.879–0.897`** (`Q2`), `0.687` (`Stock`), whereas `Stagecraft → PrimeEnv` stays near chance (`0.528–0.547`).

### 1.5 Contextual Centipede Coda Shines on Dual-Clock Basil-1B (`3` seeds, `N_train = 32, N_dev = 32` roots)

| Method (`params`) | `t = 0.50` (in-step `R² / inc_NMSE`) | `t = 0.20` (cross-step `R² / inc_NMSE`) | `t = 0.80` (cross-step `R² / inc_NMSE`) |
| :--- | :--- | :--- | :--- |
| **`centipede_coda_ctx` (`W=16`, `600K`)** | **`0.8382±.0014 / 0.3364±.0024`** | **`0.7077±.0032 / 0.3016±.0028`** | **`0.5261±.0052 / 0.4361±.0024`** |
| `centipede_coda_last` (`W=1`, `598K`) | `0.8068±.0008 / 0.4178±.0036` | `0.6353±.0033 / 0.3751±.0038` | `0.4358±.0052 / 0.5301±.0058` |
| `sae_per_visit` (`795K`) | `0.7990±.0020 / 0.5309±.0087` | `0.6895±.0034 / 0.4123±.0059` | `0.4221±.0010 / 0.6485±.0031` |
| `bae_forward` (`675K`) | `0.7389±.0035 / 0.5158±.0079` | `0.5694±.0123 / 0.4386±.0136` | `0.2822±.0161 / 0.6365±.0128` |
| `ctrl_shuffled_visit` (`675K`) | `0.6842±.0074 / 0.8244±.0174` | `0.5129±.0054 / 0.6612±.0080` | `0.1746±.0275 / 0.9700±.0132` |
| `ctrl_permuted_label` (`675K`) | `0.7390±.0028 / 0.5144±.0077` | `0.5646±.0129 / 0.4359±.0143` | `0.2596±.0157 / 0.6279±.0046` |
| `pca_traj` (`1.05M, 256B` ref) | `0.8765 / 0.2968` | `0.8270 / 0.2266` | `0.5948 / 0.4425` |

On heavy-tailed dual-clock Basil-1B, **preserving the `W=16` contextual window improves every metric by `+0.031..+0.090 R²` and `-0.074..-0.094 inc_NMSE`** over its identical-architecture last-token ablation (`centipede_coda_last`) — and even beats `2×`-larger `pca_traj` on `t=0.80` increment fidelity (`0.4361` vs `0.4425`).

### 1.6 Live Downstream Full-Vocab Replay (`32` independent dev roots/slice, `fp16` parity `0.0`, `weights_unchanged = true`)

| Slice (`splice_visit`) | `sae_per_visit` (`TV / KL / |Δm|`) | `bae_forward` | `bae_bidir` | `centipede_coda_ctx` | `centipede_coda_last` | `ctrl_shuffled_visit` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `stock` (`v14`) | `0.0163 / 0.0011 / 0.078` | `0.0154 / 0.0010 / 0.062` | `0.0143 / 0.0010 / 0.083` | `0.0121 / 0.0008 / 0.055` | **`0.0116 / 0.0007 / 0.054`** | `0.0162 / 0.0011 / 0.071` |
| `Q1` (`v31`) | `0.0099 / 0.0009 / 0.188` | `0.0109 / 0.0008 /` **`0.114`** | `0.0100 / 0.0007 / 0.184` | `0.0093 / 0.0007 / 0.191` | `0.0094 / 0.0007 / 0.183` | **`0.0084 / 0.0006`** `/ 0.198` |
| `Q2-role` (`v19`) | `0.0028 / 0.0002 / 0.047` | `0.0022 / 0.0001 / 0.051` | `0.0033 / 0.0002 / 0.048` | `0.0023 / 0.0001 / 0.049` | `0.0031 / 0.0002 / 0.045` | **`0.0019 / 0.0001 / 0.044`** |
| `Q2-eq24` (`v31`) | `0.0046 / 0.0004 / 0.095` | **`0.0036 / 0.0002`** `/ 0.104` | `0.0051 / 0.0004 / 0.141` | `0.0038 / 0.0002 /` **`0.094`** | `0.0050 / 0.0003 / 0.108` | `0.0041 / 0.0003 / 0.104` |

All methods on all slices achieved **`top1_flip = 0.0000`** (`0/32` roots flipped) at `3%–6%` relative L2 reconstruction error.

---

## 2. Negative Findings & Banked Failures

1. **`16/16` unmodified `evalmath_preflight.py` (`bc45006d...`) checks returned `BLOCKED` (exit `2`):** `bidir_vs_sae_r2` showed `NO_POSITIVE_PILOT_SIGNAL` (`-0.0015..-0.0077`); `coda_ctx_vs_last_brier_acc` was `PILOT_EFFECT_BELOW_FLOOR` (`-0.0007..+0.0024` vs `0.256–0.308` sham floor); and `bidir_vs_perm_causal_cos` (`+0.080..+0.187` root mean) stayed below the `1.0` worst-case per-root sham tolerance bound. No floor was relaxed.
2. **Surface paraphrase dominates raw latent cosine (`rwGap = -0.28` to `-0.69`):** On every Qwen arm and observer, meaning-preserving rewrites sit farther apart in latent space than 1-token counterfactual flips (`orig_sat ↔ orig_unsat`), replicating `SEM-INV-02` at larger scale.
3. **`stock_qwen08b` mean-VJP illusion:** `ctrl_permuted_label` hits **`F_Δ = 0.725±0.017, cos = 0.853`** on Stock because a shared constant gradient direction accounts for most raw perturbation variance; the true instance-specific increment above sham is `+0.120` `F_Δ` (`+0.067` cos), vs `+0.255` to `+0.369` `F_Δ` on looped `Q1`/`Q2`.
4. **On smooth Qwen residuals, `ctrl_shuffled_visit` matches `bae_forward` on live splice `TV` and `Brier`/`AUC`:** Real visit ordering only clearly separates on increment fidelity (`inc_NMSE`) in Qwen (`0.044 vs 0.059` Q1; `0.040 vs 0.053` Q2; `0.051 vs 0.069` Stock) and strongly in Basil-1B (`0.516 vs 0.824` at `t=0.50`, `0.637 vs 0.970` at `t=0.80`).
5. **Contextual `W=16` gain is architecture-dependent:** On Qwen, `centipede_coda_ctx` yields only tiny improvements over `centipede_coda_last` (`+0.001..+0.002 R²`, `-0.001..-0.002 inc_NMSE`), whereas on Basil-1B it yields massive **`+0.031..+0.090 R²` and `-0.074..-0.094 inc_NMSE`** gains — and `2×`-larger `pca_traj` still leads Basil `R²`.
6. **Bug caught & fixed transparently:** Initial `observer_tournament.py` divided `pert_vec` by activation `scale` before dotting with raw-unit `lam_hat`, inflating `causal_f_delta` to `-325..-4055`; initial `live_replay_3050.py` hit PyTorch 2.6 `weights_only=True` unpickling on numpy `mu`/`scale`. Both were fixed and fully re-run before final receipts.

---

## 3. Unresolved Hypotheses (for Astra & Follow-Up Confirmation)

- **H1 (Remaining-horizon law vs nested recurrence):** `Q2` matching/exceeding `Q1` at `rem = [24, 16, 12, 8]` strengthens the remaining-depth hypothesis; testing on the **unopened `256`-root `confirm_sealed`** cohort after a preregistered EvalMath pass is required before promoting this to a law.
- **H2 (Why contextual `W=16` explodes on Basil-1B but barely moves Qwen):** Basil-1B's bidirectional block-diffusion window couples neighboring active noisy tokens directly inside `C_5^4`, whereas Qwen's causal suffix concentrates late state into token `S-1`. Testing explicit noise-level sweeps and attention ablations inside `centipede_coda_ctx` can falsify this mechanism.
- **H3 (`PrimeEnv` probe accuracy vs frozen-model chance accuracy):** Observers trained on `train` verifier labels reach `86%–87%` on `dev`, even though the frozen 0.8B backbones themselves output near-chance `41%–53%` forced `A/V`. Cue-ablated / randomized-template controls are needed to distinguish genuine latent state tracking from shallow verifier-supervised feature decoding.
- **H4 (Cross-architecture expansion):** No local raw trace shards exist for `Inkling-2-Mini` NDIF (`BPD#450`) or `Nanbeige4.2/4.3` (`BPD#451`); Astra can pair `ASTRA_MANIFEST.json` with authorized remote receipts without assuming local tensor availability.
