# BAE-01 Locked Preregistration (Pre-Unseal)

**Lock Timestamp (UTC):** `2026-12-25T00:11:00+00:00`  
**Sealed Cohort Status at Lock:** `sealed_confirm` (`144` items / `120` independent roots, SHA-256 `e7ce39e202f415bb...`) is **strictly untouched**.  
**Machine-Readable Lock:** [`REGISTRATION.json`](REGISTRATION.json)  
**Theoretical Anchor:** [`THEORY.md`](THEORY.md) & [`CAUSAL_QUOTIENT_ARG03.md`](../../papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md) (`6d3ca23a817095f38789751004594777f54cf7d8`)

---

## 1. Stage-1 Finding Already Established on `dev` (Prior to Sealed Confirmation)

From [`results/stage1_core_vs_prelude_coda.json`](results/stage1_core_vs_prelude_coda.json) (`SHA-256: be2bbd8e3458...`), frozen BF16 `Rhine-AI/basil-1b` ($P_2 R_5^4 C_7$) exhibits strongly distinct representational geometry across its three architectural stages:

| Stage | RMS Mean | Excess Kurtosis | Hoyer Sparsity | Effective Rank | Cross-Stage Transfer NMSE to `core_v3` (RMS-matched) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Prelude ($P_2$, $L_1$)** | `0.310` | `1.68` | `0.226` | `91.86` | `1.055` (`256B`) / `1.031` (`512B`) |
| **Core ($R_5^4$, $v_0 \to v_3$)** | `1.090 → 1.279` (`1.18×`) | `740.9 → 782.1` | `0.550 → 0.554` | `31.04 → 32.52` | `0.025` / `0.021` (in-stage) |
| **Coda ($C_7$, $L_{13}$)** | `6.322` (`20.4×` Prelude) | `499.8` | `0.434` | `55.23` | `0.931` (`256B`) / `0.845` (`512B`) |

Key Stage-1 structural facts established on `dev`:
1. **Core requires a different representation from Prelude and Coda:** Cross-stage linear CKA is `0.56–0.68` (vs `0.905–0.983` within Core visits), and cross-stage SAE transfer fails completely (`NMSE = 0.85–1.09` even after RMS-norm matching).
2. **Strong 4-visit coupling inside Core:** Sum of 4 single-visit effective ranks = `128.52` vs stacked 4-visit trajectory effective rank = `36.09` (**`3.56×` trajectory redundancy**); consecutive visits converge monotonically (`cos: 0.955 → 0.980 → 0.988`, relative increment `0.309 → 0.185 → 0.130`).
3. **Diffusion-step ($d$) vs Recurrent-visit ($r$) axes are empirically distinct (`8.9×` variance ratio):** Within-token dynamical variance decomposes into **`82.73%`** diffusion-step main effect, **`9.31%`** recurrent-visit main effect, and **`7.97%`** $d \times r$ interaction.
4. **Anchored contraction ($L_F < 1$) and Coda dark-fiber anisotropy:** Independent Huginn `s0` noise draws contract across visits (`rel_l2: 0.0293 → 0.0203`, `TV = 0.00107`); `5%` perturbations at `core_v0` are attenuated by subsequent `DiagonalWrite` anchoring (`TV = 0.00080`) vs `core_v3` (`TV = 0.00208`); Coda shows **`6.02×`** top-PC vs radial LayerNorm dark-fiber anisotropy (`TV = 0.00307` vs `0.00051`).

---

## 2. Transparent Pilot Dev Baseline (Zero Post-Hoc Refitting)

To enforce strict non-circularity and prevent dev-set overfitting, **we lock the exact fitted checkpoints and split-conformal envelopes produced by the BF16 pilot (`pilot_dev_receipt.json`, `SHA-256: 0eb4075bc826...`) without modifying hyperparameters or refitting on `dev`:**

- On `dev` (`72` items / `60` roots, clean oracle accuracy `63.9%`: arith `91.7%`, logic `62.5%`, storyworld `37.5%`):
  - **Every learned arm vastly outperformed equal-capacity random controls** (`TV 0.061–0.159` vs `0.664–0.716`, `OracAcc = 0.000`).
  - **Sparsity vs Bounded-Distortion Trajectory was a genuine empirical trade-off, not a foregone conclusion:** On Basil-1B's high-kurtosis (`741–782`), anchored-contracting (`1.18×` norm span) Core, `core_sae_per_visit` achieved lower continuous `TV_mean` at `tight_256B` (`0.0689` vs `core_pca_traj 0.0867`, `core_bae_nogramian 0.0889`, `core_bae 0.1124`), while at `med_512B` trajectory-coupled dense models (`core_pca_traj 0.0624`, `core_bae_nogramian 0.0637`, `core_bae 0.0684`) converged closely toward `core_sae_per_visit` (`0.0612`) at **`3.5×–8.0×` fewer parameters and `14×–16×` fewer encode FLOPs**, and `core_bae` preserved exact net `dev` oracle accuracy (`0.6389`, `0.000` drop).
  - **Low reconstruction error alone proved insufficient:** At `tight_256B`, `prelude_sae` had `3.3×` higher NMSE (`0.1967`) than `coda_sae` (`0.0601`) yet *lower* behavioral distortion (`TV 0.0707` vs `0.0965`) and `3×` lower oracle verdict flip rate (`12.5%` vs `37.5%`).

We lock these exact checkpoints verbatim to test on `sealed_confirm` (`144` fresh items / `120` independent roots).

---

## 3. Locked Confirmatory Protocol & Decision Rules

- **Cohort:** `sealed_confirm` (`48` fresh Arithmetic + `48` fresh Logic + `48` fresh Storyworld [`24` paired roots] = `144` items, **`120` independent roots**; zero content/root overlap with `qual`/`train`/`cal`/`dev`).
- **Locked Checkpoints & Envelopes:**
  - `suite_tight_256B.pt` (`SHA-256: dbe876e3a733ef3b...`) + `conformal_tight_256B.pt` (`SHA-256: f2fe17949d3418a4...`)
  - `suite_med_512B.pt` (`SHA-256: 64a868bc3cbaf552...`) + `conformal_med_512B.pt` (`SHA-256: 088e38d4ab255d17...`)
- **Matched Budgets (Programmatically Asserted):**
  - `tight_256B`: `64 B/token` (Prelude/Coda) and `256 B/4-visit trajectory` (Core, `64×` compression).
  - `med_512B`: `128 B/token` (Prelude/Coda) and `512 B/4-visit trajectory` (Core, `32×` compression).
- **Primary Confirmatory Endpoint:** Paired independent-root downstream behavioral Total Variation distortion (`root_tv_mean` across active answer tokens on diffusion steps `d ∈ {0, 10, 21, 31}`), with two-sided Wilcoxon signed-rank tests + 2,000-resample paired bootstrap 95% CIs + **Holm–Bonferroni** FWER control ($\alpha_{\text{FWER}} = 0.05$) across the 5 Core baselines (`core_sae_per_visit`, `core_pca_per_visit`, `core_pca_traj`, `core_rnd_haar`, `core_rnd_sparse`), plus symmetric reporting for `core_bae_nogramian`, `core_sae_per_visit vs core_pca_traj`, and Prelude/Coda arms.
- **Secondary Confirmatory Endpoints:**
  1. Logit $\ell_\infty$ (`mean`, `p95`, `max`), KL, JSD, margin error, top-1 flip rate, separated by diffusion step `d`;
  2. Dark Fibers Prop. 3 recurrent-visit continuation TV (`from_v0..v2`) and one-step commutation defect (`v0→v1..v2→v3`);
  3. End-to-end 32-step independent-oracle accuracy preservation and verdict flip rate across all `144` sealed items;
  4. Tier-I deterministic inequality audit (exact `0.0` violations required) and Tier-II split-conformal coverage & Clopper–Pearson 95% UCBs at $\varepsilon_{\text{TV}} \in \{0.05, 0.10, 0.15, 0.25\}$ (primary cap $\varepsilon_{\text{TV}} = 0.15$, target $\alpha = 0.10$);
  5. Read-only stored-representation linear probes (oracle correctness AUROC/Brier, margin $R^2$/MAE, entropy $R^2$/MAE vs raw BF16 ceiling);
  6. Exact storage and measurement resource costs (code bytes, param count/bytes, encode/decode FLOPs, ms/unit latency, peak VRAM/RAM).
- **Symmetric Non-Circular Verdict Rule:** Locked verbatim in [`REGISTRATION.json`](REGISTRATION.json) (`CORE_BAE_CONFIRMED_OVER_SAE_PCA_AND_RANDOM`, `TRAJECTORY_COMPACT_CONFIRMED_OVER_SAE_PCA_COMPETITIVE_WITH_BAE`, `SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE`, `CORE_BAE_LOWER_DISTORTION_BUT_CONFORMAL_CALIBRATION_FAILED`, or `MIXED_OR_INCONCLUSIVE_UNDER_PREREGISTERED_GATE`).
