# `NB-EBR-GLN-TRANSIENT-01` Verdict

**Verdict:** **`OUTER_GATED_HYPOTHESIS_REFUTED / INNER_SPHERE_CONFIRMED / SIGNED_PER_CHANNEL_GATE_SMOKING_GUN`**
(`device = cpu`, `gpu_vram_mib = 0.0`, `torch_cuda_initialized = false`, `paid_compute_usd = 0.0`, `protected_sealed_reserves_reads = 0`, `pytest = 10/10 PASS`)

---

## 1. Direct Answers to the Four Scientific Questions

1. **Does trained Riemannian EBR suppress local Jacobian non-normality & transient overshoot vs. Ordinary Inter-Pass MLP (TGR #10)?**
   - **NO on the deployed outer gated map $F_{\text{arm}}(h)$:** Across all `400` real `nb43` `dev` plays (`100` roots, `2,000` paired root bootstraps, `pH = 0.0050`), trained Riemannian EBR (`arm2_interpass_ebr`, `arm2b_ebr_lm_only`) has **`2.11×–2.68×` HIGHER Henrici non-normality** (`0.0124 / 0.0146` vs `0.0059` in `all_riem`; `0.0098 / 0.0113` vs `0.0042` in `ood_riem`), **higher finite-horizon Kreiss overshoot** (`1.023–1.025` vs `1.010` in `all_riem`; `1.016–1.020` vs `1.007` in `ood_riem`), and **`2.40×–2.93×` higher dark-fiber `W32` Henrici shear** (`max ||J^t||_2` up to `1.645` vs `1.122`). Scale-starved Euclidean EBR (`all_euclid`, `grad_scale = 1.0`) looks normal (`Henrici = 0.00002–0.00010`) solely because it collapsed to near-identity (`72.4%` frozen baseline).
   - **YES on the ungated inner spherical EBR core — and we caught the exact architectural culprit:** EBR's ungated 3-step spherical flow is strictly contractive on **`92.0%–100.0%`** of plays ($\rho = 0.926–0.967 < 1$) with `10×–16×` lower asymmetry (`asymD = 0.043–0.057`) than ungated MLP (`0.702–0.705`). However, `InterPassEBRModule`'s unconstrained per-channel gate `tanh(gamma_gate)` learned **`48.4%–51.6%` negative channels (`mean ≈ 0.000`)**, which destroys symmetry (`rShD: 0.08–0.11 → 0.72–0.74`), destroys contractivity (`93%–100% → 0%`), and inflates Henrici non-normality `2.6×–3.0×`.

2. **Do trained EBR maps achieve true fixed-point convergence or apparent convergence under multi-step unrolling (BPD #459)?**
   - **Apparent convergence + 100% outer energy rebound on the deployed gated map; true monotone convergence on the inner sphere and under a positive isotropic scalar gate:** All four trained Riemannian EBR outer maps exhibit **`3.04×–4.80×` higher 8-step discrete $p$-curvature $\Psi_8$** than MLP (`0.110–0.320` vs `0.036–0.071`, `pH = 0.0050`), accelerating outward drift (`step_contraction_8 = 1.032–1.038`), and **100.0% (`400/400`) outer energy rebound and climb** ($E_\phi(h_8) > E_\phi(h_0)$). Replacing `tanh(gamma_gate)` with a strictly positive scalar gate (`Stage 3`) restores **100.0% (`400/400`) monotone outer Lyapunov descent (`0%` rebound)**.

3. **Where does graft energy go in Harder–Narasimhan & dark-fiber geometry (BPD #460)?**
   - **`97.5%–98.0%`** of every graft's displacement energy lands in the **3,008-dim orthogonal dark-fiber complement $U_{64}^\perp$** (`< 0.05%` on the frozen `True - False` readout fiber; direct Pass-1 logit shift `≤ 0.015`). EBR cuts **oblique Pythagorean interference by `1.5×–3.2×`** vs. MLP while bending the 4-variant Stagecraft world subspace `distAt(X_quad, F(X_quad))` **`2.16×–3.67×` harder**.

4. **How do graft dynamics relate to recorded BF16 outcomes and `nb43` `dev` failure modes?**
   - Across arms, `distAt(v2, F(v2))` strongly tracks task accuracy (`ρ = +0.919` / `+0.812`) and Canary-40 KL drift (`ρ = +0.916` / `+0.829`), whereas absolute Henrici shear & $\Psi_8$ do not monotonically predict accuracy within the active 6 checkpoints (`|ρ| ≤ 0.26`). `arm2b`'s `~30%` lower Canary-40 KL drift stems from smaller gate RMS (`0.0549 / 0.0470` vs MLP `0.0703 / 0.0621`), lower `rShD`, and lower oblique interference — *despite* higher outer Henrici shear from the signed gate.
   - On `nb43` `dev` (`100` roots), individual per-play dynamical features reach `AUC = 0.71–0.75` (`pH ≤ 0.006`), standalone dynamics reach `AUC = 0.809–0.818` (`LOSS` vs `BASE_PCA_V2` `0.906`), and `BASE_PCA_V2 + DYN` gives NULL AUROC deltas (`+0.002` to `+0.010`; `ood_riem/arm2` `-0.015` LOSS on `premature_convergence`) paired with Holm-significant **`1 - Brier` calibration gains on `5/6` active checkpoints (`+0.0043` to `+0.0077`, `pH ≤ 0.037`)**.

---

## 2. Concrete Next-Step Architectural Recommendation (`NB-EBR-GRAFT-02`)

- **DO** replace the signed per-channel vector `tanh(self.gamma_gate)` in `InterPassEBRModule` with a **strictly non-negative scalar (or positive-definite low-rank) gate** initialized at `0.0` (preserving exact `0.0` step-0 logit parity while banning channel sign-flips!). Our Stage-3 counterfactual on all four trained Riemannian BF16 checkpoints proves this single change simultaneously restores **`93%–100%` contractivity**, cuts relative Schur shear **`7×–9×`**, lowers Henrici non-normality **below `OrdinaryInterPassMLP`**, and eliminates **100% of outer energy rebound**.
- **DO NOT** claim current signed-gate `NB-EBR-GRAFT-01` EBR checkpoints are more normal or more fixed-point-contractive than `OrdinaryInterPassMLP`, and **DO NOT** unseal `nb_ebr_pt_01_sealed_confirm_64` or any of the 13 protected reserves.
