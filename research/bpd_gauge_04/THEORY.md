# BPD-GAUGE-04: Mature Recurrent-Model Measurement Qualification — Theory & Multi-Step Enclosure Limits

**Program:** `BPD-GAUGE-04`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-gauge-04`
**Cross-Referenced Anchors (all preserved untouched):**
- **GAUGE-03:** `MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1` (`research/bpd_pknt_gauge_03`)
- **GAUGE-WHIR-02:** `MoralityLabAI/BPD@3be3bbc5ee1e906b72f0551e54d50981fc2249fb` (`research/gauge_whir_02`)
- **GAUGE-02:** `MoralityLabAI/BPD@0c948208545f6224abb8d35f57463b6675ba2a61` (`research/bpd_pknt_gauge_02`)
- **Frozen GAUGE-01 Foundation:** `MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a` & `patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296`

---

## 1. Scientific Hypothesis & Epistemic Separation

**Central Hypothesis:** *Independently calibrated intrinsic observables on frozen mature looped transformers (`Nanbeige`, $d = 3072$, $22 \text{ layers} \times 2 \text{ native loops} = 44 \text{ visits}$) can provide useful, coordinate-consistent estimates of reasoning reliability beyond conventional output confidence (`margin`, `p1`, `entropy`).*

**Hard Epistemic Separation (never conflated):**
1. **Proven Mathematical Invariance (Layer 1 — Exact Algebra & Lean 4):** Under any tied invertible coordinate change $h'^{(v)} = G h^{(v)}$ ($G \in \mathrm{GL}_{3072}$), $r' = r G^{-1}$, and readout-blind calibration transport $\hat{\Sigma}'_v = G \hat{\Sigma}_v G^\top$, our contravariant observables are **provably invariant** regardless of calibration sample size $N_{\text{cal}} \ll d$.
2. **Empirical Reasoning Reliability (Layer 3 — Sealed Roots):** Whether those coordinate-consistent observables *actually predict* exact symbolic correctness beyond conventional output confidence on fresh sealed roots is a **strictly empirical question** that cannot be deduced from invariance alone. Proving invariance does NOT prove reliability, and local stability does NOT imply semantic correctness.

---

## 2. Coordinate-Free Calibration Geometry When $N_{\text{cal}} \ll d = 3072$

On a frozen 3B looped transformer ($d = 3072$) calibrated strictly on $N_{\text{cal}}$ disjoint readout-blind roots ($N_{\text{cal}} = 96$ on `nanbeige-4.2-3b-npu`; $N_{\text{cal}} = 64$ on `nanbeige43-3b-bf16`), the empirical visit covariance $\hat{\Sigma}_v \in \mathbb{S}^{3072}_{+}$ satisfies $\mathrm{rank}(\hat{\Sigma}_v) \le N_{\text{cal}} - 1 \ll 3072$.

From GAUGE-03, three common shortcuts **violate the geometric contract** and are explicitly rejected:
- Full-space inversion $\hat{\Sigma}_v^{-1}$ is **undefined** (exact singularity);
- Ad hoc Euclidean ridge $\hat{\Sigma}_v + \epsilon I_d$ breaks $\mathrm{GL}_d$ covariance (**FC-1**);
- Moore–Penrose pseudoinverse $\hat{\Sigma}_v^+$ breaks $\mathrm{GL}_d$ covariance (**FC-5**);
- Euclidean eigenvalue truncation $\sigma_i / \sigma_1 > \tau$ breaks $\mathrm{GL}_d$ covariance (**FC-7**).

### 2.1 Four Exact $\mathrm{GL}_{3072}$-Invariant Mature-Model Observables (Zero $d \times d$ Inversion)
Let $r_{\text{ans}} := W_{\text{lm\_head}}[t_{\text{True}}] - W_{\text{lm\_head}}[t_{\text{False}}] \in \mathbb{R}^{3072}$ be the frozen model's exact linear decision contrast vector ($r'_{\text{ans}} = r_{\text{ans}} G^{-1}$). For any calibration hidden states $H_{\text{cal}}^{(v)} \in \mathbb{R}^{N_{\text{cal}} \times 3072}$ (collected **strictly readout-blind**, using zero ground-truth labels and zero evaluation prompts):

1. **Contravariant Calibrated Margin & Visit-wise Signal-to-Noise:**
   At each native visit $v \in \{0, \dots, 43\}$ and loop exit $L \in \{0, 1\}$,
   $$\sigma_{\text{intr}}(v) := \sqrt{r_{\text{ans}}^\top \hat{\Sigma}_v r_{\text{ans}}}, \qquad m_{\text{intr}}^{(v)}(x) := \frac{|r_{\text{ans}}^\top h^{(v)}(x)|}{\sigma_{\text{intr}}(v)}.$$
   Under ANY $G \in \mathrm{GL}_{3072}$, $r'^\top \hat{\Sigma}'_v r' = r^\top \hat{\Sigma}_v r$ and $r'^\top h'^{(v)} = r^\top h^{(v)}$ **entry-for-entry**!
2. **Exact Schur-Complement Cross-Loop Dark-Fiber Observability (Loop 0 $\to$ Loop 1):**
   Using the readout-blind joint calibration covariance $\hat{\Sigma}_{0,1}$ of $(h_{\text{exit},0}, h_{\text{exit},1})$, the conditional Loop-1 variance unexplained by the Loop-0 answer readout is
   $$S_{\text{dark}}^{\text{L0}\to\text{L1}} := r_{\text{ans}}^\top \hat{\Sigma}_{11} r_{\text{ans}} - \frac{(r_{\text{ans}}^\top \hat{\Sigma}_{10} r_{\text{ans}})^2}{r_{\text{ans}}^\top \hat{\Sigma}_{00} r_{\text{ans}}} \ge 0,$$
   with strictly $\mathrm{GL}_{3072}$-invariant **intrinsic dark-revision fraction** $f_{\text{dark}} := S_{\text{dark}}^{\text{L0}\to\text{L1}} / (r_{\text{ans}}^\top \hat{\Sigma}_{11} r_{\text{ans}}) \in [0, 1]$, measuring how much final answer-direction variance is genuinely synthesized during Loop 1!
3. **Intrinsic Cross-Loop Agreement & Standardized Revision Residual:**
   With readout-blind loop-update covariance $\hat{\Sigma}_{\Delta} := \mathrm{Cov}_{\text{cal}}(h_{\text{exit},1} - h_{\text{exit},0})$, define
   $$\delta_{\text{loop}}^{\text{intr}}(x) := \frac{|r_{\text{ans}}^\top (h_{\text{exit},1}(x) - h_{\text{exit},0}(x))|}{\sqrt{r_{\text{ans}}^\top \hat{\Sigma}_{\Delta} r_{\text{ans}}}}, \qquad s_{\text{agree}}(x) := \mathbf{1}\!\big[\mathrm{sign}(r_{\text{ans}}^\top h_{\text{exit},0}(x)) = \mathrm{sign}(r_{\text{ans}}^\top h_{\text{exit},1}(x))\big],$$
   plus the standardized **Schur-conditional Loop-1 innovation**
   $$z_{\text{innov}}(x) := \frac{\big|(r_{\text{ans}}^\top h_{\text{exit},1}(x) - \bar{y}_1) - \hat{\beta}_{1|0}(r_{\text{ans}}^\top h_{\text{exit},0}(x) - \bar{y}_0)\big|}{\sqrt{S_{\text{dark}}^{\text{L0}\to\text{L1}}}}.$$
   Every quantity is strictly $\mathrm{GL}_{3072}$-invariant and requires zero $3072 \times 3072$ inversion!
4. **Full 44-Visit Projected Trajectory Vector $Z(x) \in \mathbb{R}^{44}$ & Calibration Trajectory Support:**
   Projecting every native visit along the covariant readout gives $Z(x) = \big(r_{\text{ans}}^\top h^{(0)}(x), \dots, r_{\text{ans}}^\top h^{(43)}(x)\big) \in \mathbb{R}^{44}$, which is **bit-for-bit $\mathrm{GL}_{3072}$-invariant** (Lean: `projected_visit_trajectory_exact_invariant`).
   Because $44 < N_{\text{cal}}$ ($N_{\text{cal}} = 96$ on Cohort 1; $N_{\text{cal}} = 64$ on Cohort 2), the calibration trajectory covariance $\hat{\Sigma}_Z \in \mathbb{S}^{44}_{+}$ has a well-estimated low-dimensional structure (reported with exact effective rank, conditioning, and root-level bootstrap CI!) enabling a coordinate-free **intrinsic trajectory Mahalanobis distance** $d_M(Z(x); \hat{\Sigma}_{Z,\text{supp}})$ AND **late-visit sign stability** across Loop 1!

---

## 3. Mathematical Investigation of the Multi-Step Enclosure Limitation

GAUGE-03 observed that on genuinely trained 8-D RNNs and GRUs, 3-step worst-case Taylor enclosures exceeded linearized intrinsic gain by `267×–558×`, forcing `>99%` `UNKNOWN`. Here we prove the exact mathematical cause and sharp limits (all formalized in `formal/MatureEnclosureTheory.lean`):

### Theorem 1 (Exponential $L^{2k-1}$ Coupling of Scalar-Lipschitz Multi-Step Enclosures; Lean: `scalar_lipschitz_recurrence_closed_form`, `scalar_lipschitz_exponential_lower_bound`)
Under the scalar multi-visit recursion $s_0 = \rho$, $r_0 = 0$, $s_{j+1} = L s_j$, $r_{j+1} = L r_j + \frac{1}{2} H s_j^2$ (with $\varepsilon_{\text{quant}} = 0$):
$$s_j = L^j \rho, \qquad r_k \;=\; \frac{H \rho^2}{2} \sum_{j=0}^{k-1} L^{k-1+j}.$$
For any $L \ge 2$ and $k \ge 1$, the relative remainder $r_k / \rho$ satisfies $r_k / \rho \ge \frac{H \rho}{2} L^{2k-2}$. Over $k = 44$ native transformer visits, even a modest per-layer Lipschitz constant $L = 1.25$ yields $L^{2(44)-2} = 1.25^{86} > 2.1 \times 10^8$!

### Theorem 2 (Non-Normal Transient Amplification Pathology; Lean: `cx_nonnormal_transient_amplification_gap`)
Scalar step-by-step Lipschitz bounds fail **even when the true 2-step system is identically zero!** For a nilpotent non-normal Jacobian $J = \begin{pmatrix}0 & K \\ 0 & 0\end{pmatrix}$ ($K \gg 1$), $\|J\| = K$ while $J^2 = 0$: the true 2-step sensitivity is `0`, yet scalar step-by-step composition predicts $L^2 = K^2$!

### Theorem 3 (Composite-Sensitivity Tightening & Exact Certification Radius Ceiling $\rho^*$; Lean: `composite_term_tightens_scalar`, `enclosure_radius_ceiling_forces_unknown`)
Replacing step-by-step $L^{k-1-j}$ with the true composite transition norms $M_{j,k} = \|\Phi_{j+1, k-1-j}\|$ and directional curvature $H_{\text{eff}}$ gives $r_k^{\text{comp}} \le \frac{1}{2} H_{\text{eff}} \rho^2 \sum_{j=0}^{k-1} M_{j,k} M_{0,j}^2 \le r_k^{\text{scalar}}$. Yet **even with the tightest quadratic enclosure**, positive certification $g_{\text{lin}} - \frac{1}{2} H_{\text{eff}} \rho > \tau$ is mathematically impossible whenever
$$\rho \;\ge\; \rho^* \;:=\; \frac{2(\max(0, g_{\text{lin}} - \tau))}{H_{\text{eff}}}.$$
On a 44-visit quantized 3B transformer (where empirical perturbation probes at $\varepsilon_{\text{rel}} \in \{10^{-3}, 10^{-2}, 5\times 10^{-2}\}$ directly measure local linearity vs. saturation), whenever the empirical/certified enclosure ratio exceeds the observed margin, the observer **retains `UNKNOWN`**.

### Theorem 4 (Formal Non-Equivalence of Local Geometric Stability & Semantic Correctness; Lean: `local_stability_does_not_imply_semantic_correctness`)
For any certified local stability radius $\rho > 0$ and any positive margin clearance $\gamma_{\text{lo}}^{\text{intr}} > 0$, there exists a model whose prediction is strictly stable across the entire $M$-ellipsoid $\mathcal{E}_M(h_0, \rho)$ and 100% $\mathrm{GL}_d$-invariant, yet disagrees with the symbolic ground-truth label (`pred ≠ gold`). Therefore, **empirical selective-risk validation on sealed roots is irreplaceable** and can never be replaced by geometric certification alone.
