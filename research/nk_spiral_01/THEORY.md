# NK-SPIRAL-01 — Piecewise Rotation–Contraction Recurrent-Reasoning Dynamics

**Study ID:** `NK-SPIRAL-01-FINITE-DIMENSIONAL-RECURRENT-REASONING-DYNAMICS`
**Strand:** finite-dimensional recurrent-reasoning dynamics (piecewise rotation–contraction separated by changes of chart).
**Branch:** `research/nk-spiral-01` · **Folder:** `research/nk_spiral_01/`

**Lineage pins (factual, immutable commits):**
- NietzscheKey recurrence–commutation criterion and Layer 2/3 transition algebra: [`NK-GDL-01` THEORY](https://github.com/MoralityLabAI/BPD/blob/f39f184cbb54cb77f74df74ab194dffe2a032f67/research/nk-gdl-01/THEORY.md) (`f39f184c`), [`NK-GDL-02` THEORY](https://github.com/MoralityLabAI/BPD/blob/0dc455be74a8a232a8225463a12544913caee9eb/research/nk-gdl-02/THEORY.md) (`0dc455be`).
- GLN-inspired visit transport / p-curvature: [`research/nk-pcurvature-gln-01/REPORT.md`](https://github.com/MoralityLabAI/BPD/blob/f47dcfd65d44b65cbfb54b0e0cf2dc20b9e5563b/research/nk-pcurvature-gln-01/REPORT.md) (`f47dcfd6`, vertex-wise gauge $\Phi'_i = G_{i+1}\Phi_i G_i^{-1}$, cycle holonomy $H' = G_0 H G_0^{-1}$, theorems `T1`–`T18`).
- GLN slopes / bottleneck degree law: [`research/bpd-hn-slopes-gln-01/REPORT.md`](https://github.com/MoralityLabAI/BPD/blob/7e65bf2d3a771804560a94a1dbaf87d2aaa08db6/research/bpd-hn-slopes-gln-01/REPORT.md) (`7e65bf2d`, `projection_degree_loss_bound`, `deg X ≤ deg(X ∩ ker f) + deg(f(X))`).
- Finite stopped Ω–ζ priors (weighting inspiration only): `TGR-OMEGA-13` THEORY §1 normalization and aliases (finite prefix-free support, $\omega_p = 2^{-|p|}$, $z_p = 1/(2^{|p|} + \operatorname{value}(p))$, denominator binary integer $1p$ per Calude–Stay §2, arXiv cs/0606033), local clone `TranscendgramReals` branch `codex/dg-omega-13` commit `ef62882bc4e02f4e8a62c66378e744f2083ef0c2`. **See §6: the weighting hypothesis here is NEW and is explicitly NOT derived from uncomputable Ω or arithmetic shtuka theory.**

**Scope discipline.** Every theorem is conditional on explicitly stated algebraic, support, and observability hypotheses. Synthetic finite-dimensional results do not transfer wholesale to nonlinear neural checkpoints. No production-safety, behavioral-error-predictor, or sealed-cohort claim is made or implied (`production_safety_claim = false`, `confirmation_authorized = false`). Zero cryptanalytic content.

---

## 1. Finite-dimensional model: charts, visits, transport

Let the **visit clock** be $v \in \{0,1,\dots,V\}$, $V \in \mathbb{N}$. A looped reasoning pass produces one latent state per visit.

**Definition 1 (chart).** A *chart* at visit $v$ is a triple $(X_v, M_v, \mathcal{G}_v)$ where $X_v = \mathbb{R}^{d_v}$ is the latent state space, $M_v \succ 0$ a calibrated metric (fitted on a disjoint calibration split, e.g. regularized Mahalanobis $M_v = (\Sigma_v + \lambda_v I)^{-1}$ after `NK-GDL-01` §2.1), and $\mathcal{G}_v \le \mathrm{GL}(d_v)$ the admissible visit-wise gauge group. A **change of chart** between visits $v$ and $v+1$ is a gauge $g_v \in \mathcal{G}_v$ (with linear part $A_v \in \mathrm{GL}(d_v)$); coordinates transform covariantly, $h' = g_v(h)$, and the metric transforms $M'_v = (A_v^{-1})^\top M_v A_v^{-1}$.

**Definition 2 (recurrent transition and visit transport).** The frozen looped model defines recurrent transitions $F_v : X_v \to X_{v+1}$ for $v = 0,\dots,V-1$ and discrete **visit transport** operators $\Phi_v \in \mathrm{Mat}_{d_{v+1}\times d_v}(\mathbb{R})$ (after `NK-PCURVATURE-GLN-01`, visit transport $\Phi \in \mathrm{Mat}_n(R)$). A **vertex-wise gauge change** sends
$$\Phi'_v = g_{v+1}\,\Phi_v\, g_v^{-1},$$
the GLN-inspired transport conjugation (`NK-PCURVATURE-GLN-01` T1 vertex-wise gauge $\Phi'_i = G_{i+1}\Phi_i G_i^{-1}$).

**Definition 3 (compressed semantic space, observer, semantic transition).** For each visit $v$ let $Y_v = \mathbb{R}^{k_v}$ ($k_v \le d_v$) be the *compressed coordinate space*, $P_v : X_v \to Y_v$ the **compressed coordinate map** (the observer; linear or affine), $G_v : Y_v \to Y_{v+1}$ the **semantic transition** in compressed coordinates. When semantics is visit-independent we write $G_v = T$ for all $v$ (the externally verified semantic transition, after `NK-GDL-01` Layer 3 and `BLC-21`).

**Definition 4 (NietzscheKey recurrence–commutation criterion, RCC).** The *recurrence–commutation criterion* is the semiconjugacy
$$\pi_{r+1} \circ \Phi_r = T \circ \pi_r \qquad \text{(exact form)},$$
i.e. recurrence commutes with observation through the semantic transition (`NK-GDL-01` Layer 3 semantic commutation diagram; `NK-GDL-02` §2.2 partial commutation $\pi_1(\Phi_1(h)) = \mathrm{Option.map}\,T_o(\pi_1(h))$ on supported overlaps). In compressed coordinates the criterion reads
$$P_{v+1} \circ F_v = G_v \circ P_v \qquad (v = 0,\dots,V-1). \tag{RCC}$$
The **per-visit commutation defect** is
$$\delta_v = \sup_{x \in K_v} \big\| P_{v+1}(F_v(x)) - G_v(P_v(x)) \big\|_{Y_{v+1}},$$
with $K_v \subseteq X_v$ the supported region (calibrated support envelope, `NK-GDL-02` abstention outside).

**Definition 5 (piecewise rotation–contraction).** $F_v$ is *piecewise rotation–contraction in chart $v$* if, in the eigen-chart of its linear part $A_v = D F_v$, the visit map decomposes into blocks
$$\text{spiral blocks } r_j R(\theta_j),\ r_j \ge 0,\ \theta_j \in (0,\pi)\cup(\pi,2\pi) \text{ (complex pair } \lambda_j = r_j e^{\pm i\theta_j});\qquad \text{real blocks } \mu_i \in \mathbb{R}.$$
with $R(\theta)$ a rotation. Classify each block: **inward spiral** $r_j<1$; **neutral rotation** $r_j = 1$ (rational $\theta_j/2\pi \in \mathbb{Q}$: periodic; irrational: quasiperiodic dense); **outward spiral** $r_j>1$; real contraction $|\mu_i|<1$, neutral $\mu_i = \pm 1$, expansion $|\mu_i|>1$. Changes of chart separate the pieces: $F_v = \chi_{v+1} \circ S_v \circ \chi_v^{-1}$ with chart isomorphisms $\chi_v$ and block-diagonal $S_v$.

---

## 2. Exact semiconjugacy conditions $P_{v+1}\circ F_v = G_v\circ P_v$

Throughout §2 fix one visit $v$, write $P = P_v : X\to Y$ surjective linear (rank $k = \dim Y \le d$), $Q = P_{v+1}$, $F = F_v$ linear with matrix $A$, $G = G_v$ linear. $X = \ker P \oplus X_1$ with $X_1 = (\ker P)^\perp$ w.r.t. the chart metric $M_v$; $P|_{X_1} : X_1 \to Y$ is a linear isomorphism; let $s = (P|_{X_1})^{-1}$ be its inverse (a section, $P s = \mathrm{id}_Y$).

**Theorem 1 (exact single-visit semiconjugacy).** With $P$ surjective, TFAE:
1. $Q F = G P$ (exact semiconjugacy, RCC);
2. $F(\ker P) \subseteq \ker Q$ **and** $G(y) = Q F s(y)$ for all $y \in Y$ (induced semantic transition on $\mathrm{im}\,P$; off $\mathrm{im}\,P$ arbitrary).
Moreover if $P$ is not surjective, $\exists G: QF = GP$ **iff** $\ker P \subseteq \ker(QF)$; then $G$ is unique on $\mathrm{im}\,P$.

*Proof.* (1)⇒(2): $x\in\ker P \Rightarrow QFx = GPx = G0 = 0$. For $y \in Y$, $y = P s(y)$, so $Gy = GPs(y) = QFs(y)$. (2)⇒(1): given $x\in X$, write $x = s(Px) + u$, $u \in \ker P$. Then $QFx = QFs(Px) + QFu = G(Px) + 0 = GPx$ using $F(\ker P)\subseteq\ker Q$. Non-surjective case: $QF = GP$ forces $\ker P \subseteq \ker(QF)$; conversely with $\ker P\subseteq\ker(QF)$, $G$ is well defined by $G(Px) := QFx$ on $\mathrm{im}P$ (independent of representative since two representatives differ in $\ker P$) and extends linearly off $\mathrm{im}P$. ∎

**Corollary 1 (kernel-chain criterion, exact).** A family $\{P_v\}$ admits exact semiconjugacy with induced $\{G_v\}$ **iff** the dark-fiber chain is forward invariant under transport,
$$F_v(\ker P_v) \subseteq \ker P_{v+1} \qquad (v=0,\dots,V-1), \tag{DF}$$
with $G_v(y) := P_{v+1}F_v s_v(y)$ on $\mathrm{im}\,P_v$. Condition (DF) says the compression loses no semantic information across visits: dark fiber at $v$ stays dark fiber at $v+1$ (GLN bottleneck law `deg X ≤ deg(X∩ker f) + deg(f(X))` with zero leakage term; `projection_degree_loss_bound` with `dark_fiber_bound = deg_ker`).

**Theorem 2 (prescribed, visit-independent semantics).** Let the observer be visit-independent $P_v = P$ (same compressed space $Y$, surjective) and the semantic transition visit-independent $G_v = T$. Then exact RCC $PF_v = TP$ for all $v$ holds **iff**:
1. (dark-fiber invariance) $F_v(\ker P) \subseteq \ker P$ for every $v$ — the compression's dark fiber is forward invariant under every visit map; and
2. (induced-map agreement) the induced quotient maps agree: $P F_v s = T P s$ pointwise on $X$, where $s$ is any section of $P$; equivalently $P A_v P^{+} = T$ for the linear parts with $P^+$ any right inverse of $P$ on $\mathrm{im}$.
Necessity of 1: $x \in \ker P \Rightarrow TPx = 0 = PF_vx$. Necessity of 2: on $\mathrm{im}P$ the semiconjugacy fixes $G=T$ uniquely. (Rank form: $\mathrm{rank}(P_{v+1}F_v - TP_v)\le d_v - k_v$ is necessary; equality-with-kernel-chain gives sufficiency — PROOFS.md P2.)

**Theorem 3 (multi-visit telescope / semigroup homomorphism).** Exact semiconjugacy at every visit implies, for all $0\le v < w \le V$,
$$P_w \circ F_{w-1}\circ\cdots\circ F_v \;=\; G_{w-1}\circ\cdots\circ G_v \circ P_v .$$
In particular $P_V F^{V:0} = G^{V:0} P_0$ with $F^{V:0} = F_{V-1}\circ\cdots\circ F_0$, $G^{V:0} = G_{V-1}\circ\cdots\circ G_0$. (Companion of `NK-GDL-01` `gauge_conjugation_iterates`; proof by induction on $w-v$, PROOFS.md T3.)

**Theorem 4 (gauge covariance of the semiconjugacy).** Let charts change by vertex-wise gauges $g_v : X'_v \to X_v$ (linear parts invertible), transports $F'_v := g_{v+1}\circ F_v\circ g_v^{-1}$ (old chart to new chart, $g_v:X_v\to X'_v$), observers re-expressed gauge-covariantly $P'_v := P_v\circ g_v^{-1}$, semantic transitions unchanged $G'_v := G_v$ (the semantic compressed space is gauge-free). Then
$$P'_{v+1}\circ F'_v = G_v\circ P'_v \iff P_{v+1}\circ F_v = G_v\circ P_v .$$
*Proof.* $P'_{v+1}F'_v = P_{v+1}g_{v+1}^{-1}g_{v+1}F_vg_v^{-1} = P_{v+1}F_vg_v^{-1} = G_vP_vg_v^{-1} = G_vP'_v$ using exact RCC in the source chart; converse by the inverse gauges. The commutation defect is gauge-covariant: $\delta'_v = \delta_v$ exactly (no condition-number factor) because the observer re-expression absorbs the gauge. ∎

---

## 3. Approximate transport: explicit error bounds across multiple visits

Let exact RCC fail by defects $\delta_v$ on supported regions $K_v$. Define the semantic trajectory $y_v := G^{v:0}P_0(x_0)$ and the latent trajectory $x_{v+1} = F_v(x_v)$.

**Theorem 5 (cumulative multi-visit bound).** Let $L_j := \mathrm{Lip}(G_j)$ on the relevant region (for linear $G_j$, $\sigma_{\max}(G_j)$ in the compressed metric), $\delta_v$ the per-visit defect, $e_0 := \|P_0x_0 - y_0\| = 0$. Then
$$e_{v+1} := \|P_{v+1}x_{v+1} - y_{v+1}\| \le \delta_v + L_v\, e_v,$$
hence
$$e_V \;\le\; \sum_{v=0}^{V-1} \delta_v \prod_{j=v+1}^{V-1} L_j .$$
Under piecewise rotation–contraction with block contraction radii $r_j \le \rho < 1$ and neutral rotations isometric in the chart metric $M$ ($L_j \le \rho_j$), the weights decay geometrically:
$$e_V \le \sum_{v=0}^{V-1} \delta_v\, \rho^{\,V-1-v} \le \frac{\delta_{\max}}{1-\rho}\quad\text{(uniform bound)}.$$
With expansion blocks $|\mu|>1$ the weights amplify: $\prod_{j>v} L_j \le \kappa^{V-1-v}$ with $\kappa = \max_j L_j$, giving $e_V \le \delta_{\max}\frac{\kappa^{V}-1}{\kappa-1}$ (divergence unless defects vanish).

**Theorem 6 (chart-change gauge factors).** If charts change by gauges with condition numbers $\kappa_g := \sup_v \|g_v\|\,\|g_v^{-1}\|$ (in chart metrics), the defect in transported coordinates satisfies $\delta'_v \le \kappa_g \delta_v$ and the cumulative bound carries the factor $\kappa_g^{\,V}$; closed-loop gauges ($g_V = g_0$ around a cycle) remove the factor (similarity, §5).

**Theorem 7 (multiple visits, stopped horizon).** For a finite stopped horizon $V < \infty$ the bound is finite and explicit; define the **transport certificate** $\mathrm{TC}(V) := \sum_{v=0}^{V-1}\delta_v\prod_{j=v+1}^{V-1}L_j$ and the verdict **APPROXIMATE_SEMANTICS** iff $\mathrm{TC}(V) \le \tau_{\mathrm{sem}}$ (threshold from calibration), else **ABSTAIN_UNKNOWN** (`NK-GDL-02` abstention discipline). Under neutral irrational rotation ($L_j = 1$, nonconvergent) the certificate grows linearly in $V$ unless $\delta_v = 0$: stopped-horizon observation cannot certify infinite-horizon semantics — formal stop condition.

---

## 4. Attractor classification: inward spirals, nonconvergent, wrong-answer attractors

Let $x^*_v$ be a fixed point chain ($F_v(x^*_v) = x^*_{v+1}$) with semantic $s^*_v = P_v(x^*_v)$; let $s^{\mathrm{target}}$ be the externally verified target semantic state. Linearize $A_v = DF_v(x^*_v)$.

**Theorem 8 (local eigenmode classification).** With eigenmode $\lambda = r e^{i\theta}$ (complex pair) or $\mu$ (real):
- $r<1$: **inward spiral** (θ∉{0,π}) — convergence $x_v \to x^*$ spiraling; visit count to $\varepsilon$-ball $\ge \lceil \log(\varepsilon/\|x_0-x^*\|)/\log r\rceil$ (explicit slow-spiral bound, SYNTH regime R2 with $r = 99/100$);
- $r=1$, $\theta/2\pi\in\mathbb{Q}$: **periodic orbit**, nonconvergent (no fixed answer);
- $r=1$, $\theta/2\pi\notin\mathbb{Q}$: **quasiperiodic dense** on invariant circle, nonconvergent, visit-average drifts (observer abstains; SYNTH regime R3);
- $r>1$: **outward spiral** / escape or re-entry through chart change;
- real $|\mu|<1$ contraction monotone; $\mu=1$ neutral shear/translation nonconvergent; $|\mu|>1$ unstable.
- **wrong-answer attractor:** stable fixed point $x_w$ (all $r<1$) with $s_w = P(x_w) \ne s^{\mathrm{target}}$, basin $B$ nonempty. Exact RCC + contraction transfers attractors bijectively under chart conjugation (`NK-GDL-01` Thm 1(2) orbit/fixed-point bijection), so a wrong attractor is **preserved** across chart changes iff the gauge closes around the loop (§5); RCC alone cannot detect wrongness (counterexample CE-W, PROOFS.md): exact semiconjugacy holds, contraction holds, answer wrong.

**Theorem 9 (semantic verdict labels).** Visit trajectory labels against canonical constraint states (`NK-GDL-02` Stage A labels): **RESOLVE** ($s_V = s^{\mathrm{target}}$ exact within $\tau$), **PRESERVE_VALID** ($s_V$ valid ≠ target), **REINFORCE_WRONG** (converges to $s_w \ne s^{\mathrm{target}}$, stable), **REGRESS** ($\|s_V - s_{V'}\|$ worsens vs earlier visit), **ABSTAIN_UNKNOWN** (outside support or nonconvergent within horizon). Inward spiral with wrong attractor ⇒ REINFORCE_WRONG despite zero commutation defect.

---

## 5. Change of chart: when invariants survive

**Definition 6 (cycle holonomy).** Around a closed $k$-cycle of visits with transports $\Phi_0,\dots,\Phi_{k-1}$: $H = \Phi_{k-1}\cdots\Phi_0$; under vertex-wise gauges $H' = g_k H g_0^{-1}$; closed ($g_k = g_0$) gives similarity $H' = g_0 H g_0^{-1}$ (`NK-PCURVATURE-GLN-01` T1).

**Theorem 10 (closed chart change preserves conjugation invariants exactly).** If $g_k = g_0$, then for every $m\ge1$, $\mathrm{tr}(H'^m) = \mathrm{tr}(H^m)$; all conjugation-invariant functionals (eigenvalue multiset, characteristic polynomial coefficients as symmetric functions of trace powers, unital p-curvature $\Psi_p^{(1)}(H') = g_0\Psi_p^{(1)}(H)g_0^{-1}$ vanishing set by `T3`) are preserved exactly. Chart change preserves the invariant **iff** the invariant is conjugation-invariant and the gauge closes (or $g_k g_0^{-1}$ lies in the centralizer of $H$ up to similarity: $g_kHg_0^{-1} = hHh^{-1}$ for some $h$).

**Theorem 11 (open-chain defect and its exact criterion).** Visit-varying gauges with $g_k \ne g_0$: invariants preserved iff $\mathrm{tr}\big((g_kHg_0^{-1})^m\big) = \mathrm{tr}(H^m)$ for all $m \le d$ (Newton's identities); a single violating power certifies non-preservation. **Counterexample CE-O** (PROOFS.md, Lean-witnessed): $H = \mathrm{diag}(2,3)$, $g_0 = \begin{pmatrix}1&1\\0&1\end{pmatrix}$, $g_1=\begin{pmatrix}1&0\\1&1\end{pmatrix}$ integer, $H' = g_1Hg_0^{-1} = \begin{pmatrix}2&-2\\2&1\end{pmatrix}$ has $\mathrm{tr}H' = 3 \ne 5 = \mathrm{tr}H$ and complex eigenvalues $1.5\pm1.9365i$ vs $\{2,3\}$: open chart change destroys the eigenvalue invariant although every step is an invertible gauge.

**Theorem 12 (semantic commutation transfer under chart change).** (`NK-GDL-01` Thm 1(iv) conditional transfer, restated in compressed coordinates.) Suppose (a) $P'_{v+1}\circ F'_v = G_v\circ P'_v$ gauge-covariant decoding $P_v = P'_v\circ g_v$, $P_{v+1} = P'_{v+1}\circ g_{v+1}$; then source exact RCC transfers to target exactly. Chart changes that violate gauge-covariant decoding break semantic commutation even when dynamics conjugate exactly (mirage separation `M4`).

---

## 6. Stopped-horizon spectral weighting of trajectory events (NEW hypothesis)

Trajectory events are visits $v$ with finite prefix-free codes $p_v \in \{0,1\}^{\le L}$ (stopped at horizon $L$), value $\mathrm{value}(p_v)$ the binary integer $1p_v$. Weights (normalized over the finite support, `TGR-OMEGA-13` §1):
$$\omega_v = \frac{2^{-|p_v|}}{\sum_u 2^{-|p_u|}} \quad\text{(finite stopped Ω)},\qquad
\zeta_v = \frac{(2^{|p_v|}+\mathrm{value}(p_v))^{-1}}{\sum_u (2^{|p_u|}+\mathrm{value}(p_u))^{-1}} \quad\text{(ζ-tempered)},$$
vs **uniform** $u_v = 1/V$ and **ordinary PCA** (variance top-$k$, no event weights). Weighted covariance selects compressed coordinates: $C_w = \sum_v w_v (x_v-\mu_w)(x_v-\mu_w)^\top$, $P_v$ = top-$k$ eigenvectors. **Hypothesis H-NEW**: Ω/ζ-weighted event selection preserves semantic dynamics (lower multi-visit $\mathrm{TC}(V)$, correct attractor capture) in rotation-dominated regimes where ordinary PCA variance is dominated by rotational orbit spread.

> **Explicit flag (required by task):** H-NEW is a **new mathematical hypothesis** about finite stopped-Ω/ζ-inspired spectral weighting of trajectory events. It is **explicitly NOT a consequence of** Chaitin's uncomputable halting probability Ω (no universal machine, no halting-probability estimate, no infinite prefix enumeration: the support is finite and stopped at horizon $L$), **NOT** derived from arithmetic shtuka theory (no Drinfeld shtukas, no function-field arithmetic), and carries **zero cryptanalytic content**. The weighting is finite combinatorial algebra (prefix-free codes, Kraft sum ≤ 1, finite normalization) inspired by the pinned `TGR-OMEGA-13` finite Ω–ζ priors; bibliographic references are factual only.

---

## 7. Observer contract summary (see OBSERVER.md for implementation)

Inputs: frozen looped model visits $\{x_v\}$, calibration split, semantic oracle $T$, target $s^{\mathrm{target}}$, thresholds. Outputs: charts $(X_v,M_v)$, observers $P_v$ (weighted selection), defects $\delta_v$, certificate $\mathrm{TC}(V)$, eigenmode classification, verdict label. CPU-only baseline; GPU only where a blocked measurement changes (per parent note: local RTX 5080 16GB permitted; not needed for this strand's synthetic regimes).
