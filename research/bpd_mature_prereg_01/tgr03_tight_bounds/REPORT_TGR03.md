# BPD-TGR-03: Tight Certified Bounds for Recurrent Trajectories

- **Continuation from:** `BPD-TGR-02` @ `053e33850fabf8c778b2dc3d1237cd0139d0fc55` ([`REPORT_TGR02.md`](https://github.com/MoralityLabAI/BPD/blob/053e33850fabf8c778b2dc3d1237cd0139d0fc55/research/bpd_mature_prereg_01/tgr02_cert/REPORT_TGR02.md)), whose primary remaining limitation was `40/40 UNKNOWN` on `safe_loose_bound_abstain`.
- **Scope & constraints:** Pure local CPU execution, zero floating-point arithmetic in certification inequalities, zero training/steering/weight changes, zero paid compute, `0 MiB` GPU VRAM, incumbent `A0_ordinary_sft` and safety gates untouched, `heldout_projects [43001..43064]` and `confirm [44001..44128]` **100% SEALED**.
- **Strict generator/verifier separation:** Untrusted certificate production lives exclusively in [`bound_generators.py`](bound_generators.py); independent zero-trust verification lives in [`independent_checker_v3.py`](independent_checker_v3.py) (AST-verified pure Python stdlib only: `fractions`, `math`, `dataclasses`, `enum`, `time`; zero imports from generators, benchmarks, NumPy, or PyTorch).
- **Cross-reference:** [`TRANSCENDGRAM_MATRIX_CROSSWALK.md`](TRANSCENDGRAM_MATRIX_CROSSWALK.md) mapping certified matrix/interval machinery from `patrickdugan/TranscendgramReals` (`6cb1be8`, `5a0de9d`, `918b6a7`, `b3ca9a0`, `c363d2f`).

---

## 1. Conditional Propositions & Exact Soundness Conditions (`M0`–`M3`)

Consider an $L$-visit finite-precision recurrent circuit with exact rational reference step
$$x_{k+1} = F_k(x_k) := A_k x_k + b_k + V_k\,\phi_k(U_k x_k + c_k), \qquad k = 0,\dots,L-1,$$
where $A_k \in \mathbb{Q}^{d \times d}$, $b_k \in \mathbb{Q}^d$, $U_k \in \mathbb{Q}^{m_k \times d}$, $c_k \in \mathbb{Q}^{m_k}$, $V_k \in \mathbb{Q}^{d \times m_k}$, $\phi_k \in \{\text{none}, \text{clip}_1, \text{relu}\}$ acts coordinatewise (1-Lipschitz with Clarke subdifferential in $[0,1]$), readout $W \in \mathbb{Q}^{C \times d}$ with lowest-index tie-break, and **independently supplied oracle label** $y_{\text{gold}} \in \{0,\dots,C-1\}$.

Let $\tilde{x}_0, \dots, \tilde{x}_L \in \mathbb{R}^d$ be any implemented/quantized execution satisfying:
1. **Initial perturbation bound:** $\|\tilde{x}_0 - x_0\|_2 \le \varepsilon_0$ ($\varepsilon_0 \in \mathbb{Q}_{\ge 0}$).
2. **Certified step rounding on declared region $\Omega_k \subseteq \mathbb{R}^d$:** $\forall y \in \Omega_k$, $\|\tilde{F}_k(y) - F_k(y)\|_2 \le \eta_k$ ($\eta_k \in \mathbb{Q}_{\ge 0}$).
3. **Independent reference oracle (P3a — never weakened):** $y_{\text{ref}} := \arg\max_j (w_j^\top x_L) = y_{\text{gold}}$, computed by independently re-simulating $x_0,\dots,x_L$ from `circuit_spec`.
4. **Exact outward square-root ceiling (zero IEEE-754 floats):** For any $q \in \mathbb{Q}_{\ge 0}$ and fixed denominator $K = 10^9$ (`SQRT_SCALE_DEN`), `ceil_sqrt_frac(q, K)` uses integer `math.isqrt` to emit $u \in \mathbb{Q}_{\ge 0}$ satisfying $u^2 \ge q$ exactly (and returns the exact square root whenever $q$ is a perfect rational square).

Denote $\delta x_k := \tilde{x}_k - x_k$, $r_k := \tilde{F}_k(\tilde{x}_k) - F_k(\tilde{x}_k)$ ($\|r_k\|_2 \le \eta_k$ whenever $\tilde{x}_k \in \Omega_k$), and pairwise readout contrast $v_j := w_{y_{\text{gold}}} - w_j$ with reference margin $m_j := v_j^\top x_L$.

### Proposition 1 (`M0: scalar_gronwall` — TGR-02 Baseline with Zero-Trust Spectral Verification)
Suppose for each visit $k$, $L_k \in \mathbb{Q}_{\ge 0}$ is a machine-verified upper bound on the Lipschitz constant of $F_k$ on $\Omega_k$ (either $L_k \ge L_{\text{auto}}(A_k) + L_{\text{auto}}(V_k) L_{\text{auto}}(U_k)$ where $L_{\text{auto}}(M) := \min(\lceil\|M\|_F\rceil_K, \lceil\sqrt{\|M\|_1\|M\|_\infty}\rceil_K, \lceil\sqrt{\|M^\top M\|_\infty}\rceil_K)$, or for linear visits exact rational $\text{LDL}^\top$ certifies $L_k^2 I - A_k^\top A_k \succeq 0$). Define $E_0 = \varepsilon_0$ and $E_{k+1} = L_k E_k + \eta_k$. If
- **(Domain containment):** $B_2(x_k, E_k) \subseteq \Omega_k$ for every $k = 0,\dots,L-1$, and
- **(Strict margin preservation P3b):** $\forall j \neq y_{\text{gold}},\; m_j > 0 \land m_j^2 > \|v_j\|_2^2 E_L^2$,

then $\arg\max_j (w_j^\top \tilde{x}_L) = y_{\text{gold}}$ strictly.
- **Limitation:** Collapses every operator to a worst-case scalar $\|J_k\|_2$, so non-normal shears ($\|A_k\|_2 > 1$ despite $A_{k+1} A_k$ contracting), anisotropic nuisance subspaces, and global nonlinear gains explode exponentially as $\prod_k L_k$.

### Proposition 2 (`M1: interval_box` — Coordinatewise Box Propagation)
Let $h_0 := (\varepsilon_0,\dots,\varepsilon_0)^\top \in \mathbb{Q}_{\ge 0}^d$. At visit $k$, let global activation slopes be $[s_{\text{lo},r}, s_{\text{hi},r}] = [0,1]$, yielding midpoint $M_k = A_k + V_k\,\text{diag}(s_{\text{mid}})\,U_k$ and nonnegative radius $R_{k,ij} = \sum_r |V_{k,ir} U_{k,rj}| s_{\text{rad},r}$. Define
$$h_{k+1,i} := \sum_{j=0}^{d-1} \big(|M_{k,ij}| + R_{k,ij}\big)\, h_{k,j} + \eta_k.$$
If $x_k + [-h_k, h_k] \subseteq \Omega_k$ for all $k=0,\dots,L-1$, and $\forall j \neq y_{\text{gold}},\; m_j > \sum_i |v_{j,i}| h_{L,i}$, then $\arg\max_j (w_j^\top \tilde{x}_L) = y_{\text{gold}}$ strictly.
- **Proof sketch:** By the coordinatewise Mean Value Theorem on each piecewise-linear $\phi_{k,r}$, $F_k(\tilde{x}_k) - F_k(x_k) = (A_k + V_k\,\text{diag}(s)\,U_k)\delta x_k$ for some $s_r \in [0,1]$; every entry satisfies $|J_{k,ij}| \le |M_{k,ij}| + R_{k,ij}$, and $\|r_k\|_\infty \le \|r_k\|_2 \le \eta_k$. Induction preserves $|\delta x_{k,i}| \le h_{k,i}$.
- **Failure modes:** Separates axis-aligned nuisance coordinates cleanly (`S2`), **but** suffers severe **box wrapping** on rotations (e.g., $\frac{7}{8}\cdot\frac{1}{5}\begin{pmatrix}3&-4\\4&3\end{pmatrix}$ has spectral norm $0.875 < 1$ yet $|A|$ row sum $1.225 > 1$, causing exponential blowup on `S3`) and destroys alternating-sign cross-visit cancellations (`S1`) by taking $|M_k|$.

### Proposition 3 (`M2: compositional_directional` — Multi-Visit Compositional Pullback)
Decompose each visit step around midpoint Jacobian $M_k$ (from global $[0,1]$ slopes) as
$$\delta x_{k+1} = M_k \delta x_k + u_k, \qquad u_k := \underbrace{\Delta J_k \delta x_k}_{d_k} + r_k,$$
where $|\Delta J_{k,ij}| \le R_{k,ij}$. Define exact composed state-transition matrices $\Phi_{k,t} := M_{k-1}\cdots M_t$ ($\Phi_{k,k} = I_d$), per-visit residual $\ell_2$ upper bound $\beta_k := \lceil\|R_k h_k\|_2\rceil_K + \eta_k$ (tightened coordinatewise with $\sum_r |V_{k,ir}| s_{\text{rad},r} \text{rad}_r$), and directional coordinate box half-widths
$$h_{k,i} := \lceil\|(\Phi_{k,0})_{i,:}\|_2\rceil_K\,\varepsilon_0 + \sum_{t=0}^{k-1} \lceil\|(\Phi_{k,t+1})_{i,:}\|_2\rceil_K\,\beta_t.$$
By algebraic telescoping, $\delta x_L = \Phi_{L,0}\delta x_0 + \sum_{t=0}^{L-1} \Phi_{L,t+1} u_t$ with $\|u_t\|_2 \le \beta_t$. Pulling each readout contrast $v_j$ backward through $\Phi_{L,t}^\top$ yields the exact directional margin bound
$$\text{req}_j := \lceil\|\Phi_{L,0}^\top v_j\|_2\rceil_K\,\varepsilon_0 + \sum_{t=0}^{L-1} \lceil\|\Phi_{L,t+1}^\top v_j\|_2\rceil_K\,\beta_t.$$
If $x_k + [-h_k, h_k] \subseteq \Omega_k$ for all $k=0,\dots,L-1$ and $\forall j \neq y_{\text{gold}},\; m_j > \text{req}_j$, then $\arg\max_j (w_j^\top \tilde{x}_L) = y_{\text{gold}}$ strictly.
- **Why it beats `M0` and `M1`:** Exact composition $\Phi_{k,t} = M_{k-1}\cdots M_t$ preserves both cross-visit sign cancellations (`S1`: $B_1 B_0 = \frac{49}{64} I_2$) and orthogonal geometry without wrapping (`S3`), while backward pullback $\Phi_{L,t}^\top v_j$ projects out nuisance subspaces (`S2`).
- **Remaining limitation:** Global $[0,1]$ nonlinear slopes still inject large midpoint-radius residuals $\beta_k$ on every nonlinear visit (`S4`).

### Proposition 4 (`M3: local_jacobian_compositional` — Reachable-Set Local Slope Locking + Compositional Pullback)
Identical to Proposition 3, except at each nonlinear visit $k$ and hidden unit $r \in \{0,\dots,m_k-1\}$, the checker first bounds the pre-activation perturbation using the **minimum** of the box bound and the exact compositional directional pullback of $U_{k,r,:}$:
$$\text{rad}_{k,r} := \min\!\left(\sum_{j=0}^{d-1} |U_{k,rj}| h_{k,j},\;\; \lceil\|\Phi_{k,0}^\top U_{k,r,:}\|_2\rceil_K\,\varepsilon_0 + \sum_{t=0}^{k-1} \lceil\|\Phi_{k,t+1}^\top U_{k,r,:}\|_2\rceil_K\,\beta_t\right).$$
Because every point $y_\theta = x_k + \theta\,\delta x_k$ ($\theta \in [0,1]$) on the segment $[x_k, \tilde{x}_k]$ satisfies $|(U_{k,r,:}^\top y_\theta + c_{k,r}) - (U_{k,r,:}^\top x_k + c_{k,r})| \le \text{rad}_{k,r}$, the exact secant slope of $\phi_{k,r}$ lies strictly inside the local Clarke enclosure $[s_{\text{lo},r}, s_{\text{hi},r}] := \text{slope\_interval}(z_{k,r} - \text{rad}_{k,r},\; z_{k,r} + \text{rad}_{k,r};\, \phi_k)$.
- Whenever a unit stays strictly saturated (`clip_1`: $|z| \ge 1$; `relu`: $z \le 0$) or strictly linear (`clip_1`: $|z| \le 1$; `relu`: $z \ge 0$), $s_{\text{lo},r} = s_{\text{hi},r}$, driving its local radius $s_{\text{rad},r} = 0$ and recovering the exact local Jacobian (`S4`: $A_k$ or $A_k + V_k U_k$) with zero artificial nonlinear error!
- **Fundamental limitation (witnessed by `S5`):** Independent per-unit slope intervals treat each unit $r$ separately; if two units share correlated pre-activations straddling a kink (e.g., $+2\,\text{clip}_1(x_0) - 2\,\text{clip}_1(x_0) \equiv 0$ at $x_0 = 1$), `M3` cannot cancel their independent slope intervals and soundly returns `UNKNOWN`.

---

## 2. Experiment A — Direct Recovery of TGR-02's `40` Loose-Safe Circuits

Replayed verbatim on the exact `40` `safe_loose_bound_abstain` seeds from `BPD-TGR-02` (`seed=20261223`, $d=2, L=3, A_k = \frac{1}{2} I_2, \varepsilon_0 = \frac{1}{5}, \eta_k = \frac{1}{50}$; receipt [`tgr03_benchmark_receipt.json`](tgr03_benchmark_receipt.json)):

| Regime | `M0: scalar_gronwall` | `M1: interval_box` | `M2: compositional_directional` | `M3: local_jacobian_compositional` | Interpretation |
|---|---:|---:|---:|---:|---|
| **`A1`: TGR-02 loose $L_k=2$ + exact `circuit_spec`** | **`0/40`** (`40 UNK`) | **`40/40`** (`100%`) | **`40/40`** (`100%`) | **`40/40`** (`100%`) | Reproduces TGR-02 (`0/40`) and recovers all **`40/40`** safe circuits via operator bounds |
| **`A2`: Exact `circuit_spec` (auto-verified $\|A_k\|_2$)** | **`40/40`** (`100%`) | **`40/40`** (`100%`) | **`40/40`** (`100%`) | **`40/40`** (`100%`) | Zero-trust spectral norm audit tightens $L_k: 2 \to \frac{1}{2}$ cleanly |
| **`A3`: Black-box loose $L_k=2$ ONLY (no operators)** | **`0/40`** (`40 UNK`) | **`0/40`** (`40 UNK`) | **`0/40`** (`40 UNK`) | **`0/40`** (`40 UNK`) | **Soundness control:** zero hallucinated recovery without verified operators |

- Median proof-only payload size & independent verification time on `A1` (`d=2, L=3`): `M0 = 158 B / 0.39 ms`, `M1 = 147 B / 0.25 ms`, `M2 = 285 B / 0.67 ms`, `M3 = 392 B / 0.70 ms`.

---

## 3. Experiment B — Fresh 320-Circuit Multi-Width (`d ∈ {2,4,8,16}`) × Multi-Depth (`L ∈ {2,4,8,12}`) Suite

`10` fresh families (`5` safe = `160` circuits; `5` unsafe/adversarial = `160` circuits) × `4` widths × `4` depths × `2` seeds = **`320` circuits** (`1,280` independent verifications at equal exact precision `Fraction` / `SQRT_SCALE_DEN = 10^9`). Empirical adversarial probing across all `160` safe circuits confirmed **`0 / 3,840` flips**.

### 3.1 Overall Coverage, False Certification, Proof Size, Verification Time & Equal-Budget Trade-Off

| Method | Safe Certified (All `160`) | Safe Certified (Non-Straddle `128`) | **False Certs on `160` Unsafe (`FCR`)** | Unsafe `VIOL` / `UNK` | Median Proof Bytes (`p95`) | Median Verify ms (`p95`) | Max Rational Bits | Projected Safe Certs / `50 ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0: scalar_gronwall` (TGR-02) | `48/160` (`30.0%`) | `48/128` (`37.5%`) | **`0/160` (`0.0%`)** | `112` / `48` | `274 B` (`2,167 B`) | `4.31 ms` (`84.24 ms`) | `691` | `0.75` |
| `M1: interval_box` | `44/160` (`27.5%`) | `44/128` (`34.4%`) | **`0/160` (`0.0%`)** | `112` / `48` | `465 B` (`2,215 B`) | **`2.44 ms`** (`27.19 ms`) | `65` | **`1.46`** |
| `M2: compositional_directional` | `100/160` (`62.5%`) | `100/128` (`78.1%`) | **`0/160` (`0.0%`)** | `112` / `48` | `719 B` (`2,283 B`) | `9.85 ms` (`411.50 ms`) | `77` | `0.44` |
| **`M3: local_jacobian_compositional`** | **`128/160` (`80.0%`)** | **`128/128` (`100.0%`)** | **`0/160` (`0.0%`)** | `112` / `48` | `1,172 B` (`4,422 B`) | `10.06 ms` (`437.68 ms`) | `64` | `0.52` |

### 3.2 Per-Family Breakdown (`n = 32` Circuits per Family Across All `(d, L)`)

| Family | Ground Truth | `M0: scalar_gronwall` | `M1: interval_box` | `M2: compositional_dir` | `M3: local_jac_comp` | Key Diagnostic Mechanism |
|---|---|---:|---:|---:|---:|---|
| `S1_alternating_nonnormal_shear` | Safe | `0/32` | `0/32` | **`32/32`** | **`32/32`** | $B_1 B_0 = \frac{49}{64} I_2$ exact cross-visit cancellation; `M0` & `M1` blow up |
| `S2_anisotropic_nuisance` | Safe | `16/32` | **`32/32`** | **`32/32`** | **`32/32`** | Expanding orthogonal nuisance breaks `M0` at $L \ge 8$; `M1..M3` separate it |
| `S3_damped_rotation_wrapping` | Safe | **`32/32`** | `8/32` | **`32/32`** | **`32/32`** | **Negative for `M1`:** box wrapping (`1.225^L`) fails for $L \ge 4$ despite $\|B\|_2 = 7/8$ |
| `S4_nonlinear_local_lock` | Safe | `0/32` | `4/32` | `4/32` | **`32/32`** | Saturated `clip_1` (`[0,0]`) & active-cancel `relu` (`[1,1]`) unlocked only by `M3` |
| `S5_correlated_kink_straddle` | Safe | `0/32` | `0/32` | `0/32` | **`0/32` (`32 UNK`)** | **Honest negative frontier:** independent unitwise MVT misses $+2\text{clip}_1(x_0)-2\text{clip}_1(x_0) \equiv 0$ |
| `U1_stable_wrong_attractor` | Unsafe | `0/32` (`32 VIOL`) | `0/32` (`32 VIOL`) | `0/32` (`32 VIOL`) | `0/32` (`32 VIOL`) | Contractive, bounded, $\cos \to 1$, wrong label caught by P3a |
| `U2_depth_shift_collapse` | Unsafe | `0/32` (`32 VIOL`) | `0/32` (`32 VIOL`) | `0/32` (`32 VIOL`) | `0/32` (`32 VIOL`) | Contractive last-visit class flip caught by P3a |
| `U3_boundary_contact` | Unsafe | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | Exact zero-slack tie (`m == req`) rejected (`UNK`); 1-ULP flip (`VIOL`) |
| `U4_gamma_overhang_flip` | Unsafe | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | Contractive correct ref flipped by rounding $\eta_k = 3/16$ |
| `U5_domain_escape_kink` | Unsafe | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | `0/32` (`16V/16U`) | Local box $|x_1| \le 1/4$ escaped at visit 0 ($\varepsilon_0 = 3/8$) |

### 3.3 Scaling Across Recurrence Depth $L$ and Width $d$ (Coverage, Verify Time & Proof Size)

| Slice | `M0` Safe TCR | `M1` Safe TCR | `M2` Safe TCR | `M3` Safe TCR | `M0` Med. ms | `M1` Med. ms | `M2` Med. ms | `M3` Med. ms | `M3` Med. Proof Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Depth `L = 2` (`40` safe) | `40.0%` | `50.0%` | `70.0%` | **`80.0%`** | `2.66 ms` | `1.26 ms` | `2.90 ms` | `3.40 ms` | `641 B` |
| Depth `L = 4` (`40` safe) | `40.0%` | `20.0%` | `60.0%` | **`80.0%`** | `4.51 ms` | `2.70 ms` | `7.69 ms` | `8.26 ms` | `965 B` |
| Depth `L = 8` (`40` safe) | `20.0%` | `20.0%` | `60.0%` | **`80.0%`** | `8.42 ms` | `4.57 ms` | `27.77 ms` | `30.59 ms` | `1,742 B` |
| Depth `L = 12` (`40` safe) | `20.0%` | `20.0%` | `60.0%` | **`80.0%`** | `17.22 ms` | `6.86 ms` | `49.95 ms` | `62.05 ms` | `2,816 B` |
| Corner `d = 2, L = 2` | `40.0%` | `50.0%` | `70.0%` | **`80.0%`** | `0.37 ms` | `0.26 ms` | `0.36 ms` | `0.41 ms` | `348 B` |
| Corner `d = 8, L = 8` | `20.0%` | `20.0%` | `60.0%` | **`80.0%`** | `12.29 ms` | `5.22 ms` | `37.93 ms` | `36.77 ms` | `1,871 B` |
| Corner `d = 16, L = 12` | `20.0%` | `20.0%` | `60.0%` | **`80.0%`** | `96.72 ms` | `26.10 ms` | `486.50 ms` | `485.50 ms` | `5,008 B` |

---

## 4. Explicit Negative Findings & Applicability Boundary

1. **Equal-budget compute wall (`O(L^2 d^3)` vs `O(L d^2)`):** Compositional exact-`Fraction` propagation (`M2`, `M3`) achieves `2.67x–2.91x` the safe certification coverage of `M0` and `M1` overall (`80.0%` vs `30.0%` / `27.5%`), **but** at equal verification wall-clock budget (`50 ms` across all widths up to `d=16, L=12`), `M3` projects `0.52` safe certs/`50 ms` vs `1.46` for `M1` and `0.75` for `M0`. On small circuits (`d = 2`), `M3` matches `M1`'s throughput (`14.5` vs `14.9` safe certs/`50 ms`) at nearly `3x` the coverage; by `d = 16, L = 12`, pure-Python exact rational matrix composition reaches `485.5 ms` per circuit (`1,188x` slower than `d=2, L=2`).
2. **Rational bit-length growth:** Even with dyadic-friendly circuit weights, exact `ceil_sqrt_frac(..., 10^9)` products inside scalar `M0` grew to **`691` bits** at `L = 12` (because raising a `10^9`-denominator irrational spectral ceiling to the 12th power multiplies bit-length by $L$). For general dense non-dyadic rational weights, exact unbounded `Fraction` composition becomes impractical without outward-rounded dyadic truncation (cf. `TGR-CREAL-INTERPRETER-01`).
3. **Box interval propagation (`M1`) is NOT uniformly tighter than `M0`:** On `S3_damped_rotation_wrapping`, `M1` drops from `50%` (`L=2`) to `0%` (`L >= 4`, `8/32` overall) while exact-spectral `M0` certifies `32/32` (`100%`).
4. **Independent-unit local MVT (`M3`) still abstains (`UNKNOWN`) on correlated kink straddling (`S5`):** Recovering `S5` requires relational / zonotope / coupled-interval relaxations that preserve shared pre-activation identities across units.
5. **No general neural correctness claim:** Every certificate here proves **finite-horizon preservation of an independently verified reference decision** (`y_ref == y_gold`) on explicitly specified rational circuits with certified $\eta_k$ and $\Omega_k$. As detailed in [`TRANSCENDGRAM_MATRIX_CROSSWALK.md`](TRANSCENDGRAM_MATRIX_CROSSWALK.md), verbatim application to real neural networks (such as `Nanbeige4.3-3B`) remains blocked by non-associative BF16/Q4_1 kernels, multi-token softmax/RMSNorm curvature, `3072x3072` exact matrix scaling, and the requirement for an independent oracle.

---

## 5. Independent Verification & Reproducibility Artifacts

- [`independent_checker_v3.py`](independent_checker_v3.py): Zero-trust pure-stdlib exact `Fraction` checker (`M0..M3`, `LDL^T` spectral audit, proof tamper verification, `CERTIFIED` / `VIOLATED` / `UNKNOWN`).
- [`bound_generators.py`](bound_generators.py): Strictly separated untrusted proof-object producer (measures generation ms, total bytes, and proof-only bytes).
- [`benchmark_tgr03.py`](benchmark_tgr03.py) → [`tgr03_benchmark_receipt.json`](tgr03_benchmark_receipt.json): Full reproducible Experiment A (`40 x 3`) + Experiment B (`320` multi-width/depth circuits) benchmark & receipts.
- [`test_tgr03.py`](test_tgr03.py): `7/7` passing unit tests (AST stdlib separation, `500`-rational `ceil_sqrt_frac` vs `128`-bit `mpmath.iv`, exact `LDL^T` spectral audit, `128`-bit `mpmath.iv` parity on `M0..M3`, `10` malicious/tampered generator rejections, `2,000`-trial nonlinear MVT empirical check, full benchmark invariants).
- [`TRANSCENDGRAM_MATRIX_CROSSWALK.md`](TRANSCENDGRAM_MATRIX_CROSSWALK.md): Exact certified matrix-operator crosswalk to `patrickdugan/TranscendgramReals`.
- [`SHA256SUMS.json`](SHA256SUMS.json): LF-normalized SHA-256 integrity manifest of all bundle artifacts.
