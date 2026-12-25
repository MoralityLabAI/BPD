# Loop Schedule Algebra (LSA) Specification — `NB-SPHERE-ENERGY-01`

This document formalizes the four frozen-weight experimental arms (`Arms A–D`), the pinned upstream recurrent comparators (`Nanbeige 4.3-3B`, `Dory 1.0-4B`, `nGPT`, `EBR`, `Dory 2.0-4B`), and the separately specified prospective nested-loop proposals (`P1–P4`) in MoralityLabAI's canonical **Loop Schedule Algebra (LSA)** 8-tuple notation:

$$\mathcal{A} = (S,\; \Phi,\; w,\; \text{input},\; g,\; \sigma,\; \pi,\; \rho)$$

Executable parser, word expander, and formal non-interference verifier: [`src/lsa_notation.py`](src/lsa_notation.py) · Machine-checked receipt: [`receipts/lsa_audit.json`](receipts/lsa_audit.json).

---

## 1. Visit-Symbol Grammar & Passive Non-Interference Theorem

Each symbol $v \in \Sigma$ declares `(name, module, reads, writes, is_observer)`. Schedule words $w$ are constructed from atomic symbols via sequential concatenation (`.`), integer repetition powers (`^`), parentheses, and parallel read-only observer taps (`||`).

**Definition (Passive Coordinate Observer vs. Model-State Mutation):**
An LSA instance $\mathcal{A}$ is a **passive read-only observer** over a frozen backbone if and only if:
1. All registers referenced by $w$ are declared in $S$;
2. For every observer visit $O$ (`is_observer = True`) and every backbone visit $M$ (`is_observer = False`):
   $$\mathrm{writes}(O) \cap \mathrm{reads}(M) = \emptyset \quad \text{and} \quad \mathrm{writes}(O) \cap \mathrm{writes}(M) = \emptyset;$$
3. The gradient mask is empty: $g = \emptyset$ (`frozen`).

`verify_passive_non_interference` in [`src/lsa_notation.py`](src/lsa_notation.py) certifies `passive_non_interfering_verified = true` for **all four experimental arms (Arms A–D)** and `false` (`modifies_base_state = true`) for every upstream recurrent comparator and prospective nested-loop architecture.

---

## 2. Four Frozen-Weight Experimental Arms (Shared Frozen Nanbeige 4.3-3B Backbone)

All four arms share the exact pinned `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` forward pass:
- **Physical modules $\Phi_{\text{base}}$:** `E_in` (`Embedding(166144, 3072)`), `L_22` (`22` sequential `NanbeigeDecoderLayer`s, Pre-RMSNorm + GQA `48Q/8KV`, `head_dim=128`, `rope_theta=120M` + SwiGLU `10752`), `N` (`NanbeigeRMSNorm(3072, eps=1e-5)` applied after **every** loop because `skip_loop_final_norm = false`), and `H_lm` (untied `Linear(3072, 166144)`).
- **Backbone word:** `E_in . (L_22 . N)^2 . H_lm` (`44` logical decoder layer visits + `2` loop-exit norms).
- **Gradient mask:** $g = \emptyset$ (frozen weights).
- **Carry policy $\pi$:** `per_loop` KV cache (`44` logical cache slots indexed `loop_idx * 22 + layer_idx`).

| Arm | Schedule Word $w$ | Added Observer Registers $\subset S$ | Coordinate Reparameterization / Update Law $\rho$ | Non-Interference Certified |
|---|---|---|---|---|
| **Arm A** (`arm_a_native_two_pass`) | `E_in.(L_22.N)^2.H_lm.O_base` | `obs_a` | Base Euclidean Pre-RMSNorm untouched; observes terminal confidence (`margin_tf`, `margin_top12`, `full_vocab_p1`, `neg_entropy`) + loop-exit readout & Schur dark revision | **PASS (`true`)** |
| **Arm B** (`arm_b_spherical_observer`) | `E_in.(L_22.N)^2.H_lm.O_sph` | `obs_u`, `obs_r` | Base Euclidean Pre-RMSNorm untouched; passive polar chart $h_v = r_v u_v$ ($u_v \in S^{d-1}$, $r_v = \|h_v\|_2 > 0$ retained separately) + $\mathrm{GL}_d$-covariant whitened dual-metric sphere $(u_v^{(M)}, r_v^{(M)})$ | **PASS (`true`)** |
| **Arm C** (`arm_c_energy_observer`) | `E_in.(L_22.N)^2.H_lm.O_eng` | `obs_E` | Base Euclidean Pre-RMSNorm untouched; zero inner gradient steps; passive 3-term constraint-consistency energy $E_{\text{obs}} = w_{\text{sym}} E_{\text{sym}} + w_{\text{compat}} E_{\text{compat}} + w_{\text{rew}} E_{\text{rew}}$ | **PASS (`true`)** |
| **Arm D** (`arm_d_combined_meta_coda`) | `E_in.(L_22.N)^2.H_lm.(O_base \|\| O_sph \|\| O_eng).O_coda` | `obs_a`, `obs_u`, `obs_r`, `obs_E`, `obs_coda` | Base Euclidean Pre-RMSNorm untouched; passive partial-chart BPD meta-coda combiner over terminal confidence + sphere/radius + constraint energy with explicit `UNKNOWN` abstention out of support | **PASS (`true`)** |

---

## 3. Why Coordinate Changes $\neq$ Model-State Changes (Mathematical Distinction)

1. **Arm B vs. nGPT / Dory 1.0:**
   - In **nGPT** (`arXiv:2410.01131v2`, `NVIDIA/ngpt@ed19eb23`) and **Dory 1.0** (`arXiv:2611.03998v1`, `ee517dd3`), every weight matrix row and every hidden vector is constrained to $S^{d-1}$, and each sublayer performs hyperspherical interpolation:
     $$h \leftarrow \mathrm{Norm}\!\Big(h + |\alpha| \odot \big(\mathrm{Norm}(f_{\text{block}}(h)) - h\big)\Big)$$
     with learned eigen learning rates $\alpha$ (`ngpt_alpha_init = 0.05`) and scaling vectors (`sqk`, `suv`, `sz`). Radius does not exist as a free hidden degree of freedom.
   - In **Arm B**, Nanbeige's frozen hidden states evolve in unconstrained Euclidean space $\mathbb{R}^{3072}$ (modulated by learned RMSNorm weights at each layer and loop exit). Projecting $h_v \mapsto (u_v, r_v)$ is strictly a **passive coordinate chart change**:
     - Raw $S^{d-1}$ angles are invariant under $\mathrm{O}(d) \times \mathbb{R}_{>0}$, **NOT** under non-orthogonal $\mathrm{GL}_d$ basis changes (`raw_sphere_GL_d_drift = 0.0803–0.4024 rad` in our empirical audit).
     - Transporting the dual readout basis covariantly ($W_{\text{pred}} \mapsto W_{\text{pred}} G^{-1}$) and whitening in dual coordinates yields **exact $\mathrm{GL}_d$ invariance ($\le 2.0 \times 10^{-15}$)**, while retaining $r_v$ separately prevents polar-angle blowup near the calibration origin $\mu$!

2. **Arm C vs. EBR:**
   - In **EBR** (`arXiv:2611.08977v1`, `wwillchen/ebr@5036bda8`), a learned scalar energy network $E_\theta(z; x)$ directly **mutates** the latent state across $C = 21$ inner gradient-descent microsteps per segment ($M = 4$ segments):
     $$z_{t+1} = \mathrm{sphere}_{\text{rms}}\!\big(\mathrm{rms\_norm}(z_t) + \sigma \epsilon_t - \alpha \nabla_z E_\theta(z_t; x)\big)$$
     trained via second-order backpropagation (`create_graph = True` on the last `grad_cycles = 7` steps) and forward/reverse SXM exploration on algorithmic 2D boards (`Sudoku-Extreme`, `Maze-Hard`, `N-Queens`, `Graph Coloring`).
   - In **Arm C**, zero gradient updates touch Nanbeige's residual stream ($0$ inner gradient steps, $g = \emptyset$). Arm C evaluates external symbolic Stagecraft constraints and calibrated cross-visit compatibility passively. Crucially, as proved in our `stagecraft_symbolic.py` false-consistency theorem, **two contradictory semantic interpretations (`SAT` vs. `UNSAT`) both satisfy $E_{\text{sym}} = 0$**, so energy descent alone cannot certify correctness!

---

## 4. Upstream Recurrent Comparators (Full LSA 8-Tuples)

| Architecture (Pinned) | $S$ | $w$ | Input Injection | Carry $\pi$ | Update Law $\rho$ |
|---|---|---|---|---|---|
| **Nanbeige 4.3-3B** (`1839e48b`) | `{x, h, h_exit, kv, logits}` | `E_in.(L_22.N)^2.H_lm` | $h_0 = E_{\text{in}}(x)$; no loop re-injection | `per_loop` KV (44 slots) | Euclidean Pre-RMSNorm + loop-exit `N` |
| **Dory 1.0-4B** (`ee517dd3`) | `{x, u, u_in, kv, logits}` | `E_in.I_16.(R_40)^2.O_16.H_sz` | $u_0 = \mathrm{Norm}(E_{\text{in}}(x))$; $u_{\text{in}}$ re-injected into every `R_40` loop | `per_loop` (config) or `last_loop` KV | Intrinsic nGPT hypersphere LERP+Norm (`alpha`, `sqk`, `suv`, `g_proj`, `sz`) |
| **Dory 2.0-4B** (`d6a003a0`) | `{x, s, h_in, r_i, tau_kappa, c_i, kv_gdp, logits}` | `E_in.I_14.(C_cond.R_24.Delta)^4.O_14.H_lm` | $\tilde{s}_i = s_{i-1} + h_{\text{in}}$ + loop-conditioned entry modulation | `last_loop` KV (3 full-attn in `R_24`) + fixed GDP state | Non-nGPT adaptive-delta $s_i = s_{i-1} + \hat{\beta}_i \odot (r_i - s_{i-1})$ + sinusoidal $(\tau_i, \kappa)$ conditioning (`relu2` MLP + GDP Householder-3) |
| **EBR** (`5036bda8`) | `{x, z, grad_E, E_val, halted, logits}` | `Init.((G_E.P_sph)^21.Halt)^4.Dec` | Additive puzzle embedding $z + x$ at every microstep | $z$ carried & detached across $M=4$ segments | Explicit gradient descent on $E_\theta(z; x)$ + whole-board unit-RMS `sphere()` |

---

## 5. Prospective Nested-Loop Proposals (Summary Words — Review Only)

Full specifications, parameter deltas, VRAM envelopes, and authorization gates live separately in [`ARCHITECTURE_PROPOSALS.md`](ARCHITECTURE_PROPOSALS.md) and [`configs/prospective_nested_loops.json`](configs/prospective_nested_loops.json):
- **`P1` (Loop-Conditioned Coda):** `E_in.(C_cond.L_22c.N.Delta)^4.MCoda.H_lm` *(Dory 2.0-inspired, zero-init step-0 equivalence)*
- **`P2a` (Tangent-Space Spherical Adapters):** `E_in.(L_22.TangentSphUpdate.N)^K.H_lm` *(explicitly NOT true nGPT)*
- **`P2b` (Scratch nGPT Nested Loop):** `E_in.I_blk.(R_blk)^K.O_blk.H_sz` *(true nGPT; multi-trillion-token pretrain)*
- **`P3` (EBR Bottleneck Coda Refiner):** `E_in.(L_22.N)^2.Enc_z.((G_E.P_sph)^8)^2.Dec_z.H_lm` *(second-order bottleneck energy descent)*
- **`P4` (BPD Dual-Timescale Meta-Coda):** `E_in.((L_22.N)^2.Obs_SE.M_coda.Bridge)^2.H_lm` *(outer constraint loop wrapping frozen Nanbeige core)*
