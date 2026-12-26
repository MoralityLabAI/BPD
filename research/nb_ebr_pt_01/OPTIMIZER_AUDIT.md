# `NB-EBR-PT-01` — Optimizer, Gradient Path & Parameter/FLOP Parity Audit

**Primary Upstream Reference:** [Energy-Based Reasoners (EBR) §3 & Appendix A](https://arxiv.org/html/2611.08977v1) · [`wwillchen/ebr@5036bda8`](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30)
**Frozen-Retrofit Baseline Audited Against:** [`Gimme/qwen_gimme_ebr_01@691351b1`](https://github.com/MoralityLabAI/DataGoblin/blob/691351b111f01bde6e7ba4cd2caa389d92d00dfc/Gimme/qwen_gimme_ebr_01/REPORT.md)
**Machine-Readable Receipts:** [`receipts/optimizer_audit.json`](receipts/optimizer_audit.json) · [`receipts/parameter_flop_parity.json`](receipts/parameter_flop_parity.json) · [`src/optimizer_audit.py`](src/optimizer_audit.py)

---

## 1. Executive Audit Findings

Before committing any GPU compute to Stage B (`Nanbeige/Nanbeige4.3-3B@1839e48b` BF16), we audited four pre-compute failure modes inherited from `EBR` Appendix A and `Gimme/qwen_gimme_ebr_01`:

1. **Matched Parameter Parity Achieved (`<= 0.17%` at `d=3072`, `<= 1.74%` at `d=64`):** Controls 1 (`ordinary`), 2 (`spherical`), and 3 (`ebr`) are capacity-matched to `1.608M–1.611M` trainable parameters at Nanbeige's native width `d = 3072` (`25.8K–26.2K` at CPU reference `d = 64`).
2. **Closed-Form Analytic $\nabla_{\hat{z}} E_\phi$ Matches Eager `torch.autograd.grad` to `<= 7.45e-9` AND Eliminates Inference Autograd Penalty:** Directly resolving `Gimme`'s `1.64×–2.54×` eager autograd wall-clock penalty at inference, closed-form analytic differentiation runs inside `torch.no_grad()` and speeds up inference by **`1.924×` at `d = 64`** and **`1.292×` at `d = 3072`**. Conversely, during *training*, eager `torch.autograd.grad(..., create_graph=True)` is **`~1.22×` faster** (`0.820×` / `0.822×` analytic vs. autograd ratio) because PyTorch's fused C++ autograd kernel avoids Python-level intermediate allocations in the backward pass. **Recommendation:** use closed-form analytic $\nabla_{\hat{z}} E_\phi$ at inference (`torch.no_grad()`), and either closed-form analytic or gradient-clipped autograd during training.
3. **EBR Appendix A.2 `Muon + AdamW` Hybrid Beats `AdamW` AND Tightly Bounds the Energy Jacobian Spectral Norm:** On the `240`-step Bench A CPU audit (`d = 64`), `Muon + AdamW` (`5`-step quintic Newton-Schulz orthogonalization on 2D hidden weights, momentum `0.95`, Nesterov, LR scaled by $0.2\sqrt{\max(m, n)}$; `AdamW` $\beta = (0.9, 0.95)$ on 1D/head parameters) achieved the best unseen dev transition accuracy (**`0.9653`** vs. `0.9514` `AdamW`), best calibrated Brier (**`0.05411`** vs. `0.07289`), zero non-finite gradients, and a **`4.78×` tighter spectral norm** on `proj_z` (`1.5527` vs. `7.4236` `AdamW`, `10.3411` unclipped 2nd-order autograd) — naturally regularizing the energy gradient Lipschitz constant.
4. **Short-Horizon Raw EMA Trap Caught (`0.999` Without Bias Correction):** `EBR` Appendix A uses `EMA = 0.999` over `30,000–70,000` training steps (`0.999^{30000} \approx 9.3 \times 10^{-14}`). Applying raw un-warmed `EMA = 0.999` naively to a short `240`-step observer post-training run retains **`78.65%` of random initialization weights** ($0.999^{240} = 0.7865$), degrading unseen dev accuracy to **`0.8889`** and blowing Brier up by **`2.43×`** (`0.13146` vs. `0.05411`). **Mandate:** always use bias-corrected EMA (`decay = 0.99` with `1 - \beta^t` warm-up, or $\text{decay}_t = \min(\beta, (1+t)/(10+t))$).

---

## 2. Exact Parameter & FLOP Parity Matrix (`d = 64` and `d = 3072`)

Source: [`receipts/parameter_flop_parity.json`](receipts/parameter_flop_parity.json).

### A. CPU Reference Scale (`d = 64`)

| Control ID | Role | Trainable Params | Diff vs. `ctrl1` | Analytic Infer FLOPs / Play | Relative FLOPs vs. `ctrl1` |
|---|---|---:|---:|---:|---:|
| `ctrl0_native_output_confidence` | Terminal output confidence (`GAUGE-05`) | `20` | — | `32` | `0.0006×` |
| `ctrl1_ordinary_supervised_observer` | Ordinary Euclidean MLP (`Gimme O1/O2`) | `25,797` | `0.000%` | `50,944` | `1.00×` |
| `ctrl2_spherical_observer` | Polar unit vectors + separate radius | `26,245` | `+1.737%` | `74,368` | `1.46×` |
| `ctrl3_ebr_inspired_observer` | Decoupled EBR scalar energy + Eq. (5) | `25,992` | `+0.756%` | `122,480` | `2.40×` |

### B. Full Frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` Scale (`d = 3072`)

| Control ID | Role | Trainable Params | % of Frozen Nanbeige (`4.170B`) | Diff vs. `ctrl1` | Analytic Infer FLOPs / Play | Relative FLOPs vs. `ctrl1` |
|---|---|---:|---:|---:|---:|---:|
| `ctrl0_native_output_confidence` | Terminal output confidence (`GAUGE-05`) | `20` | `0.0000005%` | — | `32` | `0.00001×` |
| `ctrl1_ordinary_supervised_observer` | Ordinary Euclidean MLP (`proj=128, hid=256`) | `1,608,069` | `0.0386%` | `0.000%` | `3,214,848` | `1.00×` |
| `ctrl2_spherical_observer` | Polar unit vectors + separate radius | `1,608,965` | `0.0386%` | `+0.056%` | `4,297,984` | `1.34×` |
| `ctrl3_ebr_inspired_observer` | Decoupled EBR scalar energy (`d_E=242, coda=128`) | `1,610,784` | `0.0386%` | `+0.169%` | `9,520,048` | `2.96×` |

> **Cost Honesty Note:** At `d = 3072`, `ctrl3` matches `ctrl1` within **`+0.169%`** trainable parameters (`~1.61M`, `< 0.04%` of frozen Nanbeige's `4,169,800,704` weights), while its closed-form energy evaluation (`E0`, `E1`, tangent gradient $\nabla_{\mathcal{M}} E_\phi$, and `k = 1` virtual EBR step) costs **`2.96×`** the observer-only FLOPs of `ctrl1` (`9.52M` vs. `3.21M` FLOPs/play) — negligible (`< 0.001%`) relative to a single frozen Nanbeige 4.3 two-pass forward pass (`~10^{12}` FLOPs).

---

## 3. Closed-Form Analytic $\nabla_{\hat{z}} E_\phi$ vs. Eager `torch.autograd.grad` Audit

In `Gimme/qwen_gimme_ebr_01`, eager PyTorch `torch.autograd.grad(..., create_graph=True)` imposed a **`1.64×–2.54×` CPU wall-clock penalty** even at matched analytic FLOPs. For `ctrl3_ebr_inspired_observer`, the scalar energy functional over unit-RMS normalized latent $\hat{z}$ and context $\hat{u}$ is:

$$E_\phi(\hat{z}; \hat{u}) = \frac{1}{2} \left\| \mathrm{SiLU}\!\left(W_z \hat{z} + W_u \hat{u} + b_1\right) \right\|_2^2 + v^\top \mathrm{SiLU}\!\left(W_z \hat{z} + W_u \hat{u} + b_1\right)$$

Let $a = W_z \hat{z} + W_u \hat{u} + b_1$, $s = \sigma(a)$, $h = a \odot s = \mathrm{SiLU}(a)$, and $\mathrm{SiLU}'(a) = s \odot (1 + a (1 - s))$. Then the exact closed-form gradient with respect to $\hat{z}$ is:

$$\nabla_{\hat{z}} E_\phi(\hat{z}; \hat{u}) = W_z^\top \Big( (h + v) \odot \mathrm{SiLU}'(a) \Big)$$

and its unit-RMS tangent-space projection (per `EBR` Eq. 2 manifold projection $\Pi_{\mathcal{M}}$) is:

$$\nabla_{\mathcal{M}} E_\phi(\hat{z}; \hat{u}) = \nabla_{\hat{z}} E_\phi - \frac{\langle \nabla_{\hat{z}} E_\phi, \hat{z} \rangle}{\|\hat{z}\|_2^2} \hat{z}$$

Source: [`receipts/optimizer_audit.json`](receipts/optimizer_audit.json) (`torch 2.15.0+cpu`, single-threaded `OMP_NUM_THREADS=1`):

| Scale (`d_model`, Batch `B`) | `max \|ΔE1\|` | `max \|Δ‖∇_M E‖\|` | `max \|Δr_ebr\|` | `max \|Δ∇_θ L\|` (2nd-order param grads) | Analytic Infer (`ms`) | Autograd Infer (`ms`) | Infer Speedup | Analytic Train (`ms`) | Autograd Train (`ms`) | Train Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d = 64`, `B = 32` | `0.0` | `4.66e-10` | `1.05e-09` | `7.45e-09` | **`3.676`** | `7.073` | **`1.924×`** | `20.158` | **`16.537`** | `0.820×` |
| `d = 3072`, `B = 16` | `0.0` | `5.82e-11` | `8.73e-11` | `3.73e-09` | **`18.608`** | `24.042` | **`1.292×`** | `55.871` | **`45.925`** | `0.822×` |

**Audit Conclusion:** Numerical parity is machine-exact (`<= 7.45e-9` across energy values, tangent gradient norms, EBR Eq. 4 residuals, AND second-order parameter gradients $\nabla_\theta \mathcal{L}$). Analytic mode cleanly eliminates inference-time autograd graph construction (`1.29×–1.92×` speedup, compatible with `torch.no_grad()` and quantized/ONNX export). During training, eager autograd's C++ fused double-backward kernel is ~`18%` faster on CPU (`45.9 ms` vs. `55.9 ms` at `d = 3072`), while analytic mode avoids `create_graph=True` graph retention if memory-constrained.

---

## 4. Four-Optimizer Stability & Calibration Comparison (`240` Steps, Bench A `d = 64`)

All four optimizer configurations trained identical `ctrl3_ebr_inspired_observer` initializations (`seed = 202601`, `40` epochs × `6` steps/epoch = `240` steps, batch size `32`, `lr = 2e-3` with `10%` linear warmup + cosine decay to `5%`, evaluated on unseen `dev_unseen` `36` roots = `144` plays with `cal`-only Platt scaling).

Source: [`receipts/optimizer_audit.json`](receipts/optimizer_audit.json).

| Optimizer Configuration | Unseen Dev Trans. Acc | Unseen Dev Valid Brier | `grad_norm` Median / Max | Non-Finite Steps | `proj_z` Spectral Norm ($\sigma_{\max}(W_z)$) | Theoretical Init Weight Retained in EMA | Wall Time (`s`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`muon_adamw_ebr_appA2_bcema`** (`EBR` App. A.2: 5-NS Muon on 2D + AdamW on 1D/heads, `clip=1.0`, bias-corrected `EMA=0.99`) | **`0.9653`** | **`0.05411`** | `2.713` / **`4.376`** | **`0`** | **`1.5527`** | `0.00%` | `5.905` | **RECOMMENDED PRIMARY** |
| **`adamw_cos_clip1_bcema`** (`AdamW` $\beta=(0.9, 0.95)$, `wd=0.01`, `clip=1.0`, bias-corrected `EMA=0.99`) | `0.9514` | `0.07289` | `2.669` / `4.424` | `0` | `7.4236` | `0.00%` | `4.248` | Viable secondary fallback |
| `adamw_unclipped_autograd_2nd_order` (Unclipped `AdamW` + eager 2nd-order autograd — `EBR` App. A.3 stress test) | `0.9028` | `0.08998` | `2.430` / `4.488` | `0` | **`10.3411`** | `0.00%` | `4.493` | **REJECT** (`6.66×` spectral inflation, `-6.25 pp` acc) |
| `adamw_raw_ebr_ema_0999_trap` (**Control Trap:** raw `EBR` `EMA=0.999` without bias correction) | `0.8889` | **`0.13146`** | `2.654` / `7.256` | `0` | `2.0623` | **`78.65%`** | `4.599` | **REJECT** (under-warmed EMA trap on `< 2k` steps) |

### Why `Muon + AdamW` Matters Specifically for Energy Observers

In an energy observer where the downstream feature includes $\nabla_{\hat{z}} E_\phi(\hat{z}; \hat{u}) = W_z^\top ((h + v) \odot \mathrm{SiLU}'(a))$, the Lipschitz constant of the energy gradient scales quadratically with $\|W_z\|_2^2$. Under unclipped second-order `AdamW`, $\sigma_{\max}(W_z)$ inflated to **`10.3411`** (`7.4236` even with `clip = 1.0`). Muon's 5-step quintic Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`) keeps 2D weight updates near-isometric, naturally holding $\sigma_{\max}(W_z) = \mathbf{1.5527}$ (`4.78×` lower than clipped `AdamW`, `6.66×` lower than unclipped autograd) while simultaneously improving unseen-world accuracy (`+1.39 pp`) and Brier (`-0.01878`).

---

## 5. Stage-B Optimizer Lock (Conditional on Human Authorization)

If Stage B (`Nanbeige/Nanbeige4.3-3B@1839e48b` frozen feature extraction + decoupled observer training) is authorized:
- **Primary optimizer for Controls 1, 2, and 3 (strictly matched):** `MuonAdamWHybrid` (`5`-step Newton-Schulz on 2D hidden weights, `mom = 0.95`, Nesterov, $0.2\sqrt{\max(m, n)}$ LR scaling; `AdamW` $\beta = (0.9, 0.95)$, `wd = 0.03` on 1D/bias/output heads), `clip_grad_norm = 1.0`, `10%` linear warmup + cosine decay, bias-corrected `EMA = 0.99`.
- **Control 0 (`20` params):** `AdamW` ($\beta = (0.9, 0.95)$, `wd = 1e-3`, `clip = 1.0`) + `cal`-only Platt scaling.
- **Gradient mode for `ctrl3`:** `grad_mode="analytic"` at inference (`torch.no_grad()`, solving `Gimme`'s wall-clock penalty); `grad_mode="analytic"` (or `"autograd"` with `clip = 1.0`) during training — numerically identical to `<= 7.45e-9`.
- **No unfrozen backbone updates, no coupled feedback loops:** Backbone parameters remain `requires_grad = False` (`0` optimizer states on Nanbeige's `4.170B` weights).
