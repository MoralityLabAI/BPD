# Certified Matrix-Operator Crosswalk: `BPD-TGR-03` ↔ `patrickdugan/TranscendgramReals`

This document maps the exact mathematical machinery from **`patrickdugan/TranscendgramReals`** that transfers cleanly into **`BPD-TGR-03`** (`MoralityLabAI/BPD#438`, `research/bpd_mature_prereg_01/tgr03_tight_bounds/`) and explicitly identifies **which assumptions break in actual neural networks** (e.g., `Nanbeige4.3-3B` BF16 / `Q4_1`).

---

## 1. Pinned Upstream Revisions

| Repository / Branch | Exact Commit SHA | Primary Artifact(s) Audited |
|---|---|---|
| `patrickdugan/TranscendgramReals` (`main`) | `6cb1be8aea40753de4fce61f719badb4e25fd581` | `research/TGR-CONTEXT-OPERATOR-02/REPORT.md`, `research/TGR-CREAL-INTERPRETER-01/REPORT.md`, `experiments/check_creal_invariant.js` |
| `patrickdugan/TranscendgramReals` (`phase1/math-core`) | `5a0de9df8eadce4d3d35a056477a8dead616065b` | `transcendgram/schema.py` (`RigorTier`, `DEFAULT_GUARDRAILS`), `analyzers/{bifurcation,discretization,automaticity}.py` |
| `patrickdugan/TranscendgramReals` (`research/atg36-moments`) | `918b6a73f1f51383ab8c4c73bcbbfcd3d737db47` | `research/ATG-36/READOUT.md`, `research/ATG-36/MOMENTS.md` |
| `patrickdugan/TranscendgramReals` (`research/thin-matmul-01`) | `b3ca9a05eefc35eaec4b44ad1812e7a32327f7e3` | `research/THIN-MATMUL-01/PROTOCOL.md` |
| `patrickdugan/TranscendgramReals` (`research/qtp-certified-readout`) | `c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab` | `research/certified_token_readout/readout04/` |
| `MoralityLabAI/BPD` (`research/bpd-mature-prereg-01`) | `053e33850fabf8c778b2dc3d1237cd0139d0fc55` | `BPD-TGR-02` (`cert_checker.py`, `REPORT_TGR02.md`, `TRANSCENDGRAM_CROSSREF.md`) |

---

## 2. Machinery That Transfers Cleanly to `BPD-TGR-03`

| `TranscendgramReals` Component | Exact Mechanism | How It Transfers into `BPD-TGR-03` |
|---|---|---|
| **`TGR-CONTEXT-OPERATOR-02`** (`6cb1be8`) — Exact rational semigroup / Markov-chain composition | Quantizes learned operators onto an exact rational lattice ($D = 65{,}536$), composes exact integer transitions instead of fragile trig/spectral shortcuts (`98,304` endpoint records; reachable-edge guard `8,495/16,384` with `0` wrong accepts), enforces strict inequality (`2 sum_j c_j (D - q[j, f(j)]) < D`), and explicitly abstains (`unqualified`) past `k = 4096` to bound integer growth. | Directly motivates **`M2`/`M3` exact rational state-transition composition** $\Phi_{k,t} = M_{k-1}\cdots M_t$: preserves exact cross-visit algebraic cancellations (`S1`: $B_1 B_0 = \frac{49}{64} I_2$) and orthogonal geometry (`S3`) without floating-point drift, while strictly rejecting exact ties (`U3`) and bounding horizon/width via explicit `UNKNOWN` abstention. |
| **`TGR-CREAL-INTERPRETER-01`** (`6cb1be8`) — Outward-rounded dyadic intervals & coupled reasoning | Represents continuous reachable enclosures as exact BigInt dyadic intervals $[l, u]/2^b$ with guaranteed outward rounding, throws/abstains on out-of-domain arguments, and introduces a **coupled rule** for $d(u) = (A(u) - A(u+1/32))/2$ when natural interval evaluation loses input correlation (`224 -> 72` boxes). | Directly mirrors two findings in `BPD-TGR-03`: (1) strict outward integer ceilings (`ceil_sqrt_frac` via `math.isqrt`, verified `u*u >= q`) + exact domain containment (`U5`), and (2) our negative witness **`S5_correlated_kink_straddle`** ($+2\,\text{clip}_1(x_0) - 2\,\text{clip}_1(x_0) \equiv 0$), proving that independent unitwise slope enclosures (`M3`) hit the exact same correlation-loss wall unless coupled/relational rules are added! |
| **`ATG-36` (`READOUT.md`, `918b6a7`)** — Directional slab+ball readout support & square-root avoidance | Certifies argmax pruning on integer token scores (`w_i . x + b q_i`, lowest-index tie-break) by projecting onto informative coordinates (`65,536 -> 24,496` rows on thin/anisotropic and `24,640` on rotated geometry), squaring strict gaps to avoid `sqrt` rounding, and pricing metadata overhead (`8 / (B d)` break-even). | Directly transfers to **`M2`/`M3` directional readout pullback** $\Phi_{L,t}^\top (w_{y^*} - w_j)$ (eliminating orthogonal nuisance growth in `S2` and rotated wrapping in `S3`), exact squared/outward-ceiled strict margin inequalities (`U3`), and explicit certificate-byte / equal-budget accounting (`0.52` vs `1.46` safe certs/`50 ms`). |
| **`phase1/math-core` (`5a0de9d`)** — `RigorTier` separation & `DEFAULT_GUARDRAILS` | Separates `EXACT` verified proofs from `EMPIRICAL_OBSERVATION` and forbids equating heuristic stability indices (`δ`) with functional correctness (`τ`). | Preserved intact from `TGR-02`: AST-enforced pure-stdlib independent checker (`independent_checker_v3.py`), `0/160` FCR across all `U1..U5` (including contractive wrong attractors `U1` and depth-shift collapses `U2`), and explicit separation of finite-circuit guarantees from neural hypotheses. |

---

## 3. Assumptions That Fail in Actual Neural Networks (e.g., `Nanbeige4.3-3B`)

Every transfer mechanism above rests on explicit preconditions that **do NOT currently hold** for real multi-billion-parameter looped transformers:

1. **Floating-point & quantized matmuls are NOT field operations (`THIN-MATMUL-01`, `b3ca9a0`):**
   - `THIN-MATMUL-01/PROTOCOL.md` explicitly warns: *"BF16/FP32 dot products are not field operations, so do not infer numerical parity from exact algebra."*
   - In `BPD-TGR-03`, exact cancellation $B_1 B_0 = \frac{49}{64} I_2$ holds because `circuit_spec` supplies exact rational matrices plus a certified additive rounding budget $\|r_k\|_2 \le \eta_k$. On GPU BF16 tensor cores or AMD XDNA2 `Q4_1+Q8_0` NPU kernels (`Nanbeige4.2/4.3-3B`), fused-multiply-add accumulation order, blockwise dequantization, and non-associative reductions produce state-dependent cancellation errors for which tight certified $\eta_k$ bounds do not yet exist.
2. **Global and box-local Jacobian enclosures explode across multi-token softmax attention and RMSNorm:**
   - `TGR-CREAL-INTERPRETER-01` explicitly notes its fixed scalar two-token `tanh(u)` attention is *"not a complete abstract interpreter for arbitrary multi-head attention, normalization or GELU."*
   - In a real looped transformer (`d = 3072`, `H = 24` attention heads, RoPE `theta = 70M–120M`, SwiGLU MLP, RMSNorm), cross-token attention Jacobians couple the entire sequence length $T \times d$, and RMSNorm introduces $1/\|x\|_2$ curvature that diverges near small norms unless strict non-zero norm lower bounds are independently certified at every visit and token.
3. **Exact `Fraction` matrix composition hits an `O(L^2 d^3)` compute and bit-length wall:**
   - Even with sparse dyadic weights, our benchmark measured pure-Python exact `M3` verification climbing from **`0.41 ms`** (`d = 2, L = 2`) to **`485.50 ms`** (`d = 16, L = 12`) — a **`1,188x`** jump — and scalar irrational ceilings hit **`691` bits** at `L = 12`.
   - At `Nanbeige4.3-3B` scale (`d = 3072`, `44–66` effective layer/loop visits, dense non-dyadic weights), exact rational composition $\Phi_{k,t} \in \mathbb{Q}^{3072 \times 3072}$ is completely intractable without (a) outward-rounded dyadic matrix truncation (extending `TGR-CREAL-INTERPRETER-01`'s `[l,u]/2^b` contract to matrix intervals with explicit truncation error folded into $\beta_k$), and (b) compiled/vectorized interval linear algebra with independent spot/certificate checking.
4. **Independent reference oracle (`y_ref == y_gold`) remains strictly external:**
   - Neither `TGR-CONTEXT-OPERATOR-02`, `TGR-CREAL-INTERPRETER-01`, `ATG-36`, nor `BPD-TGR-03` can certify **truth from scratch** on open-ended neural tasks. All four certify **preservation or equivalence** relative to a declared rational recurrence, quantized transition model, or externally verified gold label $y_{\text{gold}}$.
5. **Cross-unit nonlinear correlation loss (`S5` ↔ `TGR-CREAL-INTERPRETER-01 §3`):**
   - Real transformer MLPs (SwiGLU / gated projections) routinely exhibit large opposing weights whose pre-activations share common input subspaces. As `S5_correlated_kink_straddle` demonstrates on just two units, independent unitwise local slope locking (`M3`) returns `UNKNOWN` whenever correlated units straddle a kink; scaling tighter bounds to neural subblocks will require relational / zonotope / linear-relaxation (CROWN/Alpha-Beta) propagators backed by outward-rounded rational verification.

---

## 4. Concrete Next Research Bridge (Scoped, Non-Overclaiming)

To push beyond finite `d <= 16` circuits without sacrificing `0%` false certification:
1. **Outward-rounded dyadic matrix composition (`[M_lo, M_hi] / 2^b`):** Apply `TGR-CREAL-INTERPRETER-01`'s fixed-denominator outward dyadic rounding to $\Phi_{k,t}$ after each visit, folding the exact truncation radius directly into $\beta_k$ so rational bit-length stays strictly $O(b)$ instead of growing linearly in $L$.
2. **Relational / zonotope coupling for correlated kinks (`S5`):** Keep shared generator symbols across units within a single visit (like `TGR-CREAL-INTERPRETER-01`'s coupled $d(u)$ rule) before collapsing to $\ell_2$ norms, recovering `S5` while preserving zero-trust exact verification.
3. **Sub-circuit / Cyborg-style neural boundary:** Before attempting full-transformer bounds, apply outward-rounded dyadic `M3` only to small extracted/calibrated recurrent cores (e.g., `d = 8..24` Cyborg interfaces) with independently measured/certified kernel rounding $\eta_k$ (`THIN-MATMUL-01`), keeping real `3B` LLM correctness explicitly out of scope.
