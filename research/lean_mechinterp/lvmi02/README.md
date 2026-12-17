# LVMI02: Cross-Visit Causal State Transport and Exact Lean Replay

LVMI02 extends [LVMI01](../lvmi01/README.md) from two visits to a three-visit,
CPU-only causal test asking:

> When a subspace write stops working at another visit, did the relevant variable
> change coordinates, or did the write miss part of the state that drives the
> next update?

Original LVMI01 certificates under `research/lean_mechinterp/lvmi01/` remain
unchanged.

## Task, Oracle, and Non-Leakage Architecture

- **Finite oracle:** $\mathbb{Z}_4 = \{0, 1, 2, 3\}$ with 12 affine transitions
  $s_t = (a_t s_{t-1} + b_t) \bmod 4$, $a_t \in \{1, -1, 0\}$, $b_t \in \{0,1,2,3\}$.
- **Strictly disjoint continuation splits:**
  - Development reversible continuations: `ID` (identity), `INC` (reversible),
    `DEC` (inverse), `ADD2` (composition `INC ∘ INC`).
  - Development reset continuations: `RST0`, `RST2`.
  - Transport-fit continuations (used strictly on training roots `10..17` to fit
    and select the frozen rank-$\le 2$ linear transport map): `REF0`, `REF1`,
    `REF2`, `REF3`, `RST1`, `RST3`.
- **Online step-fed causal execution:** Four tokens of width `d_model = 8`,
  uniform `Q = K = 0` attention, residual ReLU MLP (`d_ff = 24`), 4-class linear
  readout on Token 3, unbounded integer floor division (`scale = 64`). Before
  each visit $t$, Token 2 is overwritten with `embed_op(op_t)`. Donor captures
  at Visit 1 and Visit 2 never see later suffix ops or answers (proven
  universally in `formal/CrossVisit.lean`), and the minimal causally upstream
  state bundle specified by the architecture is provably `(Token 0, Token 1, Token 3)`.

## Disjoint Seed Registry & Comparators

- **Calibration (`[0, 1]`):** Separate learning-rate selection per architecture
  at matched executed depth (`3`) and matched optimizer budget (`2,400` AdamW
  steps, cosine annealing, CPU float64 STE). See
  [AMENDMENT_PRE_DEV_CALIBRATION.md](AMENDMENT_PRE_DEV_CALIBRATION.md).
- **Transport-fit (`[10..17]`):** 8 independent roots per architecture used
  strictly to fit and select one frozen rank-$\le 2$ linear transport map
  $M \in \mathbb{R}^{24 \times 2}$ (exported as $M_{\text{int}} = \text{round}(64 M)$)
  on `TRANSPORT_FIT_OPS` only.
- **Development (`[101..112]`):** 12 independent paired roots per architecture:
  - Main 3-visit contrast: `tied` (524 params) vs separately tuned `untied`
    (1,500 params), both trained with clean loss + Visit-1 narrow-subspace
    (`Token 3 [0:2]`) IIT only (zero Visit-2 intervention supervision).
  - Clean-vs-intervention split comparator: `task_only` on the same 12 seeds.
  - Separate 2-visit extrapolation diagnostic: `tied_2visit` (524 params) trained
    at 2 visits and evaluated at both 2 and 3 inference visits (never mixed into
    the main 3-visit contrast).
- **Confirmation:** None created, opened, or authorized (`heldout_sealed = false`).

## Evidence Classes & Certification Scope

1. **Exact finite replay (Lean 4.19.0 kernel):** `formal/CrossVisit.lean` proves
   6 universal structural theorems (non-leakage at Visits 1 and 2, minimal
   upstream bundle `(Token 0, Token 1, Token 3)`, tied 3-visit unrolling, and
   exact squared-$L_2$ invariance under coordinate permutations) plus per-model
   certificates (`Certificate.lean`) on 34 exported integer models (all 12 tied +
   all 12 untied main dev models, 6 paired 2-visit extrapolation models certified
   at both 2 and 3 visits, and 4 paired `task_only` models) with zero `sorry`,
   zero `ofReduceBool`, and standard axioms `{propext, Classical.choice, Quot.sound}` only.
2. **Measured development causal study:** 48 counterfactual opposite-state pairs
   and 16 same-state pairs per independent root across all arms, 4 exact rank- and
   displacement-matched derangement shuffled-map shams, 2 exact displacement-matched
   random writes, 8 upstream-bundle component ablations, before-vs-after
   commutation audit, and float-to-integer transport bridge mismatch audit.
   Evaluated with vendored [EvalMath `preflight.py`](vendor/evalmath_preflight.py)
   (`641088594873f15eb01d3880449c56867b6d788a`) under `--report --strict`.
3. **Observational diagnostic (segregated):** LOO linear probes at Visits 1 and 2,
   explicitly segregated from causal claims.

## Reproduction

From the repository root, with pinned Lean 4.19.0 on `PATH` (or `LEAN=/path/to/lean`):

```bash
python -m unittest discover -s research/lean_mechinterp/lvmi02/tests -v
python research/lean_mechinterp/lvmi02/preflight.py \
  --summary research/lean_mechinterp/lvmi02/results/development_summary.json \
  --out /tmp/lvmi02-preflight
python research/lean_mechinterp/lvmi02/analyze.py \
  --results-dir research/lean_mechinterp/lvmi02/results
python research/lean_mechinterp/lvmi02/replay.py \
  --lean lean --jobs 4 --out /tmp/lvmi02-replay.json
```

To rerun the entire CPU-only training and evaluation pipeline from scratch into a
fresh directory:

```bash
CUDA_VISIBLE_DEVICES="" python research/lean_mechinterp/lvmi02/run_experiment.py \
  --results-dir /tmp/lvmi02-fresh --workers 8
```

See [RESULTS.md](RESULTS.md) for full outcomes, per-root tables, failed gates,
EvalMath `--report --strict` receipts, Lean verification counts, and the single
next experiment justified by the evidence.
