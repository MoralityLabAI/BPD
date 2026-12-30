# NK-RIVER-01 SYNTH — analytical replication of the NoPE BOS-projection law alpha(i) = k/(k+i)

Calibration target, **bibliographic only**: Avitan, Nachum, Elazar & Goldberg, "Position Without
Positional Embeddings: A Directional Mechanism in NoPE Transformers", arXiv:2612.41896
(https://arxiv.org/abs/2612.41896), 2026-12-25. The paper is cited as the calibration target for
the BOS-projection law; **no model, checkpoint, dataset, or number is taken from it**. Nothing here
is cryptanalytic.

Script: `synth_bos_law.py` (CPU python3 + numpy, no GPU, deterministic seed 20261230).
Receipt: `receipts/synth_bos_law_receipt.json` (200 streams, maxpos 64).

## 1. The law

In a causal NoPE attention layer whose logit to the BOS token is `s_BOS` (constant across positions
by the mechanism) and whose every later token contributes `exp(c)` to the denominator (premise P3),
the attention share on BOS at position i (i later tokens in the prefix, BOS excluded) is

    alpha(i) = exp(s_BOS) / (exp(s_BOS) + i*exp(c)) = k / (k + i),   k = exp(s_BOS - c) > 0.

Derivation: softmax denominator `D_i = exp(s_BOS) + sum_{j=1..i} exp(c) = exp(s_BOS) + i*exp(c)`;
numerator `exp(s_BOS)`; divide through by `exp(c)`. Monotone decreasing in i, `alpha(0)=1`,
`alpha(i) ~ k/i` for large i. The law is a **pure position clock**: it depends only on the count i,
not on token content — which is exactly why it is the calibration target for separating clocks
from semantic progress.

## 2. Circuits

* **Circuit A (mechanism, exact logits)** instantiates premises P1-P4 by construction
  (layer-1 attention writes the BOS value direction into every prefix position; layer-1 MLP +
  succeeding LayerNorm; layer-2 logits realize constant `s_BOS` and uniform `c`).
* **Circuit B (random keys, negative control)** same architecture, random layer-2 keys: premises
  violated, law must fail.
* **Circuit C (rank-1 measured keys)** `k_j = k_unit * <b, h1_j>`: BOS keeps a distinct projection,
  later tokens contribute approximately uniformly (measured logits, not hand-set). Premises hold
  approximately, so the law should hold approximately.

Premise diagnostics measured per stream (median over streams): P1 layer-1 mean attention share on
BOS; P2 BOS-projection constancy across later tokens (CV) and BOS-vs-later gap; P3 per-token
denominator contribution CV; P4 readout-mixture readability; measured logit CVs.

## 3. Results

| circuit | k_hat median | MAE median | max abs err median | R2 median | R2 min |
|---|---|---|---|---|---|
| A mechanism exact | 4.481596 | 3.5e-06 | 5.2e-06 | 0.9999999996 | 0.9999999989 |
| B random keys (control) | 0.731 | 0.0451 | 0.3011 | 0.5609 | -1.2152 |
| C rank-1 measured | 0.9998 | 0.00446 | 0.0284 | 0.9935 | 0.8867 |

Exact `k = exp(s_BOS - c) = exp(2.0 - 0.5) = 4.4816890703380645`; circuit A recovers
`k_hat = 4.481596` (rel err 2e-5) with float-precision residuals. Circuit B violates the premises
(`logit_bos_cv` median 7.58, later-token logit CV 40.3, P3 contribution CV 1.10) and the law fails
(R2 min negative). Circuit C holds the premises approximately (P3 contribution CV 0.116) and the law
holds approximately (R2 median 0.9935, min 0.887).

**Negative finding (preserved):** the untrained synthetic layer-1 + MLP + LayerNorm does **not**
spontaneously satisfy premise P2 (BOS-projection CV across later tokens median 3.66-3.82 in all
three circuits; BOS-vs-later gap ~20x). P2 constancy is an emergent trained property per the
calibration target; in this synthetic replication the law is exact only when the layer-2 logits
realize P3/P4 by construction (A), approximate under rank-1 mechanism keys (C), and fails under
random keys (B). The law is premise-gated, not generic.

## 4. Calibration use

`alpha(i) = k/(k+i)` is the canonical positional clock: it decays with position regardless of
content. NK-RIVER-01 uses it as the calibration target for clock-matched pair tests: any
representation whose "progress" score tracks `k/(k+i)`-like decay without semantic outcome changes
is clock, not causal progress.
