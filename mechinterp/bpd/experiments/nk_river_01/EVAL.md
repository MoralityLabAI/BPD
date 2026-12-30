# NK-RIVER-01 — Causal Cartography Evaluation (strand redo)

Branch `research/nk-river-01` (branch point `49b6bfd15e2154b70ea6a045ccee424a820428a1` = PR #461 head, ref `pr461`).
Scope: an evaluation that distinguishes **genuine semantic progress** across loop visits from the
**positional / loop-visit clock**, applied to the existing Nanbeige / Inky / Basil / Dory activation
banks in the local clone (read-only). CPU-only, existing data only, no GPU, no paid compute, sealed
reserves untouched (`sealed_reads = 0` in every receipt below), negative findings preserved, zero
cryptanalytic content. The NoPE paper (arXiv:2612.41896) is the **calibration target, bibliographic
only** — cited for the BOS-projection law `alpha(i) = k/(k+i)`; no model, checkpoint, dataset or
number is taken from it (see SYNTH.md).

## 1. The question

A recurrent/looped model emits a trajectory of visit states `h_0..h_{V-1}` per play. Apparent
"progress" across visits (margin growth, correctness flipping correct late, RMS growth) can be
genuine semantic progress or the **clock**: visit index, token position, per-visit activation RMS,
diffusion step (Basil dual clock). The eval asks, per bank:

* **T1 clock-matched separability** — same positions / same visits, different semantic outcomes:
  a causal representation must separate them; the clock cannot (matched by construction).
* **T2 clock purity** — equivalent outcomes at different positions/visits: a causal representation
  must not decode the clock among outcome-equivalent plays; the clock baseline decodes by
  construction.
* **Coherence (non-causal, reported separately)** — probe AUROC for terminal outcome. Reported as
  coherence-class evidence only; **never equate probe coherence with causality** (hard rule; labels
  come only from causal intervention receipts, LABELS.md).

## 2. Banks and strata (all read-only, unsealed splits only)

| Bank | activations | visits x dim | splits used | units |
|---|---|---|---|---|
| Nanbeige4.3-3B `nb43` | `H_6 (N,6,3072) fp16` | 6 x 3072 | train (fit roots 0..419) / dev | play = root x variant (orig/flip/rewrite/flip_rewrite) |
| Inkling-2-Mini `inky` | `H_6 (N,6,2304) fp16` | 6 x 2304 | train (fit roots 0..51) / dev | play = root x variant |
| Basil-1B BF16 `basil` | `prefill_last (N,6,2048) fp16` + dual-clock `diff_block_mean (N,6,6,2048)` | 6 x 2048 | cal_96 fit / dev_seen_72 / dev_unseen_72 | root = play |
| Dory 1.0-4B `dory` | `visits (N,4,2560) fp16` + `final` | 4 x 2560 | cal_12_quads fit / dev_seen / dev_unseen quads | play = probe |

Sealed reserves: the 13 protected tokens plus non-authorized `confirm_*`/`*_sealed*` paths are
blocked by `banks.SeedReserveGuard`; `nb43_full_confirm_confirm.npz` / `inky_ndif_full_confirm.npz`
are published holdout files but are **not read** by this eval (confirmation not authorized here).
Every bank file SHA-256 is verified against the published manifest in
`beholder_gln_qual_01/receipts/beholder_gln_qual_01_receipt.json` when present.

Outcome per play: nb43/inky signed gold margin per visit `s[:,v]` (`gt_label` orientation), terminal
correct `s[:,-1]>0`; basil `verification.correct` (terminal); dory decision error
`err = (logit_margin_yes_no > 0) != (gold_binding == 1)`.

## 3. Representations compared (all fitted strictly on train-fit roots, root-disjoint from eval)

Fitted in **per-visit standardized space** `x_std = (x - mu_v)/rms_v` (train-fit `mu_v`, `rms_v`), which
removes the activation-RMS clock before any family is computed; token position enters only through
the explicit clock baseline.

* `pca_visit` — visit-conditioned PCA: per-visit top-32 chart in standardized space, per-visit
  scores standardized, concatenated over visits.
* `bae_64b` — BAEForwardCodec recipe (BEHOLDER-HIVE-02 `audit_real_codec_causal_fidelity.py`):
  per-visit SVD of stacked `[sqrt(.55) Z_v; sqrt(.45) dZ_v]`, k=32 (64 B wire), codes standardized.
* `transport` — transport-aware: per-visit-pair Gaussian optimal-transport (Bures) map between visit
  score distributions in a shared 32-d chart; polar rotation (Procrustes) / contraction per pair;
  per-play features = OT displacement residual, rotation alignment, contraction stretch per
  visit-pair; global rotation/contraction **discontinuities** across consecutive visit-pairs are
  reported as bank invariants (independent of token position and activation RMS by construction:
  standardized space, visit-pair-local maps).
* `clock` — explicit clock baseline: per-visit RMS profile, visit index, pass index, token-position
  bucket where present.

Probes: ridge (lam=1) on trajectory codes; T1 uses visit-local probes on visit-v codes so pair
labels (per-visit receipt labels) align with the scored visit.

## 4. Paired trajectories (PAIRS.md, 239 pairs)

Type A same positions/visits, different outcomes (154 pairs); Type B equivalent outcomes,
different positions/visits (85 pairs). Constructed from existing receipts only; no new harvest.

## 5. Results (receipts/nk_river_01_eval_receipt.json, seed 20261230)

T1 win rate (fraction of clock-matched pairs where the probe ranks the outcome-correct member above
the incorrect one; 0.5 = chance):

| bank | n pairs | pca_visit | bae_64b | transport | clock |
|---|---|---|---|---|---|
| nb43 | 14 | 0.857 | **0.929** | 0.393 | 0.500 |
| inky | 15 | 0.867 | **0.933** | 0.633 | 0.333 |
| basil | 68 | 0.691 | 0.676 | **0.721** | 0.618 |
| dory | 57 | 0.500 | 0.447 | **0.605** | 0.395 |

T2 clock decode among outcome-equivalent plays (AUROC decoding high vs low token-position bucket;
distance from 0.5 = clock contamination; clock baseline decodes by construction):

| bank split | pca_visit | bae_64b | transport | clock |
|---|---|---|---|---|
| basil dev_seen | 0.641 | 0.615 | 0.719 | 1.000 |
| basil dev_unseen | 0.494 | **1.000** | **1.000** | 1.000 |
| dory dev_seen | 0.662 | 0.650 | 0.250 | 0.000 |
| dory dev_unseen | 0.491 | 0.582 | 0.309 | 0.000 |

Coherence AUROC (terminal outcome, dev plays; non-causal evidence class):

| bank | pca_visit | bae_64b | transport | clock |
|---|---|---|---|---|
| nb43 dev | 0.975 | 0.977 | 0.783 | 0.771 |
| inky dev | 0.823 | 0.804 | 0.742 | 0.732 |
| basil seen | 0.900 | 0.846 | 0.883 | 0.688 |
| basil unseen | 0.777 | 0.795 | **0.893** | 0.626 |
| dory seen | 0.724 | 0.602 | 0.440 | 0.581 |
| dory unseen | 0.448 | 0.504 | 0.367 | 0.586 |

Reading (see INVARIANTS.md for the invariant list and negative findings): BAE wins clock-matched
separability on the two centipede banks; transport wins basil/dory clock-matched separability but is
**clock-contaminated** on basil unseen OOD (T2 = 1.0) and anti-separable on dory unseen coherence;
the clock baseline already decodes outcomes at bank level (nb43 0.771, inky 0.732) — apparent
progress is partly clock; per-visit correctness jumps concentrate at the last visit (nb43 v5 0.804 vs
v0-v4 ~0.5), i.e. the semantic outcome is largely decided at the loop boundary, not spread across
visits.
