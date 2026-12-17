# CA-03: delayed observability with matched module-output displacement

CA-02 passed engineering replay on 8/8 roots but the mean spectral
cancellation-score advantage .02591 missed its .05 scientific floor,
and the worst observed sham .11627 exceeded the effect. Preserve that
negative development result. This new instrument addresses a distinct
question: can a source-fitted direction affect a later readout while
leaving the current full readout relatively insensitive?

## Physical intervention

At one verified invocation of a frozen native BPD linear, compute the
component-derived write w = sum_k c_k (x V_k) U_k / ||W_k||_F. Project
onto the tangent of the clean module output y, treating the complete
output per example as a vector. For calibration rotate through angle
s ||w_tan||/||y||; the signed derivative at zero is w_tan. Use .01 and
.005 calibration steps to assess convergence. No persistent parameter
change. This preserves the selected **module-output radius**, not the
downstream residual-stream radius. It is a state-space intervention
motivated by BPD components, not an actual tied parameter edit.

Build current and final centered full-logit Jacobians, normalized by
their own calibration RMS. Compute H_early, H_late. In the physical
Gram quotient maximize late energy relative to early energy plus
.05 times mean early eigenvalue as ridge. Require source late energy
>=10% mean physical late energy. Strong comparator: maximize late
energy alone at unit physical parameter norm. Early-quiet and five
random physical directions also retained. All selection source only.
Report source convergence, angle range and local energy gate; failure
blocks scientific interpretation, not root retention.

Evaluation: patch only first selected visit. For each example and sign
rotate tangent direction with angle +/-2 asin(.08/2). This delivers a
chord of .08 times clean module-output norm, keeping that norm fixed.
Require delivered fraction within max(.002,2% of fraction) and radius
ratio within .005 after dtype cast; count every failed case, never
substitute a random direction. Degenerate directions give zero edit.
All arms must satisfy matching for causal comparison. Verify exact
unhooked/zero-hook parity and identical pre-edit source radii.

For each visit define relative centered-logit RMS shift divided by
calibration centered-logit RMS, mapped to [0,1) as r/(1+r). Primary
score is (1 + final response - current response)/2, averaged across
both signs and examples. This captures a continuous delayed-visibility
contrast without a discontinuous outcome gate. Report its constituents,
probability TV, signed correct-label probability changes and all
recoveries/corruptions. This is a readout diagnostic; high score alone
does not establish hidden semantics or task repair. Primary paired
contrast delayed minus future-only. Random pair differences provide
two descriptive matched-dose sham contrasts per root; random controls
are not an exchangeability proof for the selected-mode hypothesis.

## CPU development protocol

Eight new LoopedChase roots (86040700..07) and separate smoke seed
86040790. Same six-node architecture, 400 training steps and disjoint
480/120/120 graph partitions as CA-02. Eight SVD rank-one directions
in shared attention output, not learned BPD semantic components.
One independently trained checkpoint/partition = one independent unit;
the finite graph universe is shared across roots. Source fidelity
thresholds .75/.60/.50 by hop. Keep low fits and all arms.
Scientific minimum .01 bounded-score units, target .02, resolution
1e-6, one primary. Eight roots cannot calibrate 95/95 sham tails.
Pinned EvalMath preflight blocks confirmation (no sealed cohort).
No GPU, external weights or APIs. No protected data. This is an
engineering development run only; register new physical task outcome
and power before larger scientific studies.

## Reuse with an already loaded native checkpoint

```python
from mechinterp.bpd.experiments.causal_atlas03.delayed import audit_delayed
receipt = audit_delayed(
    bpd, shared_module_name, component_ids, n_visits, source_visit,
    calibration_rollout, evaluation_rollout, evaluation_labels,
    identity=identity, seed=123)
```

Callbacks return full fixed-token logits [visits,batch,classes], with
all native continuation recomputed and no reused cache. Labels
[visits,batch] refer to fixed task labels; repeat a target if appropriate.
Identity requires root_id, checkpoint_sha256, factor_sha256,
calibration_id, evaluation_id, module_name, explicit ordered visit_ids,
step_kind and readout_definition. Caller verifies actual hashes,
model/version/physical execution mapping and split provenance. The
function owns wrapper call counters, rejects active interventions,
and removes hooks. Use a dedicated eval model. Batch-first dense sites
only; expert dispatch, changing token layouts and variable visits need
separate adapters. Component directions are computed in factor space,
without a dense parameter patch. Full logits are capped by default
at 2 million scalars per rollout; start with small batches and a
single physical module. Runtime/RAM for large models unmeasured.
For Inkling or Nanbeige, a verified local checkpoint, full visit logits,
native BPD factors and correct call mapping are prerequisites. The
existing Inkling message-boundary hook is a different physical
intervention. No pretrained access or integration claim.

```sh
python -m unittest mechinterp.bpd.experiments.causal_atlas03.test_delayed -v
python -m mechinterp.bpd.experiments.causal_atlas03.delayed --out /tmp/ca03
```
