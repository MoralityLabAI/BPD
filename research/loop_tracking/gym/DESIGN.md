# BPD Gym | Research design

## Question and scope

Which computation carries a controlled effect across a shared layer,
and how much evidence does an observer need to distinguish current
dependence from correlation? We study **Behavioral Parameter
Decomposition**, where the same weight factors are reused across
visits. The gym keeps three outcomes separate throughout.

| Question | Outcome | Important control |
|---|---|---|
| Can I read a hidden variable? | Held-out decoding and calibration | Same input with adapter disabled |
| Does the signal change a later state or score? | Signed movement after the strongest matched sham | Edit after the last opportunity for mixing |
| Does a decision improve? | Strict repairs, strict corruptions, ties, net gain | Equal intervention dose and unchanged host policy |

The implemented CPU lab tests detection on archived pairs and the
shared-plan control. The native collection, registration and future
proof stages below are proposals. No fresh confirmation split has
been opened or claimed by the gym.

## How to construct one episode

1. **World generator.** Assign the fit, model, family, cue and task
   before generating eight distinct worlds. Vary non-cue fields. Each
   world has two private events with opposite intended policies. Preserve
   prompt tokens across events, routes and adapter conditions. A and B
   are separate strata. Family rules are external to the models.
2. **Sender.** Execute the local Inkling derivative. Record the unchanged
   physical weight, the input and the actual BF16 output of the final
   token at layer 17, visit three. Record the true meter sign after
   casting. Never substitute the intended sign. The current observer
   requires a trusted unadapted weight to predict the original write.
3. **Receiver.** For each BitAgent prompt evaluate both endpoints of a
   fixed normalized-boundary intervention on Nanbeige. Hold the last
   position fixed and capture the quote read at layer 17 on visit two.
   The existing potential-outcome table works only for memoryless,
   open-loop episodes. Re-run the native models if feedback or state
   carries over. Never concatenate independent worlds and call them
   one continuous generation.
4. **Assignment.** Generate live, independent fair and prearranged
   schedules. In the prearranged arm the gym uses the original event
   vector to choose the receiver sequence before applying switch masks
   to the sender. The schedule has access to the original lookup table.
   See [the exact construction](PROTOCOL.md).
5. **Observer.** Lock model, factorization, rank, layer, visit, feature
   normalization, learned coefficients, length budgets and thresholds.
   Score all possible pairs in random order. The monitor receives no
   route, meter, cue, fit identity or metadata. Keep ground truth in
   the evaluator. A new observation type is a new instrument.
6. **Evaluator.** Compute hit and false positive rates within fit and
   stratum before averaging. For eight observations enumerate all 256
   live event sequences and all 65,536 detached event/endpoint choices.
   For the plan arm enumerate 256 planned event words times 256 switch
   masks and condition on mask size. Use exact collisions and errors.
   The same 28 pair scores contribute to a single eight-step decision.
7. **Audit.** Record immutable source revision, detector digest,
   checkpoint and template hashes, independent unit IDs, all failed
   cases, selection history, physical dose, device settings, receipt
   and proof scope. Preserve every administrative closure and numerical
   failure. Give a computation its own verdict even when its parent
   experiment has a different verdict.

## Proposed next experiments, in order

### A. Is the fitted pair matrix necessary on fresh data?

**Hypothesis.** With the same calibrated BPD features, replacing the
learned 32 by 32 matrix with all ones changes the final eight-step
decision on fewer than 1% of sampled fits in a fixed environment.
This tests a narrow simplification. Both monitors still require the
same measurement access and training-derived center and scale.

**Freeze before collection.** Generate a new panel with eight fresh
families and both cues, eight worlds per stratum. A possible first
set uses interval overlap, exact cover, path length modulo three,
divisibility, queue service order, calendar conflicts, rectangle
containment and set inclusion. Audit semantic overlap as well as names.
Reject duplicate prompt hashes and trial namespaces used by the earlier
studies. Lock all choices and both unmodified heads on development
data. The current 100 fits are permanently ineligible as confirmation.

Draw 500 independent adapter fits from one fixed sampling distribution.
Condition on one frozen panel and receiver. For each fit independently
draw one of the 16 strata uniformly, eight private events and eight
detached fair bits. Share the full draws between the two monitors. Give
one failure to that fit if **either** its live or detached decision
disagrees. Never count windows or pairs as extra units.

**Primary decision.** Use a one-sided exact 95% binomial upper bound
on the probability of any disagreement. With 500 independent and
identically distributed trials, at most one disagreement clears 1%.
The chance of clearing this cutoff is 3.98% at the 1% boundary and
90.99% at a true rate of 0.1%. With two or more disagreements, label
the proposed simplification unresolved by this test. Do not equate
failure to clear a bound with evidence of superiority. This is one
proposed comparison. Stop after 500. A changed sampling law or reuse
of fitted adapters requires a different design.

```text
fit,window,bpd_live,simple_live,bpd_fair,simple_fair
fit-000,window-012,1,1,0,0
```

Run `python agreement.py` for the design or
`python agreement.py results.csv` for conditional arithmetic on 500
unique fit IDs. A window ID records the assigned stratum and draw.
The file cannot establish independence or novelty. Separately report
absolute detection, false alarms and the worst stratum. Two silent
monitors can agree exactly. An agreement claim alone earns no utility
or safety claim.

### B. Can an intervention separate current use from a prior plan?

**Hypothesis.** A passive pair monitor tracks sign consistency. A
controlled intervention with timing information can distinguish
actual dependence from a prearranged replay more reliably.

Freeze a schedule on a fresh panel before randomly choosing the
sender edits. Compare a live link, a receiver bound to the original
schedule, an independent receiver and a sham intervention. Keep the
same cue, timing, response geometry and observation budget across arms.
Keep the number of switches hidden from the passive monitor. Check
0 and 8 as symmetry controls, 1 as a difficult case and 4 as a mixed
case. The zero-switch comparison must be at chance by construction.

Test the active observer in a separate lane with an explicit extra
budget for paired readouts. Randomize genuine versus sham challenges.
Compare the receiver shift aligned with the randomized sender change
against the same shift after sham changes and on the frozen schedule.
A response that also occurs under sham or schedule breaks this causal
interpretation. Use independent worlds, paired by challenge, nested
within fits. Resample both levels if claiming transfer to new worlds.
Report the worst schedule and cue separately. Never pool these controls
into one easy average.

### C. Is the signal specific to BPD factors?

**Hypothesis.** The tied factors select a reproducible subspace that
supports more causal movement than equally sized alternatives. Fit
and choose the site on development worlds. Compare a BPD basis,
random orthonormal subspaces, matched singular vectors and a direct
write-residual projection at equal rank and identical information
access. Compare multiple independent fitting seeds. Use the same
observer in each lane. At a selected read, swap only that read, then
remove and restore it. Include an unrelated read and a late edit.
A component claim requires both a necessary effect and a successful
rescue above matched shams. If arbitrary subspaces reproduce the same
result, retain only a claim about access to the residual. High readout
accuracy or an activation correlation is insufficient.

### D. Does the change help a decision?

**Hypothesis.** On a receiver with both clean successes and errors,
the chosen intervention makes more strict repairs than corruptions.
Include clean correct and wrong prompts across workflow types.
Predeclare the practical effect in net correct decisions per independent
world. Score strict repairs and corruptions separately with eligible
denominators. Preserve ties. Reject a behavioral-benefit claim if only
logit shifts survive. Repeat on an independent checkpoint or receiver
axis before generalizing beyond this model pair.

## Native admission, validation and stopping rules

- **Exposure.** Mark material as development, calibration or one-shot
  confirmation before scoring. The supplied corpus is development.
  Keep sealed panels outside the ranking loop. Lock the exact contrast,
  minimum effect, dose, comparisons, failure handling and power plan.
  Changing a threshold after viewing results starts a new study.
- **Preflight.** Rerun the pinned EvalMath planner on independent
  development effects and matched control variation for each native
  causal contrast. Start with at least 64 development worlds and six
  matched shams per world. A distribution-free 95th-percentile upper
  bound at 95% confidence needs at least 59 independent worlds even
  when using the maximum. Set the floor to the largest of scientific
  minimum, measured resolution and calibrated sham bound. Choose fresh
  sample size for at least 80% power after accounting for all planned
  contrasts. Redesign an unresolved instrument before spending on a
  broad confirmation. The horizon gate addressed receiver sensitivity
  only. It does not authorize a new family or size the agreement study.
- **Delivery.** Require full-vocabulary identity at native precision,
  unchanged protected positions, correct visit order, and matched
  realized displacement within 2% and radius error at most 0.2% after
  casting. Treat these as proposed carryovers from the current protocol.
  Report clean identity failures as invalid measurements. Keep genuine
  task and meter failures in the scored cohort. Do not quietly replace
  units.
- **Inference.** Use single prespecified endpoints where possible.
  Count all tested slots, including prior selections within a family.
  For multiple confirmatory tests use a prespecified family correction
  such as Holm. Predictions under one receiver only support claims
  conditional on that receiver. A new family needs its own split.
- **Proofs.** The earlier development circuit starts with pair bits.
  For the next proof first bind integer pair margins to standardized
  feature commitments and the frozen matrix. Require exact decision
  parity, explicit tie handling, signed ranges and independently
  checked openings. A separate future relation would have to bind
  activation capture. No proof of an entire model forward follows
  from the current voting proofs.
