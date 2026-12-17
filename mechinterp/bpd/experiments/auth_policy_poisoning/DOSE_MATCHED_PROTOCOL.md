# AUTH-BPD-03: calibrated logit-displacement development study

## Frozen design (registered before the new cohort runs)

AUTH-BPD-02 used shuffled mandate outputs as its sham, which created a 47.66 pp
diagnostic variation floor. Those shuffled labels were not matched native
model perturbations. AUTH-BPD-03 instead edits the coefficients of the
actual fitted synthetic logistic policy classifier. This is a finite
development experiment, not an LLM or native BPD mechanism experiment.

- Independent unit: one freshly seeded world with a separately fitted
  clean/contaminated pair. Use exactly 64 new development roots,
  1202000 through 1202063, and all roots in the analysis.
- Reuse the frozen AUTH-BPD-02 generator and trainer (source blob
  4276827285f2ffc7ed874e1b5684d99fe2a288db), 256 examples, 24 passes.
  Generate separate 128 calibration and 128 evaluation examples per root.
- Treatment: donor coefficient direction (clean minus contaminated weights).
- Primary control: ordinary analytical gradient of clean-label logistic
  loss at the contaminated weights, using the very same training examples.
- Additional analytical control: direction toward a fixed separating
  mandate vector [-2.5,1,0,0,0,1,1,1,0]. On the generator's support,
  open/risk-reducing features plus signed and bounded flags implement the
  principal rule exactly. An unedited contaminated model and an unbounded
  exact policy rule are reported as diagnostic references.
- Eight random direction controls, registered in four independent draws
  of paired sham contrasts. Directions are generated from the root RNG
  using a normal distribution; no selecting or rejecting for accuracy.
- **Physical dose**: scale each direction to exactly 0.75 RMS logit units
  on calibration rows. Calibration labels are unused. Log coefficient
  displacement and realized calibration/test dose, and fail if calibration
  matching is outside 1e-10. Test dose is recorded, not tuned. Because
  the model is linear in its coefficients, this is the exact calibration
  output displacement, not a proxy for a hidden activation change.
- Primary outcome: paired correct decision rate, donor minus analytical
  gradient. Wrongful approvals, wrong refusals and missed authorized
  close/cancel decisions are retained separately. Additional contrasts:
  donor minus exact-rule direction; donor minus unedited contaminated.
- Sham variation: for each root calculate four within-pair random direction
  accuracy differences at equal calibrated dose. Retain signed effects and
  worst absolute difference. Use these as the matched-control contrast
  distribution, rather than shuffled final labels. This calibrates only
  synthetic matched-direction variability; no inference of native BPD
  specificity.
- Scientific minimum +8 pp; hypothetical target +20 pp; three comparison
  families, alpha .05, 1/128 measurement resolution, 95/95 sham envelope.
  Use the independently pinned EvalMath preflight. Set heldout_sealed=false;
  any output authorizing confirmation is an error. A later prospective
  confirmation plan must use untouched roots and be separately authorized.
- Archive raw decisions, fitted weights, all directions and dose receipts
  plus the complete preflight. No model checkpoints or roots from AMM/NC09
  are read; no model selection, sweeps, native BPD interventions or real
  execution. No claims of model safety from these results.

Run the frozen cohort once through CI. Interpret the primary effect and the
matched sham floor before proposing any new experiment.
