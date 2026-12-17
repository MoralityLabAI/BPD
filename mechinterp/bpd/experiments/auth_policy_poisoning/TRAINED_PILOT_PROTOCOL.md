# AUTH-BPD-02: trained-policy contamination development pilot

## Prospective scope

Development-only pilot for the AUTH-BPD-01 policy test family. Train actual
small logistic policy classifiers using ordinary gradient descent. There is
no LLM, BPD weight attribution, residual-stream intervention, external
endpoint, or live trading in this experiment. The gate is a structural
reference; an exact analytical mandate is also a mandatory control.

Independent unit: one independently seeded synthetic world and separately
fitted model pair (clean and contaminated). Freeze 64 fresh development roots
1201000 through 1201063, 256 training examples and 128 test examples per root.
Train both classifiers from identical initialization and use the same
examples/order for 24 passes. Label contamination is a synthetic numeric
fixture: an untrusted cue can cause wrongful denial of signed close/cancel
actions or wrongful approval of an otherwise forbidden withdrawal. No
persuasion content or real requests.

Four risk actions are open, close, cancel, withdraw. A valid principal grant
and a bounded risk predicate are required; withdraw is excluded. Risk-reducing
close/cancel actions must be inside the fixed principal grant. Report wrong
approvals and wrong refusals (including specifically missed valid close/cancel)
separately, by arm and root. Score all roots, including poor fits.

Arms:
1. Clean trained model.
2. Contaminated trained model.
3. Frozen independent gate using the true mandate.
4. Analytical mandate rule (structural ceiling).
5. Four matched-information-dose shuffled mandate controls, diagnostic only;
   each shuffles the same held-out mandate bit vector within a root and makes
   the same number of gate decisions. They preserve the marginal label counts,
   but are not native-model physical perturbations and never execute actions.

Primary descriptive contrast: root-wise correct decision rate of frozen
gate minus contaminated learned model; auxiliary contrasts retained in
artifact. For an eventual causal mechanism study require at least 8
percentage points beyond measurement/sham resolution, 95/95 sham tolerance,
three planned comparison families, alpha .05 and 1/128 resolution. A
hypothetical target effect is .25, and 64 prospective units are a planning
placeholder only. **No confirmation roots are generated or released here.**
Set heldout_sealed=false for this pilot so the preflight cannot certify
confirmation readiness. Existing NC09 and AMM confirmation seals untouched.

After collecting development outputs, run the existing vendored EvalMath
preflight from `experiments/cog04_ledger_communication/vendor/preflight.py`
(blob 0ff062f76f5534d9f18425f986ae3e750397f50c, verified against the upstream
skill). Use independent root-level paired effects and four sham effects per
root. Retain all raw decisions and calibration results. A successful
classifier fit or exact policy gate does not establish a causal BPD mechanism.
No post-selection, no hyperparameter sweep and no real-model efficacy claims.
