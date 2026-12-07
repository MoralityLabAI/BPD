# LT-07M: coupled-state visit tangent atlas

Engineering only, motivated by LT-07J/K's null correct-cell results and
LT-07D's locally near-linear final-visit response. The adapter is fixed;
there is no fitting, intervention selection or behavioral claim.

Use the exact TRM L/H schedule and cache only the clean prefix before a
pulse. For a shared edit D, write G(alpha_0,...,alpha_20) for the terminal
coupled state with separate per-visit scale variables. At zero, the
persistent directional derivative is the sum of the single-visit partial
derivatives. Finite-radius secants need not add. The archive records both
H and L, independent scalar JVPs (math SDPA), centered secants at 0.1
and 0.5, actual local delivery, digit-head rowspace fractions, and the
Gram matrix/cancellation/participation rank of visit responses. The
readout projection on L is descriptive; only H feeds the digit head.
A scalar direction across visits does not estimate full TinyLoRA
coordinate rank or global nonlinear manifold curvature.

CI uses the repository TRM architecture at width 24 with random weights,
three H cycles and six L cycles (21 shared projection visits), a fixed
untrained rank-two edit and one synthetic token sequence. No checkpoint
download. The exact first-order identity is an engineering check, not
a new independent benchmark. Record finite-radius errors descriptively.

Native: use the previously exposed LT-07K root 761202 and the committed
final-visit fitted adapter, without choosing on new outcomes. The chosen
root was already scored; it is not independent confirmation. Run each
of pulse_00 through pulse_20 and persistent in separate supervised
processes. Example (from repository root):

```
python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/pulse_00.resource.json python -m Manifold.gym.looptrace07_native.visit_atlas --checkpoint PATH_TO_STEP_21700 --root-receipt Manifold/gym/looptrace07_native/lt07k_development/761202/receipt.json --arm pulse_00 --out OUT
python -m Manifold.gym.looptrace07_native.atlas_replay --atlas OUT --out OUT/summary.json
```

The local supervisor has the historical 25-second and sampled 6-GiB RSS
limits. If JVP cannot fit, preserve failures and use separate secants-only
runs (flag --secants-only, separate output folder) for a finite-radius
diagnostic. Do not mix scopes or claim JVP validation from secants-only
results. The reducer verifies source, delta, checkpoint, root, backend,
clean terminal hash and array hashes; it reports incomplete runs and
does not impute missing arms. All 22 arms are required for full tangent
closure. A finite-difference error is only reported against a resolved
nonzero JVP. One exposed root, one checkpoint and one adapter direction
give zero new independent units for EvalMath. Existing J/K verdicts
remain REDESIGN_OR_PILOT_ONLY. No sealed data or native GG-BPD factors
are used. Read EvalMath and obtain independent matched-effect development
data before any future behavior benchmark.
