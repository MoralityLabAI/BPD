# BPD-CausalAtlas-01: cross-visit causal geometry

Development instrument, based on main 97c6495. No new training, no GPU, no
pretrained weight download, no prior sealed split or confirmation release.
The existing INK-BPD-06 component flow instrument computes signed local
reader sensitivities from captured writes. This atlas instead perturbs
one actual shared BPD component at selected native invocations and reads
a fixed downstream vector after full continuation. It uses the existing
BPDModel.intervene(..., mode="add_alpha") interface in target mode.

## What it measures

For W_k = U[k,:]^T V[:,k]^T, choose a physical parameter direction
E_k=W_k/||W_k||_F. Let J_r be the signed central derivative of a fixed
readout at visit r in these directions. Compute per component:

* Signed per-visit effects and pair Gram entries <J_rk,J_sk>/D.
* Local energy sum_r ||J_rk||^2/D, total energy ||sum_r J_rk||^2/D,
  signed cross energy = total minus local, full/local ratio in [0,T].
  Ratio below one means net first-order cancellation; near T means coherent
  accumulation. Low local energy gives undefined ratio, not dark fiber.
* The independent all-visit derivative tests the chain rule sum;
  compare both full and half dose to expose finite difference instability.
* Finite plus/minus shifts and even residuals at both doses. A tangent
  null may still have a finite effect, so retain nonlinear outcomes.
* Separate named readout blocks (e.g. early/final logits or boundary state).
  Do not pool heterogeneous readout units or average signed responses
  across examples before forming each root's Gram.

Component rank-one directions need not be orthogonal. Their normalized
physical Frobenius Gram G has entries (v_i dot v_j)(u_i dot u_j)
after normalization; no dense component matrix allocation. Whiten only
the retained eigenspace of G (relative rank threshold 1e-8). For each
local/full/cross/independently-tied matrix diagonalize in this physical
basis; report eigenvalues and coefficient vectors. Dropped directions
and residual sensitivity are explicit. A numerical pass is a local
diagnostic, not evidence of a semantic mechanism. Low precision may
make the finite derivative unresolved. Inverse rescaling of factor pairs
preserves physical directions; arbitrary refactorization may change
the selected span and component identities. No cross-checkpoint matching
without separately registered subspace alignment.

## Run on a frozen checkpoint

Use your already-loaded BPDModel wrapping a local checkpoint with frozen
learned factors. No loader or checkpoint acquisition is implied.
For existing LoopedChaseBPDAdapter, construct the adapter with the wrapped
target model and use looped_chase_readouts(adapter,batch,T).

```python
from mechinterp.bpd.experiments.causal_atlas01.native import collect, looped_chase_readouts
from mechinterp.bpd.experiments.causal_atlas01.atlas import write_receipt

run = looped_chase_readouts(adapter, batch, T)
receipt = collect(bpd, module_name, component_ids, T, run,
                  identity=identity, dose=.01)
write_receipt("atlas_root.json", receipt)
```

identity requires root_id, example_id, checkpoint_sha256, factor_sha256,
module_name, visit_ids (ordered explicit IDs), step_kind (depth/sequence_time),
readout_definition and capture_source. The caller supplies and must verify
hashes and execution semantics; the collector verifies module invocation
counts/order, not upstream physical layer mapping. Callback must run
deterministically from scratch on the same input, no reused KV cache,
return fixed ordered readout blocks, and must not reset wrapper state.
Run one independent root at a time. The collector resets and owns wrapper
counters, rejects active masks and verifies exact clean replay/zero-alpha
parity. It computes delivered output L2 and RMS against the target linear
at the same input, including dtype casts; this costs an extra linear
evaluation per captured visit. Parameter dose is equal per active visit
but cumulative activation dose varies, so no finite equal-dose causal
mechanism comparison is certified. Default caps 32 components, 64 visits,
8192 total readout scalars. Cost = 3+4*C*(T+1) full forwards. Start with
C=2..4, T=2..4 and narrow fixed contrast readouts.

Native Inkling/Nanbeige transfer requires an actual accessible checkpoint
and a source-verified wrapped shared module, correct visit mapping, and
deterministic full continuation callback. Inkling message_input boundary
hooks and local reader ledger are separate interventions and cannot be
substituted for shared-weight perturbations. Nanbeige ARG-03 protected
data stays sealed. No remote activation API assumption. This PR does not
implement model-specific loaders or claim real checkpoint execution.

## Engineering qualification

```sh
python -m unittest mechinterp.bpd.experiments.causal_atlas01.test_atlas -v
python -m mechinterp.bpd.experiments.causal_atlas01.test_atlas --out /tmp/atlas-fixture.json
```

Constructed BPDModel execution with two visits: W=I reinforces,
W=-I with forcing restores the intermediate input and cancels the final
first derivative. Early boundary stays sensitive. Both use explicit
weights, no fit, no task outcome. Tests include physical gauge,
redundant basis quotient, independent tied parity, numerical instability
and visit count. This is exact constructed behavior measured numerically,
not independent model roots or a mechanistic benchmark.

For a scientific pilot follow BPD AGENTS.md and EvalMath: prospectively
define observable causal repair/corruption outcomes, independently trained
model roots, matched physical displacement controls (not only equal
coefficient dose), frozen readout family and scientific floor. Run
pinned EvalMath strict preflight on fresh independent development effects
and matched shams. Existing cohorts remain sealed. Do not choose
spectral modes on the same evaluation roots and claim confirmation.
