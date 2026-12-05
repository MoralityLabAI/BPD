# BPD-SAE causal atlas (v1)

Additive feature on SWL01. One physical linear module, repeated invocations,
one token position per prompt, one shared SAE dictionary. A module-output SAE
must be trained at that exact output; the old SWL01 layer-input captures are
not interchangeable. No automatic checkpoint downloads.

## The graph

For actual BPD v1 factors V[in,C], U[C,out], a clean input x at invocation t,
component c writes w_c=(x V[:,c]) U[c,:]. The weight residual and bias stay in
the clean reference. Check h = W_target x + bias against the captured output.
For the shared TopK encoder E, measure E(h-w_c)-E(h), with full re-encoding:
TopK selection can switch features. These edges are finite local calculations,
not estimates of a native future computation. The optional semantic probe
scores its own decoded change; a true behavioral effect requires a new forward.

The native panel applies an invocation-scoped additive output write for BPD
removal or residual-preserving SAE feature removal, compares equal-dose random
and zero-write controls, and measures actual changes at later visits and the
full output head. This is distinct from BPD's pass-mean ablation, sphere
rescaling, and persistent shared-weight edits. Those need separate adapters.
Store the exact delta after dtype conversion; the panel checks its norm and
vector deviation, pre-edit parity, hook count and sham full-head parity.

## Quick integration with a running local BPD RAM gym

Import from the SWL01 package root. Keep the existing model loaded; provide
a deterministic forward closure returning **all** final-position logits as a
one-dimensional tensor, resetting native state each call. The token position
must match the actual tokenizer sequence. The module must be in eval target
mode with no other interventions or hooks that change its output.

    from gym.atlas_native import snapshot_bpd, capture_once, save_capture
    bank, digest = snapshot_bpd(actual_tied_component_linear)
    traces = [capture_once(actual_tied_component_linear, forward_for_prompt,
                           actual_token_position, [0,1,2])]
    # Repeat per public case; build a rows list in matching order.
    # Each row contains case_id, root_id, split, prompt_sha256, token_ids_sha256.
    save_capture("runs/atlas-fit", identity, rows, traces, bank)

Identity fields: model_id, checkpoint_sha256, factor_source_sha256,
adapter_source_sha256, tokenizer_sha256, module_path, physical_layer (int),
hook ("linear_output"), visits (zero-based calls of this module),
evidence_class ("local_native_source_attested" or "fixture"). Digests must
be computed from real source/checkpoint bytes by the model owner. The capture
stores a separate factor-array digest. It does not independently attest the
caller's checkpoint or full-head identity. Default RAM allowances: 256 MiB
factor snapshots, 512 MiB uncompressed archive. Restrict the capture bank to
a small module and a bounded case roster. Float32 export of native tensors
and finite local re-encoding are explicit approximations.

## Fit and plot

Use the same SWL01 evaluator target NPZ format as analyze.py. The primary
semantic coordinate is p_A_xor_C. Choose a short component roster and an
invocation using only development knowledge. The common SAE and visit-specific
semantic probes are fitted on training rows. Select the first feature by
root-balanced correlation on training/calibration; freeze before evaluation.

    python -m gym.atlas fit --capture runs/atlas-fit/manifest.json --targets runs/bank/evaluator/train_calibration_targets.npz --components 0,1,2,3 --visit 1 --features 64 --k 4 --steps 100 --dose 0.1 --out runs/atlas-frozen
    python -m gym.atlas evaluate --capture runs/atlas-eval/manifest.json --targets runs/bank/evaluator/evaluation_targets.npz --frozen runs/atlas-frozen --out runs/atlas-evaluated
    python -m gym.atlas plot runs/atlas-evaluated runs/atlas.png

Output arrays [visit,component,feature] include signed and absolute finite
code changes; [visit,component] write L2; [visit,component,target] decoded
semantic changes; [visit,target] semantic RMSE. Root-balanced aggregation.
Same feature ID is shared across invocations of this one module. Comparing
different physical modules requires an independently qualified alignment.
Frozen identity, root, prompt and token disjointness checks reject reuse.

## Native causal panel

Use load_frozen() from gym.atlas to recover the registered visit, feature and
dose. Use one preregistered component (e.g. first component in the frozen
roster), and a separately registered development case. Call:

    from gym.atlas import load_frozen
    from gym.atlas_native import panel, save_panel
    f, sae = load_frozen("runs/atlas-frozen")
    report, traces = panel(module, forward, position, f["identity"]["visits"],
        bank, sae, edit_visit=f["source_visit"], component=f["components"][0],
        feature=f["selected_feature"], dose=f["dose"], seed=f["seed"])
    save_panel("runs/atlas-panel-001", report, traces, case_id=case_id,
        root_id=root_id, frozen_sha256=frozen_json_digest, identity=identity)

The callback and caller must verify the actual identity and case custody;
panel is a low-level native helper, not the tournament admission gate.
Five forwards per eligible panel: clean, BPD, SAE, random, sham. A
zero-support panel retains the admission failure and clean capture. The
panel arrays carry actual later-state and feature changes and full-vocabulary
probability deltas. Native panel failure/exception receipts must be preserved
by the external RAM gym supervisor. No task utility or secret-ending claim
from a first-response-token distribution. Add verified complete continuations
and frozen semantic interventions before a behavioral claim.

## Evidence scope and next gates

Source-only tests use explicit fixtures including a real PyTorch repeated
linear hook, with no pretrained Inkling execution. No native model scores
or scientific winner. Existing SWL01 NDIF route remains unchanged; remote
activation-only data cannot create a checkpoint parameter map. v2/v2b/v2c
must supply compatible native write bases and their own evidence contracts.

EvalMath skill blob c1c60a502e0e512b77387056da4e1036c68b09dc read before
design. Proposed primary future task contrast: root-level donor-specific
gain in verified correct decisions versus physically matched control,
minimum effect +0.05 probability/accuracy units, dose frozen in development.
One checkpoint gives within-checkpoint evidence. Calibration of matched
nonzero-sham variation and comparison multiplicity, power and independent
confirmation registration remain pending. The zero-write sham checks
engineering parity only; random control is not a calibrated null envelope.
All existing historical protected cohorts remain sealed.

### Registered panel wrapper

Prefer `gym.atlas_native.run_registered_panel(module, forward, position, token_ids, public_prompt, observed_identity, capture_manifest, frozen_dir, case_id, out)` over the low-level panel. It checks the frozen model/site identity against an actual V/U snapshot, root and observable custody, public prompt/token hashes and the saved clean input/output at every captured call before executing edits. The registered source invocation, first roster component, selected SAE feature and dose come from the frozen manifest. It exports native-state semantic-probe changes for every visit, alongside the feature and full-head changes. Failure receipts retain the attempt. This uses a source-attested callback; full task continuation, independent checkpoint replay and measured EvalMath power are still required.

The NumPy-only SWL01 workflow skips the optional Torch tests; dedicated atlas CI requires CPU PyTorch and includes the original TiedComponentLinear factor snapshot fixture. The working-array allowance is a conservative pilot estimate, not a measured process RSS cap. Continue using the RAM gym supervisor's actual resource limit.
