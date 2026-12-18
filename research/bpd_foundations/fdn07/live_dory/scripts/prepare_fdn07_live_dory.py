"""Freeze an engineering-only live Dory/TRM interface before running it."""
from pathlib import Path
import json

root=Path(__file__).resolve().parent.parent
out=root/'outputs/fdn07-live-dory-20261208';out.mkdir(parents=True,exist_ok=True)
spec={'scope':'one-root live-inference engineering pilot, not confirmation','source_commit':'7a31c3282511e1c1d62a4efe829398ab17d640ea',
      'model_sha256':'7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab',
      'seed':1261501,'prefixes':[[0,1,1],[1,0,0]],'starts':[0,1],
      'words':[[0],[1],[0,0],[0,1],[1,0],[1,1]],'projection_seed':71301,'random_seed':71302,
      'residual_input_norm_fraction':0.1,'gpu_layers':4,'loops':2,'native_optim_steps':[128,32,32]}
(out/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8',newline='\n')
plan='''# Live Dory inside an FDN-07-style model: engineering pilot

Use the existing Q4 Dory model, running live in its native runtime on the RTX 3050, as an external frozen module inside a composite TRM forward pass. For each continuation step, Dory receives the actual initial bit, operation history, an explicit instruction that the intermediate state was inverted, and the continuation so far. It is not given the resulting bit. It performs a fresh model forward; no earlier Dory activation is looked up or reused. Project its live l_out-95 state from 2560 to 32 dimensions using a fixed seed-71301 orthonormal random matrix, center across dimensions and normalize. Add it to the TRM input-token vector with a norm fixed to 10% of the unmodified input vector. The native TRM and Q4 Dory model are frozen during evaluation; no gradient passes through Dory.

Fit one fresh native TRM and its ordinary Maximin6 direction using unmodified FDN-07 seed 1261501 and its standard (128,32,32) budgets. The privileged diagnostic is run by the unchanged source but never used to choose the policy or evaluation cases. Freeze four evaluation contexts: initial bits 0 and 1 crossed with two length-three reversible histories IXX and XII. Edit the native state once using the training-fitted Maximin6 policy and evaluate all six reversible continuation words on the same edited state, one word at a time. There are only four correlated contexts in one model, not four independently trained roots.

Compare the same trained model, edited states, inputs and continuation words across: no component; live Dory with the true initial bit; live Dory with the initial bit swapped as a wrong-history control; and fixed-seed random directions at the same per-step input-residual norm. The random and wrong-history arms control dose but do not perfectly match semantic information. Dory sees an explicit textual task description and the fact that the state was inverted; this is privileged task information and not a learned or end-to-end differentiable interface. Do not use any result to change the registered FDN-07 decision or claim a causal mechanism, generalization to new algebras, BF16 equivalence, or production capability. Report all six-word outcomes, one-off correctness, runtime, Dory call count, repeatability and per-step residual checks; keep full raw responses and hashes on D:.

Exercise the external bridge in unit tests with a fake backend before GPU execution. Then make one repeated Dory request for repeatability and execute both live-Dory conditions at every step: 2*(2 single-step + 4 two-step words)*4 contexts = 80 live calls, plus one repeated request (81 total). The actual Dory Q4 weights are loaded once and stay resident in the native process; model forwards run per request. Record the GPU offload, timing, bounded residual dose and raw hashes. The two additional controls, tiny cohort, and outcome-informed task description make this a feasibility probe only. No pretrained downloads, remote inference, sealed data, additional two-bit algebra, or merge.
'''
(out/'PLAN.md').write_text(plan,encoding='utf8',newline='\n')
print(json.dumps({'path':str(out),'planned_live_calls':81,'contexts':4,'scored_endpoints_per_arm':24}))
