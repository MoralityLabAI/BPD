"""Freeze an exploratory Dory-feature component experiment before capture."""
from pathlib import Path
import hashlib,json

root=Path(__file__).resolve().parent.parent
out=root/'outputs/fdn07-dory-component-20261208'; out.mkdir(parents=True,exist_ok=True)
roles=[('initial_zero','initial bit is zero'),('initial_one','initial bit is one'),
       ('identity','operation I keeps the bit unchanged'),('flip','operation X flips the bit'),
       ('reset_zero','operation Z sets the bit to zero'),('reset_one','operation O sets the bit to one')]
cases=[]
for key,meaning in roles:
    prompt=f'In a one-bit state machine, this token has the following role: {meaning}. Identify the role briefly.'
    rendered=f'<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>\nANSWER:'
    cases.append({'id':key,'rendered':rendered,'options':['A','B']})
cases.append({**cases[0],'id':'repeat-initial_zero'})
requests=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in cases)
(out/'requests.jsonl').write_text(requests,encoding='utf8',newline='\n')
plan='''# FDN-07 with a frozen Dory feature component: exploratory protocol

This is a separate architecture from the registered CPU FDN-07 experiment. The 4 GiB RTX 3050 runs six fixed semantic-role prompts through the existing pinned Q4 Dory runtime with four layers offloaded; a repeated prompt checks native repeatability. No generated answer is used. Freeze the six final l_out-95 activation vectors and project 2560 to 32 dimensions with a seed-71203 fixed random orthonormal matrix. Center the six role vectors and scale to unit aggregate RMS; the six roles are the entire fixed unary vocabulary, not independent model roots. No learned projection or test labels are used in fitting it.

Give the native TRM a frozen role feature added to its token embedding at every input step, with coefficient 0.25 before its existing sqrt(32) scale. Assign each of six role features to the model's randomly assigned symbol ID using the true role mapping. Thus the component receives privileged, explicitly supplied role semantics and is not an end-to-end language-to-action system. Compare a Dory-feature arm against a matched seed-71204 random six-by-32 role embedding, centered and scaled the same way, with exactly the same role identities and coefficient. This control has the same role lookup and dimensionality but no language-model features. The original TRM without the extra feature is a third arm. All three receive equal 128 teacher, 32 ordinary-policy and 32 privileged-optimizer update budgets per model root. Use unchanged FDN-07 policy/measurement code and CPU for TRM training; the GPU is used only for the Dory feature capture.

Smoke seed 1261399 uses the unchanged reduced budgets (8,2,2) in all three arms. After smoke, use four exploratory fresh model/symbol seeds 1261301..1261304, disjoint from FDN-07 development and smoke seeds. Within each arm retain all 12 FDN-07 interventions and all 20 continuations, their scores, reset and geometry certificates, and full receipts. Report all arms without selecting by privileged results, per-root outcomes, six-way and full-signature metrics, as well as teacher performance. One random-feature control, four roots, one algebra and six shared role descriptions cannot distinguish a general Dory benefit from prompt-specific features, injected side information, architecture effects, or chance. GPU and CPU floating-point activations may differ; this is a Q4-runtime exploratory model component, not a BF16 claim, confirmation, causal attribution to an internal Dory mechanism, or original FDN-07 primary result. No new two-bit algebra, remote inference, model download or protected cohort.

The registered CPU results are not modified or reselected based on this follow-up. A future calibrated comparison would need independent model roots, multiple matched random controls and prompt paraphrases, predeclared outcomes, and separate sham calibration.
'''
(out/'PLAN.md').write_text(plan,encoding='utf8',newline='\n')
spec={'scope':'exploratory architecture modification','model_sha256':'7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab','registered_source_commit':'26f5f54e3442e0a6c56a1814b81ca9060a5b62b4','requests_sha256':hashlib.sha256(requests.encode()).hexdigest(),'gpu_layers':4,'loops':2,'projection_seed':71203,'control_seed':71204,'feature_scale':0.25,'smoke_seed':1261399,'development_seeds':[1261301,1261302,1261303,1261304]}
(out/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8',newline='\n')
print(json.dumps({'directory':str(out),'requests':len(cases),'requests_sha256':spec['requests_sha256']}))
