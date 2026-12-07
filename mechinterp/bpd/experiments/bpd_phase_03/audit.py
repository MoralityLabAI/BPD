"""Replay frozen predictions, split IDs, dose and paired bootstrap summaries."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('phase03',HERE/'run.py');m3=importlib.util.module_from_spec(spec);spec.loader.exec_module(m3)
import json, numpy as np, torch
R=json.loads((HERE/'receipts.json').read_text());assert R['protocol_sha256']==m3.sha(HERE/'protocol.json')
for seed in m3.C['seeds']:
    model,ck=m3.read_checkpoint(seed);f,d,r=m3.split(seed);a=np.load(HERE/f'trace_{seed}.npz');goal=r['goal'].numpy();assert np.array_equal(a['ids'],r['ids']);assert np.array_equal(a['fit_ids'],f['ids']);assert np.array_equal(a['dev_ids'],d['ids']);assert np.array_equal(a['goal'],goal);assert np.array_equal(a['graph'],r['a']);assert np.array_equal(a['start'],r['start']);
    clean=m3.infer(model,r)[3][:,-1];assert np.array_equal(clean,a['clean_pred']);assert np.array_equal(clean,goal)
    for row in (x for x in R['results'] if x['seed']==seed):
        assert row['checkpoint_sha256']==ck;tag=str(row['noise_fraction']).replace('.','p');n=a[tag+'_noise'];assert np.allclose(np.linalg.norm(n,axis=1),row['noise_l2'],rtol=1e-6)
        base=m3.infer(model,r,edit=torch.tensor(n))[3][:,-1];assert np.array_equal(base,a[tag+'_baseline']);assert int((base==goal).sum())==row['baseline']
        for kind,summary in [('edits',row['edits']),('clean_safety',row['clean_safety'])]:
            for k,v in summary.items():
                key=tag+('_edit_' if kind=='edits' else '_clean_edit_')+k;e=a[key];assert np.allclose(np.linalg.norm(e,axis=1),row['noise_l2'] if k=='oracle_undo' else row['dose'],rtol=1e-6)
                b=base if kind=='edits' else clean;pred=m3.infer(model,r,edit=torch.tensor(n+e if kind=='edits' else e))[3][:,-1];pkey=tag+('_pred_' if kind=='edits' else '_clean_pred_')+k;assert np.array_equal(pred,a[pkey]);assert m3.effect(b==goal,pred==goal)==v
        fd=a[tag+'_grad_fd'];lin=a[tag+'_grad_linear'];actual=a[tag+'_margin_actual'];pred=a[tag+'_margin_linear'];assert np.isclose(np.linalg.norm(fd-lin)/max(np.linalg.norm(lin),1e-12),row['dev_gradient_central_relative_rmse']);assert np.isclose(np.linalg.norm(actual-pred)/max(np.linalg.norm(pred),1e-12),row['dev_full_step_relative_remainder']);assert np.mean(np.sign(actual)==np.sign(pred))==row['dev_full_step_sign_agreement'];print('PASS',seed,row['noise_fraction'],'prediction replay, roots, matched doses, derivative diagnostic arithmetic')
assert m3.aggregate(R['results'])==R['summary'];print('PASS root-cluster bootstrap and advancement gates')
