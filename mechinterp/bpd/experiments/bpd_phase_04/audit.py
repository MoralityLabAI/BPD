"""Replay frozen causal outcomes and check archived root and dose accounting."""
import importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('phase04',HERE/'run.py');m4=importlib.util.module_from_spec(s);s.loader.exec_module(m4)
import numpy as np,torch
R=json.loads((HERE/'receipts.json').read_text());assert R['protocol_sha256']==m4.sha(HERE/'protocol.json')
for seed in m4.C['seeds']:
    path=m4.SRC/f'checkpoint_{seed}.pt';model=m4.Loop();model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));model.eval();f,d,r=m4.split(seed)
    with np.load(HERE/f'trace_{seed}.npz') as a:
        goal=r['goal'].numpy();assert np.array_equal(a['ids'],r['ids']);assert np.array_equal(a['fit_ids'],f['ids']);assert np.array_equal(a['dev_ids'],d['ids']);assert np.array_equal(a['goal'],goal);assert np.array_equal(a['graph'],r['a']);assert np.array_equal(a['start'],r['start'])
        clean=m4.infer(model,r)[3][:,-1];assert np.array_equal(clean,a['clean_pred']);assert np.array_equal(clean,goal)
        for row in [x for x in R['results'] if x['seed']==seed]:
            assert row['checkpoint_sha256']==m4.sha(path);t=str(row['noise_fraction']);n=a[t+'_noise'];dose=row['dose'];assert np.allclose(np.linalg.norm(n,axis=1),row['noise_l2'])
            base=m4.infer(model,r,edit=torch.tensor(n,dtype=torch.float32))[3][:,-1];assert np.array_equal(base,a[t+'_base']);assert (base==goal).sum()==row['baseline']
            for kind,record in [('edits',row['edits']),('clean_safety',row['clean_safety'])]:
                for k,v in record.items():
                    tag=t+('_' if kind=='edits' else '_clean_');e=a[tag+'edit_'+k];b=base if kind=='edits' else clean;norm=np.linalg.norm(e,axis=1)
                    if k=='gated':assert np.all(np.isclose(norm,0)|np.isclose(norm,dose))
                    else:assert np.allclose(norm,row['noise_l2'] if k=='undo' else dose)
                    p=m4.infer(model,r,edit=torch.tensor(n+e if kind=='edits' else e,dtype=torch.float32))[3][:,-1];assert np.array_equal(p,a[tag+'pred_'+k]);assert m4.effect(b==goal,p==goal)==v
            bank=np.stack([m4.infer(model,r,edit=torch.tensor(n+e,dtype=torch.float32))[3][:,-1] for e in a['bank']]);assert np.array_equal(bank,a[t+'_bank_pred']);assert np.array_equal((bank==goal).any(0),a[t+'_pred_bank_oracle']==goal)
            print('PASS',seed,t,'root splits, frozen predictions, dose, counts, bank oracle')
