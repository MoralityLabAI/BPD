"""Replay frozen checkpoint predictions and independently recompute archived readouts."""
import sys,os,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if len(sys.argv)==1:
 for d in [ROOT,ROOT/'budget_extension',ROOT/'routing_extension']:
  subprocess.run([sys.executable,__file__,str(d)],check=True)
 print('PASS: all nine checkpoints, all twelve stress seed-dose conditions')
 sys.exit()
os.chdir(sys.argv[1]);sys.path.insert(0,os.getcwd())
import numpy as np, torch
from scipy.linalg import cholesky,solve_triangular
from sklearn.metrics import roc_auc_score
from run import Loop,D,T

def near(a,b,atol=1e-6): assert np.allclose(a,b,rtol=1e-5,atol=atol), (a,b)
def truth(a,start):
 s=start.copy();out=[]
 for t in range(T):s=a[np.arange(len(a)),s];out.append(s.copy())
 return np.stack(out,axis=1)
def preds(model,g,s,e=None):
 with torch.no_grad():h,z=model(torch.tensor(g),torch.tensor(s),T,None if e is None else torch.tensor(e,dtype=torch.float32))
 return h.numpy(),z.numpy().argmax(-1)
def count(base,new,receipt):
 assert receipt['repair']==int((~base&new).sum());assert receipt['harm']==int((base&~new).sum());assert receipt['net']==int(new.sum()-base.sum());assert receipt['solved']==int(new.sum())
def root_check(a):
 ids=[hashlib.sha256(np.asarray([*g,s,z],dtype='<i8').tobytes()).hexdigest() for g,s,z in zip(a['graph'],a['start'],a['goal'])];assert np.array_equal(ids,a['ids']);sets=[set(a[k]) for k in ['ids','fit_ids','dev_ids']];assert all(not x&y for i,x in enumerate(sets) for y in sets[i+1:]);assert len(ids)==len(set(ids))
def gamma(x,q):
 B=x.T@x/len(x);A=q.T@q/len(q);L=cholesky(B,lower=True);U=solve_triangular(L,A,lower=True);M=solve_triangular(L,U.T,lower=True).T;return np.linalg.eigvalsh((M+M.T)/2)[-1]
R=json.loads(Path('receipts.json').read_text());assert R['protocol_sha256']==hashlib.sha256(Path('protocol.json').read_bytes()).hexdigest()
for r in R['results']:
 seed=r['seed'];m=Loop();m.load_state_dict(torch.load(f'checkpoint_{seed}.pt',weights_only=True,map_location='cpu'));m.eval();a=np.load(f'traces_{seed}.npz');root_check(a);goal=a['goal'];s=a['start'];g=a['graph'];bg=a['blocked_graph'];
 for blocked in [False,True]:
  tag='blocked_' if blocked else '';pre='blocked_' if blocked else 'test_';graph=bg if blocked else g;h,p=preds(m,graph,s);assert np.array_equal(p,a[pre+'pred']);near(h,a[pre+'h']);y=p==truth(graph,s);assert np.array_equal(y,a[pre+'y']);base=p[:,-1]==goal;assert base.sum()==r['blocked_terminal' if blocked else 'open_terminal']
  for k in ['high','low','random','shuffled']:
   e=a[tag+'edit_'+k];near(np.linalg.norm(e,axis=1),r['dose']);_,p2=preds(m,graph,s,e);assert np.array_equal(p2,a[tag+'pred_'+k]);count(base,p2[:,-1]==goal,r['blocked_edits' if blocked else 'edits'][k])
  if not blocked:
   near(y[:,:D].mean(),r['shallow_accuracy']);near(y[:,D:].mean(),r['deep_accuracy']);near(y.mean(0),r['local_accuracy_by_depth'])
   for k,v in r['risk_auc'].items():
    if v is not None:near(roc_auc_score(~base,a['score_'+k]),v)
 def feat(h):
  x=(h.reshape(-1,h.shape[-1]).astype(float)-a['mu'])@a['V'];return np.column_stack([np.ones(len(x)),x])
 x=feat(a['fit_h']);q=feat(a['dev_h'][:,D:]);cs=feat(a['test_h'][:,:D]);ct=feat(a['test_h'][:,D:]);near(gamma(x,q),r['checks'][0]['gamma']);near(gamma(cs,ct),r['checks'][1]['gamma']);near(np.mean((cs@a['beta']-a['test_y'][:,:D].reshape(-1))**2),r['probe']['source_mse']);near(np.mean((ct@a['beta']-a['test_y'][:,D:].reshape(-1))**2),r['probe']['target_mse']);print('PASS',Path.cwd().name,seed,'frozen predictions, graph labels, equal doses, edit counts, probe and empirical GEVP')
 if Path('stress/receipts.json').exists():
  SR=json.loads(Path('stress/receipts.json').read_text());assert SR['protocol_sha256']==hashlib.sha256(Path('stress/protocol.json').read_bytes()).hexdigest();b=np.load(f'stress/stress_{seed}.npz');root_check(b);assert not set(b['ids'])&set(a['ids']);g=b['graph'];s=b['start'];goal=b['goal'];_,p=preds(m,g,s);assert np.array_equal(p[:,-1],b['clean_pred']);assert (p[:,-1]==goal).all()
  for row in [v for v in SR['results'] if v['seed']==seed]:
   tag=str(row['noise_fraction']).replace('.','p');n=b[tag+'_noise'];near(np.linalg.norm(n,axis=1),row['noise_l2']);h,p=preds(m,g,s,n);assert np.array_equal(p[:,-1],b[tag+'_base_pred']);near(h[:,D-1],b[tag+'_observed_h4']);base=p[:,-1]==goal;assert base.sum()==row['corrupted_terminal'];assert row['gate']==bool(.1<=base.mean()<=.95)
   for k,v in row['edits'].items():
    e=b[tag+'_edit_'+k];near(np.linalg.norm(e,axis=1),row['noise_l2'] if k=='oracle_undo' else row['dose_l2']);_,p2=preds(m,g,s,n+e);assert np.array_equal(p2[:,-1],b[tag+'_pred_'+k]);count(base,p2[:,-1]==goal,v)
   for k,v in row['risk_auc'].items():
    if v is not None:near(roc_auc_score(~base,b[tag+'_score_'+k]),v)
   print('PASS stress',seed,row['noise_fraction'],'frozen predictions, edit counts, doses and AUC')
