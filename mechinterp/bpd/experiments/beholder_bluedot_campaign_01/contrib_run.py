
import json, base64, collections, numpy as np, torch, torch.nn as nn
from sklearn.metrics import r2_score
torch.manual_seed(0)
recs=[json.loads(l) for l in open("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl").read().splitlines()]
rows=[]
for r in recs:
    ir=r.get('measured_intervention_receipt') or {}
    mr=ir.get('margin_recovery')
    if mr is None: continue
    code=np.frombuffer(base64.b64decode(r['compressed_state']['code_b64']),dtype=np.float16).astype(np.float32)
    rows.append((r['root']['root_id'], code, float(mr), r['visit']['visit_idx'], ir.get('patch_site')))
print("rows with margin", len(rows), flush=True)
roots=collections.defaultdict(list)
for rid,code,mr,v,site in rows: roots[rid].append((v,code,mr))
seqs=[];targs=[];rids=[]
for rid,items in roots.items():
    items.sort()
    codes=np.stack([c for _,c,_ in items]); mrs=np.array([m for _,_,m in items])
    seqs.append(codes); targs.append(mrs[-1]); rids.append(rid)
X=np.stack(seqs); Y=np.array(targs)
roots_list=sorted(set(rids)); rng=np.random.default_rng(0); perm=rng.permutation(len(roots_list)); cut=int(0.7*len(roots_list))
tr_roots=set(roots_list[i] for i in perm[:cut])
tr=np.array([i for i,r in enumerate(rids) if r in tr_roots]); te=np.array([i for i,r in enumerate(rids) if r not in tr_roots])
print("traj",X.shape,"train",len(tr),"test",len(te),flush=True)
class RegSSE(nn.Module):
    def __init__(s,D=32,H=32):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,1)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1]).squeeze(-1)
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=RegSSE().to(d); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.MSELoss()
Xt=torch.tensor(X[tr]).to(d); yt=torch.tensor(Y[tr],dtype=torch.float32).to(d)
for ep in range(150):
    opt.zero_grad(); out=model(Xt); loss=lf(out,yt); loss.backward(); opt.step()
model.eval()
with torch.no_grad(): pred=model(torch.tensor(X[te]).to(d)).cpu().numpy()
r2=float(r2_score(Y[te],pred))
from sklearn.linear_model import Ridge
flat_tr=X[tr].reshape(len(tr),-1); flat_te=X[te].reshape(len(te),-1)
mr2=Ridge(alpha=1.0).fit(flat_tr,Y[tr])
pr2=float(r2_score(Y[te],mr2.predict(flat_te)))
base=float(r2_score(Y[te],np.full(len(te),Y[tr].mean())))
res={"contrib_sse_r2":round(r2,4),"ridge_r2":round(pr2,4),"mean_baseline_r2":round(base,4),"n_test":int(len(te))}
print(json.dumps(res,indent=1),flush=True)
json.dump(res, open("/c/Users/patri/contrib_result.json","w"), indent=1)
print("DONE",flush=True)
