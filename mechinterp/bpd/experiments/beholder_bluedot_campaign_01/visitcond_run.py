
import json, base64, collections, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.manual_seed(0)
recs=[json.loads(l) for l in open("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl").read().splitlines()]
roots=collections.defaultdict(list)
for r in recs: roots[r['root']['root_id']].append(r)
seqs=[];labs=[];rids=[];vis=[]
for rid,rs in roots.items():
    rs=sorted(rs,key=lambda r: r['visit']['visit_idx'])
    codes=[np.frombuffer(base64.b64decode(r['compressed_state']['code_b64']),dtype=np.float16).astype(np.float32) for r in rs]
    seqs.append(np.stack(codes)); labs.append(rs[-1]['external_verifier_result']['transition_class']); rids.append(rid); vis.append([r['visit']['visit_idx'] for r in rs])
cls=sorted(set(labs)); C=len(cls)
X=np.stack(seqs); Y=np.array([cls.index(l) for l in labs]); R=np.array(rids)
V=np.array([v[-1] for v in vis])
roots_list=sorted(set(R.tolist())); rng=np.random.default_rng(0); perm=rng.permutation(len(roots_list)); cut=int(0.7*len(roots_list))
tr_roots=set(roots_list[i] for i in perm[:cut])
tr=np.array([i for i,r in enumerate(R) if r in tr_roots]); te=np.array([i for i,r in enumerate(R) if r not in tr_roots])
class PooledSSE(nn.Module):
    def __init__(s,D=32,H=32,C=5):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
class VisitCondSSE(nn.Module):
    def __init__(s,D=32,H=32,C=5,Vc=6):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H+6,C)
    def forward(s,x,v):
        h,_=s.rnn(s.emb(x)); return s.head(torch.cat([h[:,-1],v.float()],dim=-1))
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
def run(model,Xtr,Xte,vtr=None,vte=None):
    opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(X[tr]).to(d); yt=torch.tensor(Y[tr]).to(d)
    extra_tr = torch.tensor(vtr).to(d) if vtr is not None else None
    for ep in range(100):
        opt.zero_grad()
        out = model(Xt, extra_tr) if vtr is not None else model(Xt)
        loss=lf(out,yt); loss.backward(); opt.step()
    model.eval()
    extra_te = torch.tensor(vte).to(d) if vte is not None else None
    with torch.no_grad():
        out = model(torch.tensor(X[te]).to(d), extra_te) if vte is not None else model(torch.tensor(X[te]).to(d))
        prob=out.softmax(-1).cpu().numpy(); pred=out.argmax(-1).cpu().numpy()
    acc=float((pred==Y[te]).mean()); au=float(roc_auc_score(Y[te],prob,multi_class="ovr",average="macro"))
    return round(acc,4), round(au,4)
m1=PooledSSE(C=C).to(d)
a1,u1=run(m1,X[tr],X[te])
onehot=lambda v: np.eye(6)[v]
vtr=onehot(V[tr]); vte=onehot(V[te])
m2=VisitCondSSE(C=C).to(d)
a2,u2=run(m2,X[tr],X[te],torch.tensor(vtr,dtype=torch.float32),torch.tensor(vte,dtype=torch.float32))
res={"pooled_sse_acc":a1,"pooled_sse_auroc":u1,"visitcond_sse_acc":a2,"visitcond_sse_auroc":u2}
print(json.dumps(res,indent=1),flush=True)
json.dump(res, open("/c/Users/patri/visitcond_result.json","w"), indent=1)
print("DONE",flush=True)
