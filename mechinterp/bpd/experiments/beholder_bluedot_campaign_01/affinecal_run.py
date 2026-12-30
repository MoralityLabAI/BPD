
import json, base64, collections, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.manual_seed(0)
recs=[json.loads(l) for l in open("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl").read().splitlines()]
roots=collections.defaultdict(list)
for r in recs: roots[r['root']['root_id']].append(r)
seqs=[];labs=[];rids=[]
for rid,rs in roots.items():
    rs=sorted(rs,key=lambda r: r['visit']['visit_idx'])
    codes=[np.frombuffer(base64.b64decode(r['compressed_state']['code_b64']),dtype=np.float16).astype(np.float32) for r in rs]
    seqs.append(np.stack(codes)); labs.append(rs[-1]['external_verifier_result']['transition_class']); rids.append(rid)
cls=sorted(set(labs)); C=len(cls)
X=np.stack(seqs); Y=np.array([cls.index(l) for l in labs]); R=np.array(rids)
# per-visit affine calibration: z-score each visit slice using train stats
tr_mask=np.array([r in set(R[tr]) for r in R]) if False else None
roots_list=sorted(set(R.tolist())); rng=np.random.default_rng(0); perm=rng.permutation(len(roots_list)); cut=int(0.7*len(roots_list))
tr_roots=set(roots_list[i] for i in perm[:cut])
tr=np.array([i for i,r in enumerate(R) if r in tr_roots]); te=np.array([i for i,r in enumerate(R) if r not in tr_roots])
mu=X[tr].mean(axis=(0,1),keepdims=True); sd=X[tr].std(axis=(0,1),keepdims=True)+1e-6
Xn=(X-mu)/sd
class TinySSE(nn.Module):
    def __init__(s,D=32,H=32,C=5):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
def run(Xa):
    model=TinySSE(C=C).to(d); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xa[tr]).to(d); yt=torch.tensor(Y[tr]).to(d)
    for ep in range(100):
        opt.zero_grad(); out=model(Xt); loss=lf(out,yt); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out=model(torch.tensor(Xa[te]).to(d)); prob=out.softmax(-1).cpu().numpy(); pred=out.argmax(-1).cpu().numpy()
    acc=float((pred==Y[te]).mean()); au=float(roc_auc_score(Y[te],prob,multi_class="ovr",average="macro"))
    return round(acc,4), round(au,4)
a1,u1=run(X); a2,u2=run(Xn)
res={"raw_sse":(a1,u1),"pervisit_affine_sse":(a2,u2)}
print(json.dumps(res),flush=True)
json.dump(res, open("/c/Users/patri/affinecal_result.json","w"), indent=1)
print("DONE",flush=True)
