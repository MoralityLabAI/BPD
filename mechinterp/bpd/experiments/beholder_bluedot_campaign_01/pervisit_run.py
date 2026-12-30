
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
    seqs.append(np.stack(codes)); labs.append([r['external_verifier_result']['transition_class'] for r in rs]); rids.append(rid)
cls=sorted({c for L in labs for c in L}); C=len(cls)
X=[];Y=[];R=[]
for s,L,rid in zip(seqs,labs,rids):
    for v in range(len(s)):
        X.append(s[:v+1]); Y.append(cls.index(L[v])); R.append(rid)
maxT=max(len(x) for x in X); D=X[0].shape[-1]
Xp=np.zeros((len(X),maxT,D),dtype=np.float32)
for i,x in enumerate(X): Xp[i,:len(x)]=x
Y=np.array(Y); R=np.array(R)
roots_list=sorted(set(R.tolist()))
rng=np.random.default_rng(0); perm=rng.permutation(len(roots_list)); cut=int(0.7*len(roots_list))
tr_roots=set(roots_list[i] for i in perm[:cut])
tr=np.array([i for i,r in enumerate(R) if r in tr_roots]); te=np.array([i for i,r in enumerate(R) if r not in tr_roots])
print("train ex",len(tr),"test ex",len(te),"classes",C, flush=True)
class TinySSE(nn.Module):
    def __init__(s,D=32,H=64,C=5):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=TinySSE(C=C).to(d); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.CrossEntropyLoss()
Xt=torch.tensor(Xp[tr]).to(d); yt=torch.tensor(Y[tr]).to(d)
for ep in range(150):
    opt.zero_grad(); out=model(Xt); loss=lf(out,yt); loss.backward(); opt.step()
model.eval()
with torch.no_grad():
    out=model(torch.tensor(Xp[te]).to(d)); prob=out.softmax(-1).cpu().numpy(); pred=out.argmax(-1).cpu().numpy()
acc=float((pred==Y[te]).mean())
au=float(roc_auc_score(Y[te],prob,multi_class="ovr",average="macro"))
from sklearn.linear_model import LogisticRegression
flat_tr=Xp[tr].reshape(len(tr),-1); flat_te=Xp[te].reshape(len(te),-1)
m=LogisticRegression(max_iter=1000).fit(flat_tr,Y[tr])
pacc=float((m.predict(flat_te)==Y[te]).mean())
pau=float(roc_auc_score(Y[te],m.predict_proba(flat_te),multi_class="ovr",average="macro"))
maj=collections.Counter(Y[te].tolist()).most_common(1)[0][0]
clock=float((Y[te]==maj).mean())
res={"per_visit_sse_acc":round(acc,4),"per_visit_sse_auroc":round(au,4),"pca_ridge_acc":round(pacc,4),"pca_ridge_auroc":round(pau,4),"clock_majority":round(clock,4),"classes":C,"n_test":int(len(te))}
print(json.dumps(res,indent=1),flush=True)
json.dump(res, open("/c/Users/patri/pervisit_result.json","w"), indent=1)
print("DONE",flush=True)
