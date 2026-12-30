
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
D=X.shape[-1]
rng=np.random.default_rng(5); dimperm=rng.permutation(D)
Xs=X[...,dimperm]
roots_list=sorted(set(R.tolist())); perm2=rng.permutation(len(roots_list)); cut=int(0.7*len(roots_list))
tr_roots=set(roots_list[i] for i in perm2[:cut])
tr=np.array([i for i,r in enumerate(R) if r in tr_roots]); te=np.array([i for i,r in enumerate(R) if r not in tr_roots])
class TinySSE(nn.Module):
    def __init__(s,D=32,H=32,C=5):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
def train_eval(Xa,te_idx):
    model=TinySSE(C=C).to(d); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xa[tr]).to(d); yt=torch.tensor(Y[tr]).to(d)
    for ep in range(100):
        opt.zero_grad(); out=model(Xt); loss=lf(out,yt); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out=model(torch.tensor(Xa[te_idx]).to(d)); pred=out.argmax(-1).cpu().numpy(); prob=out.softmax(-1).cpu().numpy()
    acc=float((pred==Y[te_idx]).mean())
    au=float(roc_auc_score(Y[te_idx],prob,multi_class="ovr",average="macro"))
    return acc,au,pred
a1,u1,p1=train_eval(X,te)
a2,u2,p2=train_eval(Xs,te)
agree=float((p1==p2).mean())
res={"orig_acc":round(a1,4),"orig_auroc":round(u1,4),"dimshuf_acc":round(a2,4),"dimshuf_auroc":round(u2,4),"pred_agreement":round(agree,4),"gate":bool(agree>0.9 and abs(a1-a2)<0.05)}
print(json.dumps(res,indent=1),flush=True)
json.dump(res, open("/c/Users/patri/dimshuf_canon_result.json","w"), indent=1)
print("DONE",flush=True)
