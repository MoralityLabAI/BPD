
import json, base64, collections, numpy as np, torch, torch.nn as nn, time
torch.manual_seed(0)
def load(path):
    recs=[json.loads(l) for l in open(path).read().splitlines()]
    roots=collections.defaultdict(list)
    for r in recs: roots[r['root']['root_id']].append(r)
    seqs=[];labels=[]
    for rid,rs in roots.items():
        rs=sorted(rs,key=lambda r: r['visit']['visit_idx'])
        codes=[np.frombuffer(base64.b64decode(r['compressed_state']['code_b64']),dtype=np.float16).astype(np.float32) for r in rs]
        seqs.append(np.stack(codes))
        labels.append(rs[-1]['external_verifier_result']['transition_class'])
    cls=sorted(set(labels)); y=np.array([cls.index(l) for l in labels])
    return np.stack(seqs), y, cls
X,y,cls=load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl")
rng=np.random.default_rng(7)
perm=rng.permutation(X.shape[0]); cut=int(0.7*len(X)); tr,te=perm[:cut],perm[cut:]
# fixed visit permutation applied to all trajectories for the relabeled arm
vp=np.random.default_rng(3).permutation(X.shape[1])
Xr=X[:,vp,:]
class TinySSE(nn.Module):
    def __init__(s,D=32,H=32,C=5):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
def train_eval(Xtr,ytr,Xte,yte,device,epochs=100):
    model=TinySSE(C=len(cls)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xtr).to(device); yt=torch.tensor(ytr).to(device)
    for ep in range(epochs):
        opt.zero_grad(); out=model(Xt); loss=lf(out,yt); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): pred=model(torch.tensor(Xte).to(device)).argmax(-1).cpu().numpy()
    acc=(pred==yte).mean()
    return model, round(float(acc),4), pred
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
m1,a1,p1=train_eval(X[tr],y[tr],X[te],y[te],d)
m2,a2,p2=train_eval(Xr[tr],y[tr],Xr[te],y[te],d)
# agreement: relabeled model applied to relabeled test vs original model original test same labels
agree=float((p1==p2).mean())
res={"orig_heldout_acc":a1,"relabeled_heldout_acc":a2,"pred_agreement":agree,
     "canonical_learned": bool(agree>0.9 and abs(a1-a2)<0.05),
     "visit_perm":vp.tolist()}
print(json.dumps(res,indent=1),flush=True)
json.dump(res, open("/c/Users/patri/sse_canon_result.json","w"), indent=1)
print("DONE",flush=True)
