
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
X,y,cls=load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/records.jsonl")
print("inky", X.shape, cls, collections.Counter(y.tolist()), flush=True)
class TinySSE(torch.nn.Module):
    def __init__(s,D=32,H=32,C=5):
        super().__init__(); s.emb=torch.nn.Linear(D,H); s.rnn=torch.nn.RNN(H,H,batch_first=True); s.head=torch.nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
def run(Xtr,ytr,Xte,yte,device,epochs=100,lr=1e-3,C=5):
    model=TinySSE(C=C).to(device); opt=torch.optim.Adam(model.parameters(),lr=lr); lossf=torch.nn.CrossEntropyLoss()
    Xt=torch.tensor(Xtr).to(device); yt=torch.tensor(ytr).to(device)
    t0=time.time()
    for ep in range(epochs):
        opt.zero_grad(); out=model(Xt); loss=lossf(out,yt); loss.backward(); opt.step()
    s=time.time()-t0
    model.eval()
    with torch.no_grad():
        out=model(torch.tensor(Xte).to(device)); pred=out.argmax(-1).cpu().numpy()
    acc=(pred==yte).mean()
    return round(s,2), round(float(loss.detach()),4), round(float(acc),4)
rng=np.random.default_rng(0); perm=rng.permutation(len(X)); cut=int(0.7*len(X)); tr,te=perm[:cut],perm[cut:]
res={}
for dev in ["cuda","cpu"]:
    d=torch.device(dev) if dev=="cuda" and torch.cuda.is_available() else torch.device("cpu")
    sec,loss,acc=run(X[tr],y[tr],X[te],y[te],d,C=len(cls))
    res[dev]={"seconds":sec,"train_loss":loss,"heldout_acc":acc}
    print("inky",dev,res[dev],flush=True)
maj=collections.Counter(y[te].tolist()).most_common(1)[0][0]
res["clock_majority_heldout"]=round(float((y[te]==maj).mean()),4)
res["classes"]=cls
json.dump(res, open("/c/Users/patri/inky_pilot_result.json","w"), indent=1)
print("DONE",flush=True)
