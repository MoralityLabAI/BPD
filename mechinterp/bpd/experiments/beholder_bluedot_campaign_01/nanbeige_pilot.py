
import json, base64, collections, numpy as np, torch, torch.nn as nn, time
torch.manual_seed(0)
def load(path):
    recs=[json.loads(l) for l in open(path).read().splitlines()]
    roots=collections.defaultdict(list)
    for r in recs:
        roots[r['root']['root_id']].append(r)
    seqs=[]; labels=[]; poss=[]
    for rid, rs in roots.items():
        rs=sorted(rs, key=lambda r: r['visit']['visit_idx'])
        codes=[np.frombuffer(base64.b64decode(r['compressed_state']['code_b64']), dtype=np.float16).astype(np.float32) for r in rs]
        seqs.append(np.stack(codes))
        lab=rs[-1]['external_verifier_result']['transition_class']
        labels.append(lab)
        poss.append([r['visit']['visit_idx'] for r in rs])
    cls=sorted(set(labels))
    y=np.array([cls.index(l) for l in labels])
    return np.stack(seqs), y, cls, poss
Xnb, ynb, cls, _ = load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl")
Xink, yink, _, _ = load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/records.jsonl")
print("nb43 roots", Xnb.shape, "classes", cls, collections.Counter(ynb.tolist()), flush=True)
print("inky roots", Xink.shape, collections.Counter(yink.tolist()), flush=True)
class TinySSE(nn.Module):
    def __init__(s, D=32,H=32):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,len(cls))
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
def run(Xtr,ytr,Xte,yte,device,epochs=100,lr=1e-3):
    model=TinySSE().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr); lossf=nn.CrossEntropyLoss()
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
# root-disjoint split 70/30 by root order seeded shuffle
rng=np.random.default_rng(0)
perm=rng.permutation(len(Xnb)); cut=int(0.7*len(Xnb))
tr,te=perm[:cut],perm[cut:]
res={}
for dev in ["cuda","cpu"]:
    d=torch.device(dev) if dev=="cuda" and torch.cuda.is_available() else torch.device("cpu")
    sec,loss,acc=run(Xnb[tr],ynb[tr],Xnb[te],ynb[te],d)
    sec2,loss2,acc2=0,0,0
    res[dev]={"train_seconds":sec,"train_loss":loss,"train_acc":acc,"test_seconds":sec2,"test_loss":loss2,"test_acc":acc2}
    print(dev, res[dev], flush=True)
# clock baseline: predict majority class / visit position only
maj=collections.Counter(ynb[te].tolist()).most_common(1)[0][0]
clock_acc=(ynb[te]==maj).mean()
res["clock_majority_test_acc"]=round(float(clock_acc),4)
print("clock baseline", res["clock_majority_test_acc"], flush=True)
json.dump({"device_results":res,"classes":cls,"nb43_shape":list(Xnb.shape),"inky_shape":list(Xink.shape),"note":"pilot existing shards only no new harvest; CAUSAL tier; root-disjoint split seed0"}, open("/c/Users/patri/nanbeige_pilot_result.json","w"), indent=1)
print("DONE", flush=True)
