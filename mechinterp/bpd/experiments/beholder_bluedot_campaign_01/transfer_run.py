
import json, base64, collections, numpy as np, torch, torch.nn as nn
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
Xn,yn,clsn=load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl")
Xi,yi,clsi=load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/records.jsonl")
print("classes nb",clsn,"inky",clsi, flush=True)
common=[c for c in clsn if c in clsi]
print("common",common,flush=True)
# map labels to common index
def tocommon(y,cls,common):
    return np.array([common.index(cls[i]) for i in y])
yn2=tocommon(yn,clsn,common); yi2=tocommon(yi,clsi,common)
class TinySSE(nn.Module):
    def __init__(s,D=32,H=32,C=5):
        super().__init__(); s.emb=nn.Linear(D,H); s.rnn=nn.RNN(H,H,batch_first=True); s.head=nn.Linear(H,C)
    def forward(s,x):
        h,_=s.rnn(s.emb(x)); return s.head(h[:,-1])
d=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=TinySSE(C=len(common)).to(d); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lf=nn.CrossEntropyLoss()
Xt=torch.tensor(Xn).to(d); yt=torch.tensor(yn2).to(d)
for ep in range(100):
    opt.zero_grad(); out=model(Xt); loss=lf(out,yt); loss.backward(); opt.step()
model.eval()
with torch.no_grad(): pred=model(torch.tensor(Xi).to(d)).argmax(-1).cpu().numpy()
acc=(pred==yi2).mean()
maj=collections.Counter(yi2.tolist()).most_common(1)[0][0]
clock=float((yi2==maj).mean())
res={"transfer_nb43_to_inky_acc":round(float(acc),4),"inky_clock_majority":round(clock,4),"common_classes":common}
print(json.dumps(res),flush=True)
json.dump(res, open("/c/Users/patri/transfer_result.json","w"), indent=1)
print("DONE",flush=True)
