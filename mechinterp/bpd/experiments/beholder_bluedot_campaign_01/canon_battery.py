
import json, base64, collections, numpy as np, torch
torch.manual_seed(0)
def load(path):
    recs=[json.loads(l) for l in open(path).read().splitlines()]
    roots=collections.defaultdict(list)
    for r in recs: roots[r['root']['root_id']].append(r)
    seqs=[]
    for rid,rs in roots.items():
        rs=sorted(rs,key=lambda r: r['visit']['visit_idx'])
        codes=[np.frombuffer(base64.b64decode(r['compressed_state']['code_b64']),dtype=np.float16).astype(np.float32) for r in rs]
        seqs.append(np.stack(codes))
    return np.stack(seqs)
Xnb=load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl")
Xink=load("C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD/mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/records.jsonl")
def spectral_stats(X):
    # per-visit-code degree-like stats invariant check under visit-order relabeling
    flat=X.reshape(-1,X.shape[-1])
    std=float(flat.std()); mean=float(np.abs(flat).mean())
    # permute visit order within each trajectory
    rng=np.random.default_rng(1)
    Xp=X.copy()
    for i in range(X.shape[0]):
        p=rng.permutation(X.shape[1]); Xp[i]=X[i][p]
    flatp=Xp.reshape(-1,Xp.shape[-1])
    stdp=float(flatp.std()); meanp=float(np.abs(flatp).mean())
    canon=abs(std-stdp)<1e-6*max(1.0,abs(std)) and abs(mean-meanp)<1e-6*max(1.0,abs(mean))
    # cosine-sim based learned-ish check: PCA component signs under visit perm
    from numpy.linalg import svd
    u,s,vt=svd(flat-flat.mean(0), full_matrices=False)
    u2,s2,vt2=svd(flatp-flatp.mean(0), full_matrices=False)
    signflip=float(np.abs(np.abs((vt[0]*vt2[0]).sum())-1.0))
    return {"std":std,"std_perm":stdp,"mean_abs":mean,"mean_abs_perm":meanp,"canonical":bool(canon),"pca_top_cosine_abs_gap":round(signflip,6)}
out={"nb43":spectral_stats(Xnb),"inky":spectral_stats(Xink)}
print(json.dumps(out,indent=1),flush=True)
json.dump(out, open("/c/Users/patri/canon_battery_result.json","w"), indent=1)
print("DONE",flush=True)
