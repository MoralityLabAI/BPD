"""Exact-algebra subset cost identity; numerical tests on synthetic matrices.

Separate from registered KCCL-09 outcomes; no policy retuning or replay selection.
"""
import itertools,json,math
from pathlib import Path
import torch


def direct(B,C,keep):
    T=B@C; A=B[:,keep]
    return float((T-A@(torch.linalg.pinv(A,rtol=1e-10)@T)).square().sum())


def gram_cost(G,C,keep):
    drop=[j for j in range(G.shape[0]) if j not in keep]; s=list(keep)
    S=G[drop][:,drop]-G[drop][:,s]@torch.linalg.pinv(G[s][:,s],rtol=1e-12)@G[s][:,drop]
    c=C[drop]
    return float((c*(S@c)).sum())


def precision_cost(P,C,keep):
    drop=[j for j in range(P.shape[0]) if j not in keep]; c=C[drop]
    return float((c*torch.linalg.solve(P[drop][:,drop],c)).sum())


def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    g=torch.Generator().manual_seed(2900901); max_gram=0.;max_precision=0.;checks=0
    for case in range(128):
        B=torch.randn(144,8,dtype=torch.float64,generator=g)
        if case>=64: B[:,7]=B[:,0]+.5*B[:,1]
        C=torch.randn(8,16,dtype=torch.float64,generator=g)
        C=C/(B@C).norm(dim=0,keepdim=True).clamp_min(1e-12)/math.sqrt(16)
        G=B.T@B; P=torch.linalg.inv(G) if case<64 else None
        for ids in itertools.combinations(range(8),6):
            exact=direct(B,C,ids); v=gram_cost(G,C,ids); err=abs(v-exact); max_gram=max(max_gram,err); assert err<1e-9; checks+=1
            if P is not None:
                err=abs(precision_cost(P,C,ids)-exact);max_precision=max(max_precision,err);assert err<1e-9;checks+=1
    result=dict(schema='KCCL-09/schur-identity-v1',full_rank_cases=64,dependent_cases=64,masks_per_case=28,checks=checks,max_gram_error=max_gram,max_precision_error=max_precision,verdict='PASS',scope='synthetic float64 tests; no new experiment arm or timing claim')
    Path('schur_receipt.json').write_text(json.dumps(result,indent=2)+'\n'); print(result)
if __name__=='__main__': main()
