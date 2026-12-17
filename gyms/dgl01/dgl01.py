"""DGL-01. CPU-only finite-field derived-gluing counterfactual gym."""
import argparse, json, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
P = 7

def rref(A):
    A = np.array(A, dtype=np.int64, copy=True) % P
    m, n = A.shape; piv = []; r = 0
    for c in range(n):
        cand = np.flatnonzero(A[r:, c])
        if not len(cand): continue
        j = r + int(cand[0]); A[[r,j]] = A[[j,r]]
        A[r] = A[r] * pow(int(A[r,c]), -1, P) % P
        for i in range(m):
            if i != r and A[i,c]: A[i] = (A[i] - A[i,c]*A[r]) % P
        piv.append(c); r += 1
        if r == m: break
    return A, piv

def rank(A): return len(rref(A)[1])

def null(A):
    R, piv = rref(A); n = A.shape[1]
    free = [j for j in range(n) if j not in piv]
    X = np.zeros((n, len(free)), dtype=np.int64)
    for k,j in enumerate(free):
        X[j,k] = 1
        for i,c in enumerate(piv): X[c,k] = -R[i,j] % P
    return X

def solve(A,B):
    n = A.shape[1]; C, piv = rref(np.column_stack((A,B)))
    if any(i >= n for i in piv): raise ValueError('inconsistent')
    X = np.zeros((n,B.shape[1]), dtype=np.int64)
    for j,c in enumerate(piv): X[c] = C[j,n:]
    assert np.array_equal(A@X%P,B%P)
    return X

def inv(A): return solve(A,np.eye(A.shape[0],dtype=np.int64))

def scramble(rng,n):
    S = np.eye(n,dtype=np.int64)
    for _ in range(5*n):
        if n == 1: break
        a,b = rng.choice(n,2,replace=False)
        S[a] = (S[a] + int(rng.integers(1,P))*S[b]) % P
    return S

def jordan(lam,n):
    J = lam*np.eye(n,dtype=np.int64)
    for i in range(n-1): J[i,i+1] = 1
    return J%P

def blocks(*J):
    n=sum(x.shape[0] for x in J); A=np.zeros((n,n),dtype=np.int64); i=0
    for x in J:
        k=x.shape[0]; A[i:i+k,i:i+k]=x; i+=k
    return A

def conj(S,A): return S@A@inv(S)%P

def random_U(rng,n,k):
    while True:
        U=rng.integers(0,P,size=(n,k),dtype=np.int64)
        if rank(U)==k:return U

def diff(A,B):
    return (np.kron(A,np.eye(B.shape[0],dtype=np.int64))-np.kron(np.eye(A.shape[0],dtype=np.int64),B))%P

def predicted_dim(Ablocks,Bblocks):
    return sum(min(a,b) for l,a in Ablocks for m,b in Bblocks if l==m)

def cert(A,B,U,expected_dim):
    D=diff(A,B); n,k=U.shape
    rD=rank(D); rU=rank(U); s=rank(np.column_stack((D,U)))-rD
    assert rU==k and n-rD==expected_dim
    Q=null(D.T).T; V=Q@U%P
    assert np.all(Q@D%P==0) and rank(Q)==n-rD and rank(V)==s
    L=null(V); W=solve(D,U@L%P)
    assert rank(L)==k-s and np.all((D@W-U@L)%P==0)
    piv=rref(V)[1]; assert len(piv)==s
    # Left inverse of the surviving selected features in the quotient.
    H=solve(V[:,piv].T,np.eye(s,dtype=np.int64)).T
    assert np.array_equal(H@V[:,piv]%P,np.eye(s,dtype=np.int64))
    # Cone in degrees -1,0 has differential [D U].
    cone_hminus1=n+k-rank(np.column_stack((D,U)))
    assert cone_hminus1==expected_dim+k-s
    return dict(n=n,k=k,rank_D=rD,h0=expected_dim,hminus1=expected_dim,
                survived=s,erased=k-s,cone_hminus1=cone_hminus1,
                all_survive=s==k,any_survives=s>0,
                A=A.tolist(),B=B.tolist(),U=U.tolist(),
                certificate=dict(Q=Q.tolist(),loss_coeffs=L.tolist(),boundary_preimages=W.tolist(),
                                 survivor_indices=piv,dual=H.tolist()))

def make_pair(family,i,split):
    rng=np.random.default_rng(271828+100000*['shift','same_spectrum','same_rank'].index(family)+i)
    lam=int(rng.integers(0,P)); mu=(lam+int(rng.integers(1,P)))%P
    # Distinct size regimes. No neural fitting is performed by this script.
    if split=='train': a,b=int(rng.integers(1,4)),int(rng.integers(2,4))
    elif split=='dev': a,b=int(rng.integers(1,4)),int(rng.integers(4,5))
    else: a,b=int(rng.integers(2,5)),int(rng.integers(5,7))
    if family=='shift':
        SA,SB=scramble(rng,a),scramble(rng,b)
        A=conj(SA,jordan(lam,a)); B0=conj(SB,jordan(lam,b)); B1=conj(SB,jordan(mu,b))
        U=random_U(rng,a*b,int(rng.integers(1,min(a,b)+1)))
        specs=([(lam,a)],[(lam,b)],[(mu,b)])
    elif family=='same_spectrum':
        A=lam*np.eye(a,dtype=np.int64); SB=scramble(rng,b)
        B0=lam*np.eye(b,dtype=np.int64); B1=conj(SB,jordan(lam,b))
        U=random_U(rng,a*b,min(a*b,a+2))
        specs=([(lam,1)]*a,[(lam,1)]*b,[(lam,b)])
    else:
        # Same abstract module types and identical D rank. Only alignment changes.
        r=max(1,b//2); b=2*r; A=lam*np.eye(a,dtype=np.int64)
        J=blocks(*[jordan(lam,2) for _ in range(r)])
        S=scramble(rng,b); perm=np.eye(b,dtype=np.int64)[:,[j^1 for j in range(b)]]
        B0=conj(S@perm%P,J); B1=conj(S,J)
        U=np.kron(np.eye(a,dtype=np.int64),S[:,::2])%P
        # Scramble the feature basis without changing its span.
        U=U@scramble(rng,U.shape[1])%P
        specs=([(lam,1)]*a,[(lam,2)]*r,[(lam,2)]*r)
    Ablocks,B0blocks,B1blocks=specs
    out=[]
    for arm,B,Bblocks in [(0,B0,B0blocks),(1,B1,B1blocks)]:
        d=cert(A,B,U,predicted_dim(Ablocks,Bblocks))
        d.update(root=f'{family}-{i:04}',family=family,split=split,arm=arm,
                 jordan_A=Ablocks,jordan_B=Bblocks)
        out.append(d)
    assert out[0]['U']==out[1]['U'] and out[0]['A']==out[1]['A']
    if family=='same_rank': assert out[0]['survived']==out[0]['k'] and out[1]['survived']==0 and out[0]['rank_D']==out[1]['rank_D']
    return out

def independent_verify(row):
    A,B,U=(np.array(row[k],dtype=np.int64) for k in ('A','B','U'))
    D=diff(A,B); c=row['certificate']; n,k=U.shape; s=row['survived']; q=row['h0']
    Q=np.array(c['Q'],dtype=np.int64).reshape(q,n)
    L=np.array(c['loss_coeffs'],dtype=np.int64).reshape(k,k-s)
    W=np.array(c['boundary_preimages'],dtype=np.int64).reshape(n,k-s)
    H=np.array(c['dual'],dtype=np.int64).reshape(s,q)
    # Soundness without computing ranks of D or [D U]: lower bound from dual,
    # upper bound from independent killed linear combinations.
    assert rank(U)==k and rank(L)==k-s
    assert np.all(Q@D%P==0) and np.all((D@W-U@L)%P==0)
    assert np.array_equal(H@Q@U[:,c['survivor_indices']]%P,np.eye(s,dtype=np.int64))
    return True

def run(out,roots):
    out.mkdir(parents=True,exist_ok=True); stats=defaultdict(Counter); pairs=[]
    with (out/'cases.jsonl').open('w') as f:
        for family in ('shift','same_spectrum','same_rank'):
            for i in range(roots):
                split='train' if i<roots//2 else 'dev' if i<3*roots//4 else 'confirm'
                pair=make_pair(family,i,split)
                for row in pair:
                    assert independent_verify(row)
                    f.write(json.dumps(row,separators=(',',':'))+'\n')
                x,y=pair
                for key in (family,'all',f'{family}/{split}',split):
                    st=stats[key]; st['pairs']+=1; st['arms']+=2
                    st['verified']+=2
                    st['different_rank']+=int(x['survived']!=y['survived'])
                    st['different_full_survival']+=int(x['all_survive']!=y['all_survive'])
                    for j,row in enumerate(pair):
                        st[f'arm{j}_k']+=row['k']; st[f'arm{j}_survived']+=row['survived']
                        st[f'arm{j}_any']+=int(row['any_survives']); st[f'arm{j}_all']+=int(row['all_survive'])
                        st['injective_but_cone_nonzero']+=int(row['all_survive'] and row['cone_hminus1']>0)
    summary={}
    for key,st in stats.items():
        d=dict(st); d['seam_blind_exact_rank_upper_bound']=1-st['different_rank']/st['arms']
        d['seam_blind_all_survive_upper_bound']=1-st['different_full_survival']/st['arms']
        summary[key]=d
    payload=dict(field=P,roots_per_family=roots,stats=summary,cases_sha256=hashlib.sha256((out/'cases.jsonl').read_bytes()).hexdigest())
    (out/'results.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('all','shift','same_spectrum','same_rank','confirm')},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--roots',type=int,default=256); ap.add_argument('--out',type=Path,default=Path('receipts')); a=ap.parse_args()
    if a.roots<4 or a.roots%4:ap.error('roots must be a positive multiple of 4')
    run(a.out,a.roots)
