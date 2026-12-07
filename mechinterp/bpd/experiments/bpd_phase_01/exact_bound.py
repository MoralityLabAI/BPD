"""Exact-rational upper certificate for continuous uniform polynomial domains.
The floating solver proposes gamma; this verifier uses only rational arithmetic.
"""
from fractions import Fraction as F
from pathlib import Path
import json, math, hashlib
HERE=Path(__file__).resolve().parent

def moment(lo,hi,k):
    return (hi**(k+1)-lo**(k+1))/((k+1)*(hi-lo))

def gram(t,m,degree):
    ij=[(i,j) for i in range(degree+1) for j in range(degree+1-i)]
    return [[moment(*t,i+k)*moment(*m,j+l) for k,l in ij] for i,j in ij]

def positive_pivots(M):
    # Symmetric elimination, exact Schur complements; all positive pivots iff SPD.
    M=[r[:] for r in M]; piv=[]
    for k in range(len(M)):
        p=M[k][k]; piv.append(p)
        if p<=0:return False,piv
        for i in range(k+1,len(M)):
            for j in range(k+1,len(M)):
                M[i][j]-=M[i][k]*M[k][j]/p
    return True,piv

def verify(p,q,d,gamma):
    p,q=tuple(map(lambda x:F(str(x)),p)),tuple(map(lambda x:F(str(x)),q)); q_scaled=tuple((2*x-sum(p))/(p[1]-p[0]) for x in q)
    B=gram((F(-1),F(1)),(F(-1),F(1)),d); A=gram(q_scaled,(F(-1),F(1)),d)
    candidate=math.ceil(gamma*(1+1e-7)); ok,piv=positive_pivots([[candidate*b-a for a,b in zip(ar,br)] for ar,br in zip(A,B)])
    return {'P':[str(x) for x in p],'Q':[str(x) for x in q],'degree':d,'numeric_gamma':gamma,'integer_upper':candidate,'strictly_positive_definite':ok,'rational_pivots':[str(x) for x in piv]}

def main():
    c=json.loads((HERE/'protocol.json').read_text()); r=json.loads((HERE/'receipts.json').read_text()); g=r['physical'][0]['models'][0]['certificate']['gamma']; rows=[verify(c['P'],c['Q'],c['degree'],g)]
    for a in r['distance']:
        if a['name']=='polynomial':
            p=[F(str(a['gap'])),F(str(a['gap']))+F(str(c['source_width']))];rows.append(verify(p,c['Q'],c['degree'],a['gamma']))
    result={'method':'exact rational LDL / Schur complement; uniform continuous rectangles, monomial Gram in source-normalized coordinates','protocol_sha256':hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),'all_pass':all(a['strictly_positive_definite'] for a in rows),'rows':rows}; (HERE/'exact_certificates.json').write_text(json.dumps(result,indent=2)+'\n'); print([(r['P'],r['integer_upper'],r['strictly_positive_definite']) for r in rows]); return 0 if result['all_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
