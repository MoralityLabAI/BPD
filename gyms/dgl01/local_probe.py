"""Evaluate exact local linear decoders and seam-equivalent paired features."""
import json
from pathlib import Path
import numpy as np
from dgl01 import P, solve, diff
base=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (base/'receipts/cases.jsonl').read_text().splitlines()]
rng=np.random.default_rng(20261205)
total=correct=erased_checks=0
for i in range(0,len(rows),2):
    a,b=rows[i:i+2]; assert a['root']==b['root'] and a['U']==b['U']
    U=np.array(a['U'],dtype=np.int64); n,k=U.shape
    local=solve(U.T,np.eye(k,dtype=np.int64)).T
    X=rng.integers(0,P,size=(k,16),dtype=np.int64)
    H=U@X%P
    for row in (a,b):
        decoded=local@H%P
        total+=X.shape[1]; correct+=int(np.count_nonzero(np.all(decoded==X,axis=0)))
        if row['erased']:
            c=row['certificate']; L=np.array(c['loss_coeffs']); W=np.array(c['boundary_preimages']); A=np.array(row['A']); B=np.array(row['B']); D=diff(A,B)
            # Each column of L is a nonzero change in feature coordinates with zero change in the quotient.
            assert np.array_equal(U@L%P,D@W%P); assert np.all(np.any(L!=0,axis=0)); erased_checks+=L.shape[1]
result={'paired_inputs':len(rows)//2*16,'arm_inputs':total,'decoded_exact':correct,'independent_erased_directions_verified':erased_checks,'probe':'exact finite-field linear left inverse; no fitting'}
(base/'receipts/local_probe.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
