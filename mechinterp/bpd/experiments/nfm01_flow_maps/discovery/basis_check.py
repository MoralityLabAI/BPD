"""Post-result exploratory basis/precision diagnostic, original C data exposed."""
from pilot_c import *
from statistics import mean

def main():
    original=json.loads((P/'receipt.json').read_text());rows=[]
    for w in range(W):
        seed=261023000+100*w;O=torch.linalg.qr(draw((8,8),seed)).Q;anchors=draw((A,8),seed+1);_,V=geometry(O,anchors,0.)
        x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.)
        u=V[-1:].T.float();stash=d@u;row={'world':w}
        for name,B in [('svd',V[:7].T.float()),('aligned',O[:,1:].float())]:
            torch.manual_seed(seed+4);f=fit(Flow(),x@B,y@B,seed+7)
            with torch.no_grad():
                q=d@B;t=e@B;back=f(t,True)@B.T+stash@u.T;bits=((back>0)==(d>0)).all(-1)
                rt={}
                for dt in (torch.float64,torch.float32,torch.bfloat16):
                    f0=copy.deepcopy(f).to(dt);v=q.to(dt);rt[str(dt)]=float((f0(f0(v),True).double()-v.double()).abs().max())
                row[name]=dict(signs=int(bits.sum()),bits=pack(bits),inverse_mse=float((back-d).square().mean()),forward_mse=float((f(q)-t).square().mean()),roundtrip=rt)
                if name=='svd':assert pack(bits)==original['learned'][w]['arms']['flow']['bits']
        rows.append(row);print(w,row['svd']['signs'],row['aligned']['signs'],flush=True)
    result={'scope':'post-result exploratory, exposed C development worlds; oracle alignment uses privileged basis','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'pilot_sha256':hashlib.sha256((P/'pilot_c.py').read_bytes()).hexdigest(),'original_receipt_sha256':hashlib.sha256((P/'receipt.json').read_bytes()).hexdigest(),'rows':rows}
    (P/'basis_receipt.json').write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
    for n in ('svd','aligned'):
        print(n,sum(r[n]['signs'] for r in rows),mean(r[n]['inverse_mse'] for r in rows),mean(r[n]['forward_mse'] for r in rows),{k:max(r[n]['roundtrip'][k] for r in rows) for k in rows[0][n]['roundtrip']})
if __name__=='__main__':main()
