"""Post-result G baseline sensitivity; same exposed worlds, no selection."""
from pilot_g import *
class FixedMLP(Initialized):
    def __init__(self,R):super().__init__(R,False);self.flow=Pair()

def long_fit(m,x,y,seed):
    opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed);start=time.perf_counter()
    for _ in range(800):
        i=torch.randint(N,(128,),generator=g);a,b=x[i],y[i];loss=(m(a)-b).square().mean()+(m(b,True)-a).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    m.freeze();return m.eval(),time.perf_counter()-start

def world(w):
    seed=BASE+100*w;O=torch.linalg.qr(draw((8,8),seed)).Q;anchors=draw((64,8),seed+1);g,V=geometry(O,anchors,0.);assert g['rank']==7
    B=V[:7].T.float();u=V[-1:].T.float();_,R,st=basis_search(O,anchors,V,seed)
    x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.);a,b,q,t=x@B,y@B,d@B,e@B
    stash=(d@u).double();rec=lambda z:z.double()@B.double().T+stash@u.double().T;good=lambda z:((rec(z)>0)==(d>0)).all(-1)
    base=(bias(t)@lin(b,a)).double();torch.manual_seed(seed+4);f,fs=fit(Initialized(R,True),a,b,seed+7)
    with torch.no_grad():fp=f(t,True).double();fb=pack(good(fp));dose=(fp-base).norm(dim=-1,keepdim=True)
    arms={}
    for n in ('plain','fixed','long'):
        torch.manual_seed(seed+5);m=Pair() if n=='plain' else FixedMLP(R) if n=='fixed' else SharedMLP(R)
        m,seconds=(long_fit if n=='long' else fit)(m,a,b,seed+7)
        with torch.no_grad():
            pred=m(t,True).double();v=pred-base;norm=v.norm(dim=-1,keepdim=True);assert float(norm.min())>1e-12
            matched=base+unit(v)*dose;assert float(((matched-base).norm(dim=-1,keepdim=True)-dose).abs().max())<1e-5
            arms[n]=dict(raw=pack(good(pred)),matched=pack(good(matched)),forward_mse=float((m(q)-t).square().mean()),inverse_mse=float((rec(pred)-d).square().mean()),fit_s=seconds,params=sum(p.numel() for p in m.parameters()))
    return dict(world=w,flow=fb,arms=arms)

def main():
    old=json.loads((P/'receipt.json').read_text());rows=[];t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(world,range(W)):
            assert r['flow']==old['worlds'][r['world']]['masks']['flow'];rows.append(r);print(r['world'],flush=True)
    data=dict(source_sha256=sha(Path(__file__)),original_receipt_sha256=sha(P/'receipt.json'),pilot_sha256=sha(P/'pilot_g.py'),wall_s=time.perf_counter()-t,worlds=rows)
    (P/'baseline_receipt.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
    pop=lambda s:int(s,16).bit_count();summary={}
    for n in ('plain','fixed','long'):
        a=[r['arms'][n] for r in rows];summary[n]=dict(raw=sum(pop(r['raw']) for r in a),matched=sum(pop(r['matched']) for r in a),wins=sum(pop(r['flow'])>pop(r['arms'][n]['matched']) for r in rows),losses=sum(pop(r['flow'])<pop(r['arms'][n]['matched']) for r in rows),**{k:statistics.mean(r[k] for r in a) for k in ('forward_mse','inverse_mse','fit_s')})
    (P/'baseline_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
