import json
import torch
from continuous import bases_from_fit, edit, search, fit_policy, predict, metrics


def main():
    torch.set_num_threads(1)
    torch.manual_seed(93)
    v = torch.linalg.qr(torch.randn(16,8), mode='reduced')[0]
    bases = bases_from_fit(v, tokens=4, local_rank=2, seed=3)
    h = torch.randn(12,4,4)
    for b in bases.values():
        e, err = edit(h, torch.randn(12,8), b)
        assert err < 1e-4 and torch.allclose((e-h).flatten(1).norm(dim=1),.01*h.flatten(1).norm(dim=1),rtol=1e-4,atol=1e-7)
    # A benign synthetic final-readout fixture with known correction direction.
    h = torch.ones(8,1,2)
    y = torch.ones(8,1,dtype=torch.long)
    ctx = torch.ones(8,1,1)*1.005
    def roll(x,c):
        s = 100*(x[:,:,:1]-c)
        return torch.cat([-s,s],dim=-1)
    def verify(l,y): return (l.argmax(-1)==y).all(1)
    base = verify(roll(h,ctx),y)
    r = search(roll,h,ctx,y,torch.eye(2),seed=5,starts=2,steps=8,verify=verify)
    assert not base.any() and r['ok'].all()
    assert r['forwards_per_case']==18 and r['backwards_per_case']==16
    assert verify(roll(edit(h,r['coefficients'],torch.eye(2))[0],ctx),y).all()
    z = torch.randn(8,3)
    pol = fit_policy(z,r['coefficients'])
    pred, fallback = predict(pol,z)
    assert torch.allclose(pred.norm(dim=1),torch.ones(8))
    assert fallback==0
    bad = False
    try: edit(h,torch.zeros(8,2),torch.eye(2))
    except ValueError: bad=True
    assert bad
    m = metrics([.8,.7,.6,.9],[1,1,0,1],.75)
    assert m['accuracy']==.75 and m['balanced_accuracy']==.5
    assert metrics([.1,.2],[0,0],.1)['balanced_accuracy'] is None
    print(json.dumps({'status':'PASS','evidence':'synthetic_fixture_only','native_scored':0,'torch':str(torch.__version__), 'matched_bases':len(bases),'offline_fixture_recovered':int(r['ok'].sum()),'fixture_cases':8,'forwards_per_case':18,'backwards_per_case':16,'metrics_fixture':m},indent=2))


if __name__=='__main__': main()
