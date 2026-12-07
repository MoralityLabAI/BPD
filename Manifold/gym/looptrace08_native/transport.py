"""LT-08: paired local write and full subsequent coupled-state transport.
One board and one pulse visit per process. CPU FP32; no automatic download.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from mechinterp.loopscope02.scripts import trm_sudoku as trm
from mechinterp.dark_fiber_gyms.core import row_basis
from Manifold.gym.looptrace07_native import visit_atlas as va
from Manifold.gym.looptrace07_native.fit_sudoku import validate
from Manifold.gym.looptrace07_native.matched_controls import matched_output_controls
from .roster import ROOT,OLD,REG,sha,qhash

ARMS=('fit','control_0','control_1','control_2','control_3')

def norm(z):return float(z.double().norm())
def relative(a,b):return norm(a-b)/max(norm(b),1e-30)
def metric(model,h,labels,mask,base=None):
    logits=model.digit_logits(h)[0]
    hit=logits.argmax(-1)==labels
    result={'correct_blanks':int(hit[mask].sum()),'blank_count':int(mask.sum()),
      'blank_nll':float(F.cross_entropy(logits[mask],labels[mask])),'exact_board':bool(hit.all())}
    if base is not None:
        result.update(recovered=int((~base&hit&mask).sum()),corrupted=int((base&~hit&mask).sum()))
    return result,logits,hit

def run(model,x,states,roles,visit,delta=None):
    state=states[visit]; captured=[]; trace=[]; current=visit
    def hook(_m,inp,out):
        if current!=visit:return out
        local=inp[0].detach().clone()
        request=torch.zeros_like(out) if delta is None else F.linear(inp[0],delta)
        edited=out if delta is None else out+request
        captured.append((local,out.detach().clone(),request.detach().clone(),(edited-out).detach().clone()))
        return edited
    with model.layers[0].o_proj.register_forward_hook(hook):
        for current in range(visit,len(roles)):
            state=va.step(model,x,state,roles[current])
            trace.append(va.stack(state).detach().clone())
    assert len(captured)==1
    return state,torch.stack(trace),captured[0]

def source_deltas(reg):
    ap=OLD/'fit_receipts/adapter.npz'
    assert sha(ap)==reg['adapter_sha256']
    control=ROOT.parents[2]/reg['control_source']
    r=json.loads((control/'receipt.json').read_text());p=control/'responses.npz'
    assert r['status']=='ALL_ADMITTED' and r['responses_sha256']==sha(p)
    assert r['checkpoint_sha256']==reg['checkpoint_sha256'] and r['adapter_sha256']==reg['adapter_sha256']
    with np.load(ap,allow_pickle=False) as a,np.load(p,allow_pickle=False) as z:
        ds={n:torch.from_numpy(z[n+'_delta'].copy()) for n in ARMS}
        assert np.array_equal(a['delta'],ds['fit'].numpy())
    return ds,sha(p)

def load(a,reg):
    torch.manual_seed(88001)
    if a.fixture:
        m=trm.PureSudokuTRM(hidden_size=24,num_heads=4,l_layers=2,h_cycles=3,l_cycles=6).eval()
        w=m.layers[0].o_proj.weight.detach()
        g=torch.Generator().manual_seed(88002)
        d=torch.randn(24,2,generator=g)@torch.randn(2,24,generator=g)
        d=d*(.01*w.norm()/d.norm())
        ds={'fit':d,**{f'control_{i}':z for i,(z,_) in enumerate(matched_output_controls(d))}}
        q='53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
        ans='534678912672195348198342567859761423426853791713924856961537284287419635345286179'
        provenance={'scope':'random-weight architecture fixture','seed':0,'checkpoint_sha256':None,
                    'adapter_sha256':None,'control_archive_sha256':None,'roster_sha256':None}
    else:
        assert a.checkpoint and a.seed is not None and sha(a.checkpoint)==reg['checkpoint_sha256']
        if a.seed in reg['engineering_seeds']:
            assert a.visit in reg['engineering_visits'] and not a.roster
            r=json.loads((OLD/'lt07k_development'/str(a.seed)/'receipt.json').read_text())
            assert r['status']=='ALL_ADMITTED' and r['checkpoint_sha256']==reg['checkpoint_sha256']
            scope='previously exposed engineering root';rh=None
        else:
            assert a.seed in reg['development_seeds'] and a.visit==reg['development_visit'] and a.roster
            ros=json.loads(a.roster.read_text())
            assert ros['registration_sha256']==sha(REG)
            assert [z['seed'] for z in ros['rows']]==reg['development_seeds']
            assert all(z['status']=='REGISTERED' for z in ros['rows']),'incomplete roster'
            r=next(z for z in ros['rows'] if z['seed']==a.seed)
            scope='locked development root; no confirmation';rh=sha(a.roster)
        q,ans=r['question'],r['answer'];assert qhash(q)==r['root_sha256']
        sd=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        m=trm.PureSudokuTRM.from_state_dict(sd,dtype=torch.float32).eval();del sd
        ds,control_sha=source_deltas(reg)
        provenance={'scope':scope,'seed':a.seed,'checkpoint_sha256':reg['checkpoint_sha256'],
          'adapter_sha256':reg['adapter_sha256'],'control_archive_sha256':control_sha,'roster_sha256':rh}
    validate(q,ans);m.requires_grad_(False)
    w=m.layers[0].o_proj.weight.detach()
    assert all(d.dtype==torch.float32 and d.shape==w.shape and torch.isfinite(d).all() for d in ds.values())
    gram=ds['fit'].double().T@ds['fit'].double()
    assert all(relative(d.double().T@d.double(),gram)<2e-6 for d in ds.values())
    assert abs(norm(ds['fit'])/norm(w)-.01)<1e-5
    return m,q,ans,ds,provenance

@torch.no_grad()
def experiment(model,q,ans,deltas,visit,reg):
    roles=va.schedule(model);assert roles==tuple(['L']*6+['H'])*3
    x=model.encode_inputs(trm.encode_questions([q],'cpu'))
    states=va.clean_prefix(model,x,roles)
    clean_terminal,clean_trace,(local,local_out,_,_)=run(model,x,states,roles,visit)
    assert torch.equal(clean_trace,torch.stack([va.stack(s) for s in states[visit+1:]]))
    zero=torch.zeros_like(deltas['fit'])
    z,zt,zcap=run(model,x,states,roles,visit,zero)
    assert torch.equal(zt,clean_trace) and torch.equal(zcap[0],local)
    clean_full_logits=model.lm_head(clean_terminal[0])[0]
    zero_full_logits=model.lm_head(z[0])[0]
    assert torch.equal(zero_full_logits,clean_full_logits)
    assert torch.count_nonzero(zcap[3])==0
    head=model.lm_head.weight.detach().float();centered=head[2:11]-head[2:11].mean(0)
    basis=row_basis(centered)
    labels=torch.tensor([int(c)-1 for c in ans]);mask=torch.tensor([c=='.' for c in q])
    clean,clean_logits,base=metric(model,clean_terminal[0],labels,mask)
    fit_request=F.linear(local,deltas['fit'])
    target_dose=fit_request.norm(dim=-1)
    arrays={'clean_encoded_input':x.numpy(),'clean_local_input':local.numpy(),'clean_local_output':local_out.numpy(),
      'clean_states':torch.stack([va.stack(s) for s in states]).numpy(),
      'clean_digit_logits':clean_logits.numpy(),'clean_full_logits':clean_full_logits.numpy(),
      'zero_full_logits':zero_full_logits.numpy(),'full_head':head.numpy(),
      'visible_basis':basis.numpy()}
    rows=[]
    for name,d in deltas.items():
        terminal,trace,(inp,out,req,actual)=run(model,x,states,roles,visit,d)
        assert torch.equal(inp,local) and torch.equal(out,local_out)
        e=relative(actual,req)
        requested_match=relative(req.norm(dim=-1),target_dose)
        actual_match=relative(actual.norm(dim=-1),target_dose)
        ok=(norm(req)>0 and e<=reg['delivery']['relative_l2']
            and requested_match<=reg['delivery']['requested_token_dose_relative_l2']
            and actual_match<=reg['delivery']['actual_token_dose_relative_l2'])
        diff=trace-clean_trace
        geoms=[]
        for k,st in enumerate(diff):
            r={'after_visit':visit+k,'role':roles[visit+k]}
            for b,key in enumerate(('H','L')):
                v=st[b,:,model.puzzle_emb_len:].double()
                bb=basis.double();vis=(v@bb)@bb.T
                clean_board=clean_trace[k,b,:,model.puzzle_emb_len:].double()
                edited_board=trace[k,b,:,model.puzzle_emb_len:].double()
                clean_radius=clean_board.norm(dim=-1)
                edited_radius=edited_board.norm(dim=-1)
                r[key]={'l2':norm(v),'visible_energy_fraction':(norm(vis)/norm(v))**2 if norm(v)>0 else None,
                   'local_write_normalized_l2':norm(v)/max(norm(actual),1e-30),
                   'clean_radius_l2':norm(clean_radius),'edited_radius_l2':norm(edited_radius),
                   'radius_change_l2':norm(edited_radius-clean_radius)}
            geoms.append(r)
        sc,logits,_=metric(model,terminal[0],labels,mask,base)
        rows.append({'arm':name,'admitted':bool(ok),'delivery_relative_l2':e,
          'requested_token_dose_relative_l2':requested_match,'actual_token_dose_relative_l2':actual_match,
          'local_write_l2':norm(actual),'score':sc if ok else None,'geometry':geoms})
        arrays.update({name+'_delta':d.numpy(),name+'_local_requested':req.numpy(),
            name+'_local_actual':actual.numpy(),name+'_displacement':diff.numpy(),name+'_digit_logits':logits.numpy(),
            name+'_full_logits':model.lm_head(terminal[0])[0].numpy()})
    return rows,arrays,clean

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',action='store_true');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--roster',type=Path);p.add_argument('--seed',type=int)
    p.add_argument('--visit',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();start=time.monotonic();torch.set_num_threads(1)
    reg=json.loads(REG.read_text());assert a.visit in reg['engineering_visits']
    if a.out.exists():raise FileExistsError('use a fresh arm folder')
    a.out.mkdir(parents=True)
    with sdpa_kernel(SDPBackend.MATH):
        model,q,ans,ds,prov=load(a,reg)
        rows,arrays,clean=experiment(model,q,ans,ds,a.visit,reg)
    pth=a.out/'responses.npz';np.savez(pth,**arrays)
    admitted=all(r['admitted'] for r in rows)
    r={**prov,'status':'ALL_ADMITTED' if admitted else 'DELIVERY_FAILED',
      'registration_sha256':sha(REG),'source_sha256':sha(Path(__file__)),
      'responses_sha256':sha(pth),'root_sha256':qhash(q),'question':q,'answer':ans,
      'site':reg['site'],'visit':a.visit,'attention_backend':'math','torch_version':str(torch.__version__),
      'zero_full_head_and_coupled_parity':True,'clean':clean,'rows':rows,'seconds':time.monotonic()-start}
    (a.out/'receipt.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':r['status'],'seed':prov['seed'],'visit':a.visit,'seconds':r['seconds'],
      'clean':clean,'scores':[{x['arm']:x['score']} for x in rows]}))
    if not admitted:raise SystemExit(2)
if __name__=='__main__':main()
