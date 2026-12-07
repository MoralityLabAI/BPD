"""HCM-BPD-01 follow-up: synthetic path controls and untrained TRM delivery.
Use repo root PYTHONPATH; run with one CPU thread. No checkpoint or heldout access.
"""
import argparse
import json
import resource
import time
import numpy as np


def kl(m, c, n, d):
    e = m-n
    return float(.5*(np.trace(np.linalg.solve(d,c))+e@np.linalg.solve(d,e)-len(e)
                     +np.linalg.slogdet(d)[1]-np.linalg.slogdet(c)[1]))


def synthetic():
    # Scalar stationary AR(1), with an externally chosen pulse and cancellation.
    a=.5; q=.25; v=q/(1-a*a)
    c=v*a**np.abs(np.arange(3)[:,None]-np.arange(3))
    m=np.zeros(3); p=np.array([0.,.5,0.]); rev=np.arange(3)[::-1]
    pulse=kl(p,c,m,c); arrow=kl(p,c,p[rev],c[np.ix_(rev,rev)])
    # One real edge with sign inversion: conditional KL loses sign exactly.
    delta=.1; w=.4
    sign_plus=(w*delta)**2/(2*q); sign_minus=(-w*delta)**2/(2*q)
    # Known stationary scalar nulls: every linear projection of stationary
    # Gaussian paths is time reversible, even when the parent has circulation.
    rng=np.random.default_rng(20261207)
    rows=[]
    for k in range(64):
        A=rng.normal(size=(4,4)); A*=rng.random((4,4))<.45
        A*=.65/max(np.linalg.norm(A,2),1e-12)
        C=np.linalg.solve(np.eye(16)-np.kron(A,A),(.25*np.eye(4)).ravel()).reshape(4,4)
        C=(C+C.T)/2
        blocks=np.block([[C,C@A.T,C@(A@A).T],[A@C,C,C@A.T],[A@A@C,A@C,C]])
        r=np.arange(12).reshape(3,4)[::-1].ravel(); zero=np.zeros(12)
        u=rng.normal(size=4);u/=np.linalg.norm(u)
        P=np.kron(np.eye(3),u.reshape(1,4)); z=np.zeros(3)
        B=P@blocks@P.T
        full=kl(zero,blocks,zero,blocks[np.ix_(r,r)])
        scalar=kl(z,B,z,B[::-1,::-1])
        # Fixed prestate, one step, signed finite difference and KL score.
        J=np.stack([(A@(delta*np.eye(4)[j])-A@(-delta*np.eye(4)[j]))/(2*delta) for j in range(4)],axis=1)
        K=(A*delta)**2/(2*q)/delta**2
        rows.append(dict(full_arrow=full,scalar_arrow=scalar,
                         direct_support=bool(np.array_equal(K>1e-16,A!=0)),
                         fd_error=float(np.max(np.abs(J-A)))))
    # Nonnormal discrete dynamics: stable eigenvalues can coexist with expansion.
    J=np.array([[.5,2.],[0.,.5]])
    geom={'spectral_radius':float(max(abs(np.linalg.eigvals(J)))),
          'sigma_max':float(np.linalg.norm(J,2)),
          'max_product_norm_1_to_8':max(float(np.linalg.norm(np.linalg.matrix_power(J,k),2)) for k in range(1,9))}
    checks={'pulse_invisible_to_arrow':abs(arrow)<1e-10 and pulse>.1,
            'sign_blindness':sign_plus==sign_minus and sign_plus>0,
            'scalar_projection_null':max(abs(x['scalar_arrow']) for x in rows)<1e-10,
            'direct_support':all(x['direct_support'] for x in rows),
            'signed_fd':max(x['fd_error'] for x in rows)<1e-12,
            'nonnormal_transient':geom['spectral_radius']<1<geom['sigma_max']}
    return {'pulse_path_kl':pulse,'pulse_arrow':arrow,'sign_kl':sign_plus,
            'nonreversible_full_count':sum(x['full_arrow']>1e-9 for x in rows),
            'cases':len(rows),'geometry':geom,'checks':checks,'rows':rows}


def architecture():
    import torch
    from mechinterp.loopscope02.scripts import trm_sudoku as trm
    from torch.nn.attention import sdpa_kernel, SDPBackend
    torch.set_num_threads(1); torch.manual_seed(20261207)
    model=trm.PureSudokuTRM().float().eval().requires_grad_(False)
    question='53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
    x=model.encode_inputs(trm.encode_questions([question],'cpu')).detach()
    zh,zl=model.init_states(1)
    module=model.layers[0].o_proj
    rng=torch.Generator().manual_seed(111)
    direction=torch.randn((1,1,512),generator=rng);direction=direction/direction.norm()
    dose=.1
    requested=direction.expand(1,model.total_len,512)*dose
    rows={}
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        clean=model.digit_logits(model.act_step(zh,zl,x)[0])
        for mode in ('zero','positive','negative','persistent'):
            calls=[]
            def hook(_m,_i,out):
                active=(mode=='persistent' or (mode in ('positive','negative') and not calls))
                d=requested*(-1 if mode=='negative' else 1) if active else torch.zeros_like(out)
                edited=out+d; actual=edited-out
                calls.append({'active':active,'relative_error':float((actual-d).norm()/d.norm()) if active else 0.,'zero_exact':bool(torch.equal(edited,out)) if not active else None})
                return edited
            with module.register_forward_hook(hook):
                logits=model.digit_logits(model.act_step(zh,zl,x)[0])
            rows[mode]={'calls':calls,'logit_displacement':float((logits-clean).norm()),'zero_parity':bool(torch.equal(logits,clean)) if mode=='zero' else None}
        # A single coupled low-state update, including the unchanged high state.
        h0,l0=model.act_step(zh,zl,x)
    state=torch.stack((h0,l0)).detach()
    v=torch.randn(state.shape,generator=rng); v/=v.norm()
    w=torch.randn(state.shape,generator=rng); w/=w.norm()
    def f(s):
        h,l=s.unbind(0)
        return torch.stack((h,model.run_l_level(l,h+x)))
    with sdpa_kernel(SDPBackend.MATH):
        _,jv=torch.func.jvp(f,(state,),(v,))
        _,pull=torch.func.vjp(f,state); jtw=pull(w)[0]; jtv=pull(v)[0]
        eps=.03
        fd=(f(state+eps*v)-f(state-eps*v))/(2*eps)
    err=float((fd-jv).norm()/jv.norm())
    lhs=float((w*jv).sum());rhs=float((jtw*v).sum())
    dual=abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-10)
    checks={'zero_parity':rows['zero']['zero_parity'],
            'visit_count':all(len(a['calls'])==21 for a in rows.values()),
            'delivery':all(c['relative_error']<=.01 for a in rows.values() for c in a['calls']),
            'inactive_exact':all(c['zero_exact'] for a in rows.values() for c in a['calls'] if not c['active']),
            'signed_and_persistent_counts':[sum(c['active'] for c in rows[m]['calls']) for m in rows]==[0,1,1,21],
            'jvp_fd':err<.02,'adjoint_identity':dual<.01}
    return {'scope':'random-init architecture engineering only; no pretrained checkpoint or BPD factors',
            'torch_version':str(torch.__version__),'parameters':sum(p.numel() for p in model.parameters()),
            'rows':rows,'fd_relative_error':err,'duality_relative_error':dual,
            'jv_norm':float(jv.norm()),'symmetric_probe_norm':float(((jv+jtv)/2).norm()),
            'skew_probe_norm':float(((jv-jtv)/2).norm()),'checks':checks}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['synthetic','architecture']);a=p.parse_args()
    t=time.monotonic();out=globals()[a.arm]()
    out.update(seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(out,indent=2,allow_nan=False))
    raise SystemExit(0 if all(out['checks'].values()) else 1)
