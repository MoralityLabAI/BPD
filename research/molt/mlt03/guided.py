"""Coherent same-state direction projected onto donor's two-sphere intersection."""
import torch
from adapter import cache_components,clone_state,state_digest,_matched_spherical_sham

@torch.no_grad()
def guided_graft(rec,donor,same,cut,seed):
    if not 1<=cut<=rec["position"] or any(s["position"]!=rec["position"] for s in (donor,same)):
        raise ValueError("incompatible prefix/cut")
    out=clone_state(rec)
    src,opp,coh,dst=[dict(cache_components(s)) for s in (rec,donor,same,out)]
    assert src.keys()==opp.keys()==coh.keys()==dst.keys()
    gen=torch.Generator().manual_seed(seed)
    counts=dict(identical=0,radial=0,zero_base=0,coherent_fallback=0,guided=0)
    geometry=[];maxr=maxd=0.;scalars=0
    for name,t in src.items():
        view=t[:,-cut:]
        x=view.reshape(len(t),-1).double()
        y=opp[name][:,-cut:].reshape_as(x).double()
        z=coh[name][:,-cut:].reshape_as(x).double()
        q,_=_matched_spherical_sham(x,y,gen)
        for i,(a,b,c) in enumerate(zip(x,y,z)):
            if torch.equal(a,b):
                q[i]=b;counts["identical"]+=1;continue
            norm=torch.linalg.vector_norm(a)
            if norm.item()==0:
                counts["zero_base"]+=1
                direction=c
                if torch.linalg.vector_norm(direction).item()>1e-12:
                    q[i]=direction*torch.linalg.vector_norm(b)/torch.linalg.vector_norm(direction)
                    counts["guided"]+=1
                else:counts["coherent_fallback"]+=1
                continue
            u=a/norm
            parallel=torch.dot(u,b)
            r=torch.linalg.vector_norm(b-parallel*u)
            if r.item()<=1e-12*max(1.,torch.linalg.vector_norm(b).item()):
                counts["radial"]+=1;continue
            v=c-torch.dot(u,c)*u
            if torch.linalg.vector_norm(v).item()<=1e-12*max(1.,torch.linalg.vector_norm(c).item()):
                counts["coherent_fallback"]+=1;continue
            q[i]=parallel*u+r*v/torch.linalg.vector_norm(v)
            counts["guided"]+=1
        dst[name][:,-cut:]=q.reshape_as(view).to(view.dtype)
        actual=dst[name][:,-cut:].reshape_as(x).double()
        assert torch.equal(dst[name][:,:-cut],t[:,:-cut])
        rn=torch.linalg.vector_norm(y,dim=1);ra=torch.linalg.vector_norm(actual,dim=1)
        dn=torch.linalg.vector_norm(y-x,dim=1);da=torch.linalg.vector_norm(actual-x,dim=1)
        maxr=max(maxr,float(((ra-rn).abs()/rn.clamp_min(1e-30)).max()))
        maxd=max(maxd,float(((da-dn).abs()/dn.clamp_min(1e-30)).max()))
        scalars+=x.shape[1]
        geometry.append(dict(component=name,donor_radius=rn.tolist(),graft_radius=ra.tolist(),
                             donor_displacement=dn.tolist(),graft_displacement=da.tolist(),
                             raw_same_displacement=torch.linalg.vector_norm(z-x,dim=1).tolist()))
    return out,dict(cut=cut,selected_count_per_case=scalars,counts=counts,geometry=geometry,
       max_component_relative_radius_error=maxr,max_component_relative_displacement_error=maxd,
       untouched_exact=True,recipient_sha256=state_digest(rec),donor_sha256=state_digest(donor),
       same_sha256=state_digest(same),graft_sha256=state_digest(out))
