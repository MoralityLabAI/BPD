"""LT-07D: finite-radius odd/even decomposition of archived native responses.

No checkpoint load, new interventions, or independent-root inference.
The archive contains displacements relative to a common clean state.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent

def norm(a):
    return float(np.linalg.norm(a.ravel()))

def cosine(a,b):
    den=norm(a)*norm(b)
    return float(np.clip(np.vdot(a.ravel(),b.ravel()).real/den,-1.,1.)) if den else None

def rel(a,b):
    return norm(a-b)/max(norm(b),1e-30)

def split(plus,minus,radius,jvp):
    """Central first/second secants, with the tangent measured independently."""
    p,m,j=(np.asarray(a,dtype=np.float64) for a in (plus,minus,jvp))
    assert p.shape==m.shape==j.shape and radius>0
    assert all(np.isfinite(a).all() for a in (p,m,j))
    odd=(p-m)/2
    even=(p+m)/2
    d1=odd/radius
    d2=2*even/radius**2
    energy=norm(odd)**2+norm(even)**2
    assert np.isclose(energy,(norm(p)**2+norm(m)**2)/2,rtol=1e-12,atol=1e-20)
    return {'radius':radius,'plus_l2':norm(p),'minus_l2':norm(m),
      'odd_l2':norm(odd),'even_l2':norm(even),
      'even_energy_fraction':norm(even)**2/energy if energy else None,
      'even_to_odd_l2':norm(even)/max(norm(odd),1e-30),
      'central_first_secant_l2':norm(d1),'central_second_secant_l2':norm(d2),
      'odd_secant_vs_jvp_relative_error':rel(d1,j),
      'odd_secant_jvp_cosine':cosine(d1,j),
      'second_secant_jvp_cosine':cosine(d2,j)},d1,d2

def selftest():
    # Known cubic/quartic response: central first derivative has O(r^2)
    # error and central second derivative also has O(r^2) error.
    j=np.array([2.,-3.,1.]); h=np.array([.5,1.,4.])
    c=np.array([.25,-.5,0.]); k=np.array([1.,0.,-.2])
    def f(t): return t*j+.5*t*t*h+t**3*c+t**4*k
    for t in (.1,1.):
        _,d1,d2=split(f(t),f(-t),t,j)
        np.testing.assert_allclose(d1,j+t*t*c,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(d2,h+2*t*t*k,rtol=1e-12,atol=1e-12)
    a,d1,d2=split(j,-j,1.,j)
    assert a['even_energy_fraction']==0 and norm(d2)==0 and rel(d1,j)==0
    return True

def token_summary(d1,d2):
    assert d1.shape==d2.shape==(1,97,512)
    a=np.linalg.norm(d1[0],axis=-1)
    b=np.linalg.norm(d2[0],axis=-1)
    ratio=b/np.maximum(a,1e-30)
    def section(lo,hi):
        e1=float(np.sum(a[lo:hi]**2)); e2=float(np.sum(b[lo:hi]**2))
        return {'first_secant_l2':e1**.5,'second_secant_l2':e2**.5,
          'median_token_second_to_first':float(np.median(ratio[lo:hi])),
          'token_count':hi-lo}
    return {'prefix':section(0,16),'board':section(16,97),
            'first_token_l2':a.tolist(),'second_token_l2':b.tolist()}

def main():
    assert selftest()
    p=ROOT/'probe_receipts/responses.npz'
    receipt=json.loads((ROOT/'probe_receipts/receipt.json').read_text())
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest==receipt['response_sha256']
    with np.load(p,allow_pickle=False) as a:
        j=a['jvp'].astype(np.float64)
        assert j.shape==(1,97,512) and norm(j)>0
        big,b1,b2=split(a['edit'],a['negative'],1.,j)
        small,s1,s2=split(a['fd_plus'],a['fd_minus'],receipt['fd_radius'],j)
        assert abs(small['odd_secant_vs_jvp_relative_error']-receipt['jvp_relative_fd_error'])<1e-6
        # A second central secant is a finite-radius statistic. Agreement across
        # two radii is descriptive and cannot establish a Taylor limit.
        result={'scope':'one archived exposed native development root; no new model execution',
          'response_sha256':digest,'checkpoint_sha256':receipt['checkpoint_sha256'],
          'fixture_sha256':receipt['fixture_sha256'],'adapter_sha256':receipt['adapter_sha256'],
          'independent_new_roots':0,'jvp_l2':norm(j),'radii':[small,big],
          'second_secant_cross_radius_cosine':cosine(s2,b2),
          'full_vs_small_second_secant_relative_error':rel(b2,s2),
          'board_and_prefix_at_small_radius':token_summary(s1,s2),
          'board_and_prefix_at_full_radius':token_summary(b1,b2),
          'limitations':['two radii only','absolute clean-state magnitude and repeated-run noise unavailable',
            'no negative or small-radius matched sham','no head or native BPD factors in response archive',
            'no independent development effects or EvalMath readiness']}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': main()
