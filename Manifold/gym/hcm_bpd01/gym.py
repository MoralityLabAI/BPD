"""CPU-only Gaussian reference for HCM-BPD-01; no native-model claims."""
import json
import numpy as np


def gaussian_kl(m, c, n, d):
    """KL(N(m,c)||N(n,d)); covariance must be positive definite."""
    m, c, n, d = map(np.asarray, (m, c, n, d))
    lc = np.linalg.cholesky(c)
    ld = np.linalg.cholesky(d)
    delta = np.linalg.solve(ld, m - n)
    w = np.linalg.solve(ld, lc)
    return float(max(0., .5 * (np.sum(w*w) + delta@delta - len(m)
                               + 2*np.log(np.diag(ld)/np.diag(lc)).sum())))


def path_law(a, q, m0, c0, controls):
    """Exact law of stacked x_0,...,x_T for x_next=A x+u+N(0,Q)."""
    a, q, m0, c0, controls = map(np.asarray, (a, q, m0, c0, controls))
    d = len(m0)
    m = m0.copy()
    c = c0.copy()
    for u in controls:
        cross = a @ c[-d:, :]
        c = np.block([[c, cross.T], [cross, a @ c[-d:, -d:] @ a.T + q]])
        m = np.concatenate((m, a @ m[-d:] + u))
    return m, c


def stationary(a, q):
    d = len(a)
    if np.max(np.abs(np.linalg.eigvals(a))) >= 1:
        raise ValueError('unstable transition')
    return np.linalg.solve(np.eye(d*d)-np.kron(a,a), q.ravel()).reshape(d,d)


def project(law, indices):
    m, c = law
    return m[indices], c[np.ix_(indices, indices)]


def divergence(p, q):
    return gaussian_kl(*p, *q)


def fit_gaussian(x, ridge=1e-8):
    return x.mean(axis=0), np.atleast_2d(np.cov(x, rowvar=False)) + ridge*np.eye(x.shape[1])


def logpdf(x, law):
    m, c = law
    l = np.linalg.cholesky(c)
    z = np.linalg.solve(l, (x-m).T)
    return -.5*(np.sum(z*z, axis=0) + 2*np.log(np.diag(l)).sum() + len(m)*np.log(2*np.pi))


def heldout_ratio(p, q, seed=20261207, n=2048):
    """Independent fit and evaluation draws; score may be negative at finite n."""
    rng = np.random.default_rng(seed)
    pp, qq = (rng.multivariate_normal(*law, size=n) for law in (p,q))
    test = rng.multivariate_normal(*p, size=n)
    scores = logpdf(test, fit_gaussian(pp))-logpdf(test, fit_gaussian(qq))
    return {'mean': float(scores.mean()), 'mc_se_conditional_on_fit': float(scores.std(ddof=1)/np.sqrt(n))}


def run():
    a = np.array([[.5,0.,0.],[.4,.5,0.],[0.,.4,.5]])
    q = .25*np.eye(3)
    z = np.zeros(3)
    c = stationary(a,q)
    zero = np.zeros((2,3))
    baseline = path_law(a,q,z,c,zero)
    rev = np.arange(9).reshape(3,3)[::-1].ravel()
    reverse = project(baseline,rev)
    reversible = path_law(.5*np.eye(3),q,z,stationary(.5*np.eye(3),q),zero)
    v = np.array([.5,0.,0.])
    pulse = path_law(a,q,z,c,np.array([v,-a@v]))
    endpoint = np.arange(6,9)
    scalar = np.array([0,3,6])
    dose = .1
    # Immediate conditional transition KL from a state shift, with fixed pre-state.
    # This is a direct state-response diagnostic, not a Hamiltonian mechanism intervention.
    direct = np.empty((3,3))
    mediated = np.empty((3,3))
    for j in range(3):
        e = dose*np.eye(3)[j]
        for i in range(3):
            d = np.array([[q[i,i]]])
            direct[i,j] = gaussian_kl(np.array([(a@e)[i]]),d,np.zeros(1),d)/dose**2
            d2 = np.array([[(a@q@a.T+q)[i,i]]])
            mediated[i,j] = gaussian_kl(np.array([(a@a@e)[i]]),d2,np.zeros(1),d2)/dose**2
    full = divergence(baseline,reverse)
    null = divergence(reversible,project(reversible,rev))
    projected = divergence(project(baseline,scalar),project(reverse,scalar))
    path = divergence(pulse,baseline)
    end = divergence(project(pulse,endpoint),project(baseline,endpoint))
    estimate = heldout_ratio(baseline,reverse)
    checks = {
        'stationary_covariance': bool(np.allclose(c,a@c@a.T+q)),
        'reversible_null': null < 1e-10,
        'directed_arrow': full > .1,
        'projection_can_hide_arrow': projected < 1e-10,
        'endpoint_matched': end < 1e-10,
        'path_effect_visible': path > .1,
        'direct_support_exact': bool(np.array_equal(direct>1e-9, a!=0)),
        'two_step_mediation': bool(direct[2,0]<1e-10 and mediated[2,0]>.001),
        'heldout_ratio_sanity': abs(estimate['mean']-full)<.15,
    }
    return {'scope':'synthetic engineering only; no native checkpoint or confirmation access',
            'seed':20261207,'fit_and_eval_n_each':2048,
            'kl_nats':{'stationary_full_arrow':full,'reversible_null':null,
                       'scalar_arrow':projected,'endpoint_matched_path_effect':path,'endpoint_effect':end},
            'heldout_gaussian_ratio':estimate,'direct_response_per_dose_sq':direct.tolist(),
            'two_step_response_per_dose_sq':mediated.tolist(),'checks':checks,
            'passed':sum(checks.values()),'total':len(checks)}


if __name__ == '__main__':
    result = run()
    print(json.dumps(result,indent=2,allow_nan=False))
    if not all(result['checks'].values()):
        raise SystemExit(1)
