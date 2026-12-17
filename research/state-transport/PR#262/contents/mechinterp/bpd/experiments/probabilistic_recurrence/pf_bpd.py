"""PF-BPD-01: frozen recurrent maps, tangent factors and independent local innovations."""
import json
import math
from pathlib import Path
import torch
from torch.func import jacrev, jvp, vjp


def push_factor(step, h, factor):
    """Columns are state-space tangents; step must be a pure full residual map."""
    if factor.ndim != 2 or factor.shape[0] != h.numel():
        raise ValueError('factor shape must be (state.numel(), rank)')
    if factor.shape[1] == 0:
        return factor.clone()
    return torch.stack([jvp(step, (h,), (v.reshape_as(h),))[1].reshape(-1)
                        for v in factor.T], dim=1)


def trajectory(step, h, depth):
    states = [h]
    for t in range(depth):
        states.append(step(t, states[-1]))
    return states


def backward_credit(step, states, score):
    """score is scalar and must be fixed before looking at interventions."""
    g = jacrev(score)(states[-1])
    grads = [g]
    for t in reversed(range(len(states)-1)):
        _, pull = vjp(lambda x: step(t, x), states[t])
        g = pull(g)[0]
        grads.append(g)
    return list(reversed(grads))


def propagate(step, states, innovations):
    """Independent injection factors at each state, including the initial state.
    Concatenation preserves all correlations from shared residual paths.
    This exact factor representation grows in rank; use a declared rank budget in pilots.
    """
    if len(states) != len(innovations):
        raise ValueError('one factor required per state')
    out = [innovations[0]]
    for t in range(len(states)-1):
        p = push_factor(lambda x: step(t, x), states[t], out[-1])
        out.append(torch.cat((p, innovations[t+1]), dim=1))
    return out


def credit(g, factor):
    return float((factor.T @ g.reshape(-1)).square().sum())


def hadamard_factor(n, k, seed=0, dtype=torch.float64):
    """Random signs and distinct orthogonal columns: E[U U^T] = I."""
    if n < 1 or n & (n-1) or not 1 <= k <= n:
        raise ValueError('n must be a power of 2 and 1 <= k <= n')
    rng = torch.Generator().manual_seed(seed)
    H = torch.ones((1, 1), dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat((torch.cat((H,H),1),torch.cat((H,-H),1)),0)
    signs = 2*torch.randint(0,2,(n,),generator=rng)-1
    return signs[:,None]*H[:,torch.randperm(n,generator=rng)[:k]]/math.sqrt(k)


def bounded_edit(g, factor, epsilon):
    """Max first-order score gain in the factor-coordinate ball ||a|| <= epsilon."""
    if epsilon < 0:
        raise ValueError('epsilon must be nonnegative')
    a = factor.T @ g.reshape(-1)
    norm = torch.linalg.vector_norm(a)
    return torch.zeros_like(g) if norm == 0 else (factor @ (epsilon*a/norm)).reshape_as(g)


def fixture():
    torch.set_num_threads(1)
    dtype = torch.float64
    rng = torch.Generator().manual_seed(812)
    rand = lambda *shape: torch.randn(shape, generator=rng, dtype=dtype)
    eye = torch.eye(32, dtype=dtype)
    h0 = rand(4, 8)
    weights = [rand(8,8)/math.sqrt(8) for _ in range(6)]
    q,k,v,o,a,b = weights
    def step(t,h):
        z = torch.nn.functional.layer_norm(h,(8,))
        att = ((z@q)@(z@k).T/math.sqrt(8)).softmax(dim=-1)
        y = h + .2*(att@(z@v))@o
        z = torch.nn.functional.layer_norm(y,(8,))
        return y + .2*torch.tanh(z@a)@b
    direction = rand(4,8)
    score = lambda h: (h*direction).sum()
    states = trajectory(step,h0,4)
    grads = backward_credit(step,states,score)
    Q = [.03*hadamard_factor(32,4,seed=t) for t in range(5)]
    factors = propagate(step,states,Q)
    exact = Q[0]@Q[0].T
    max_cov_error = 0.
    max_diag_error = 0.
    d = exact.diag()
    for t in range(4):
        J = jacrev(lambda h: step(t,h))(states[t]).reshape(32,32)
        exact = J@exact@J.T + Q[t+1]@Q[t+1].T
        d = J.square()@d + Q[t+1].square().sum(1)
        approx = factors[t+1]@factors[t+1].T
        max_cov_error = max(max_cov_error,float((exact-approx).abs().max()))
        max_diag_error = max(max_diag_error,float((exact.diag()-d).abs().max()))
    contributions = [credit(g,u) for g,u in zip(grads,Q)]
    terminal = credit(grads[-1],factors[-1])
    # All initial-factor credit is conserved along the same score pullback.
    initial_only = propagate(step,states,[Q[0]]+[eye[:,:0]]*4)
    conserved = [credit(g,u) for g,u in zip(grads,initial_only)]
    # A delayed-visible direction: current readout sees x only; next map swaps x,y.
    x = torch.zeros(2,dtype=dtype)
    swap = lambda t,h: h.flip(0)
    hidden = torch.tensor([[0.],[1.]],dtype=dtype)
    gs = backward_credit(swap,trajectory(swap,x,1),lambda h:h[0])
    assert credit(torch.tensor([1.,0.],dtype=dtype),hidden)==0.
    assert credit(gs[0],hidden)==1.
    # Full residual cancellation vs branch-independent approximation.
    one = torch.ones(1,dtype=dtype)
    f = one.reshape(1,1)
    for _ in range(8):
        f = push_factor(lambda h:h-.5*h,one,f)
    cancellation = float(f.square().sum())
    # Verify the finite edit and linear prediction on the frozen attention map.
    site = max(range(4),key=lambda t:contributions[t])
    eps = 1e-4
    edit = bounded_edit(grads[site],Q[site],eps)
    changed = states[site]+edit
    for t in range(site,4):
        changed = step(t,changed)
    observed = float(score(changed)-score(states[-1]))
    predicted = eps*math.sqrt(contributions[site])
    # Nonlinear Monte Carlo: independent innovation coefficients for each sample.
    def rollout(noise):
        h = h0 + (noise[0]@Q[0].T).reshape(-1,4,8)
        for t in range(4):
            h = torch.vmap(lambda z:step(t,z))(h)+(noise[t+1]@Q[t+1].T).reshape(-1,4,8)
        return (h*direction).sum((-1,-2))
    noise = rand(5,8192,4)
    monte = float(rollout(noise).var(unbiased=True))
    # Full Hadamard basis is exact, and reduced probes have expected identity covariance.
    full = hadamard_factor(32,32)
    assert torch.allclose(full@full.T,eye,atol=1e-12,rtol=0)
    assert max_cov_error < 1e-12
    assert abs(terminal-sum(contributions)) < 1e-12
    assert max(conserved)-min(conserved) < 1e-12
    assert abs(cancellation-0.25**8) < 1e-15
    assert abs(observed-predicted) < 1e-7
    assert abs(monte/terminal-1) < .08
    return dict(status='constructed_fixture_only',seed=812,torch_version=str(torch.__version__),
                states=5,state_dim=32,innovation_rank=4,terminal_factor_rank=factors[-1].shape[1],
                max_cov_error=max_cov_error,max_diagonal_error=max_diag_error,
                contributions=contributions,terminal_linear_variance=terminal,
                conserved_initial_credit=conserved,monte_carlo_samples=8192,monte_carlo_variance=monte,
                monte_relative_error=abs(monte/terminal-1),edit_site=site,edit_predicted=predicted,
                edit_observed=observed,cancellation_exact=cancellation,
                cancellation_branch_independence=1.25**8,delayed_visible_credit=1.)


if __name__ == '__main__':
    print(json.dumps(fixture(),indent=2,sort_keys=True))
