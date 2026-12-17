"""BPD-BinaryOPD-01: exact-teacher finite-state CPU proxy."""
import argparse
import json
from pathlib import Path
import numpy as np

N, W, B, D = 8, 4, 32, 8
ARMS = [('kl', 1.), ('binary', 1.), ('positive', .015), ('ternary', .015),
        ('random', .015), ('positive', .05), ('ternary', .05), ('random', .05),
        ('frozen', 0.)]


def probs(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def setup(seed):
    rng = np.random.default_rng(seed)
    nxt = np.stack([rng.permutation(N) for _ in range(W)])
    q = np.full((W*N, N), .1/(N-1))
    q[np.arange(W*N), nxt.ravel()] = .9
    return nxt, q, rng.normal(0, 1., q.shape)


def rewards(mode, density, ell, rng):
    if mode == 'kl':
        return ell.copy()
    if mode == 'binary':
        return np.sign(ell)
    r = np.zeros_like(ell)
    if mode == 'frozen':
        return r
    k = int(np.ceil(density*len(ell)))
    if mode == 'positive':
        ids = np.flatnonzero(ell > 0)
        ids = ids[np.argsort(-ell[ids], kind='stable')[:k]]
    elif mode == 'ternary':
        ids = np.argsort(-np.abs(ell), kind='stable')[:k]
    elif mode == 'random':
        ids = rng.choice(len(ell), k, replace=False)
    else:
        raise ValueError(mode)
    r[ids] = np.sign(ell[ids])
    return r


def sample(p, u):
    return np.minimum((u[:, None] > p.cumsum(axis=1)).sum(axis=1), N-1)


def evaluate(z, nxt, q):
    p = probs(z)
    a = p.argmax(axis=1).reshape(W, N)
    result = {'tv': float(np.abs(p-q).sum(axis=1).mean()/2),
              'kl': float((p*np.log(p/q)).sum(axis=1).mean())}
    for depth in (1, 2, 4, 8, 16, 32):
        pred = np.tile(np.arange(N), (W, 1))
        gold = pred.copy()
        ok = np.ones_like(pred, dtype=bool)
        for _ in range(depth):
            pred = np.take_along_axis(a, pred, axis=1)
            gold = np.take_along_axis(nxt, gold, axis=1)
            ok &= pred == gold
        result[f'path_{depth}'] = float(ok.mean())
    return result


def fit(seed, mode, density, opt, steps, normalize='all', schedule='onpolicy'):
    nxt, q, z = setup(seed)
    rgen = np.random.default_rng(seed+10000)
    maskgen = np.random.default_rng(seed+20000)
    m, v = np.zeros_like(z), np.zeros_like(z)
    active = seen = 0
    visits = np.zeros(W*N, dtype=int)
    for t in range(steps):
        p = probs(z)
        if schedule == 'onpolicy':
            world = rgen.integers(W, size=B)
            node = rgen.integers(N, size=B)
            states, actions = [], []
            for _ in range(D):
                ix = world*N+node
                a = sample(p[ix], rgen.random(B))
                states.append(ix)
                actions.append(a)
                node = a
            s, a = np.concatenate(states), np.concatenate(actions)
        else:
            if t % (W*N) == 0:
                erng = np.random.default_rng(seed+30000+t)
                if schedule == 'shuffle':
                    epoch = np.repeat(np.arange(W*N), B*D)
                    erng.shuffle(epoch)
                else:
                    epoch = np.repeat(erng.permutation(W*N), B*D)
            j = (t % (W*N))*B*D
            s = epoch[j:j+B*D]
            a = sample(p[s], rgen.random(len(s)))
        ell = np.log(q[s,a]/p[s,a])
        r = rewards(mode, density, ell, maskgen)
        g = -p[s]*r[:,None]
        g[np.arange(len(s)), a] += r
        grad = np.zeros_like(z)
        np.add.at(grad, s, g)
        n = np.count_nonzero(r)
        grad /= max(1, n if normalize == 'active' else len(s))
        active += n
        seen += len(s)
        visits += np.bincount(s, minlength=W*N)
        if opt == 'sgd':
            z += 4.*grad
        elif opt == 'adam':
            m = .9*m+.1*grad
            v = .999*v+.001*grad**2
            z += .04*(m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        else:
            raise ValueError(opt)
    return dict(seed=seed, mode=mode, density=density, opt=opt, schedule=schedule,
                normalize=normalize, active=int(active), sampled=int(seen),
                visit_min=int(visits.min()), visit_max=int(visits.max()),
                **evaluate(z,nxt,q))


def self_test():
    _, q, z = setup(3)
    p = probs(z)
    sign = np.sign(q-p)
    expected = p*(sign-(p*sign).sum(axis=1, keepdims=True))
    numeric = np.empty_like(z)
    h = 1e-5
    for i,j in np.ndindex(z.shape):
        a,b = z.copy(),z.copy()
        a[i,j]+=h
        b[i,j]-=h
        numeric[i,j] = -(np.abs(probs(a)-q).sum()-np.abs(probs(b)-q).sum())/(2*h)
    np.testing.assert_allclose(expected,numeric,atol=1e-8)
    ell = np.array([4.,-3.,2.,-1.,0.])
    rng = np.random.default_rng(1)
    np.testing.assert_array_equal(rewards('positive',.4,ell,rng),[1,0,1,0,0])
    np.testing.assert_array_equal(rewards('ternary',.4,ell,rng),[1,-1,0,0,0])
    assert np.count_nonzero(rewards('random',.4,ell[:-1],rng)) == 2
    a=fit(1,'frozen',0.,'adam',2)
    nxt,q,z=setup(1)
    assert a['tv'] == evaluate(z,nxt,q)['tv'] and a['active']==0
    a=fit(1,'binary',1.,'adam',32,schedule='burst')
    b=fit(1,'binary',1.,'adam',32,schedule='shuffle')
    assert a['visit_min']==a['visit_max']==b['visit_min']==b['visit_max']==B*D
    return {'tv_gradient_max_abs_error':float(np.max(np.abs(expected-numeric))),
            'checks':['finite_difference_tv','positive_mask','ternary_mask','random_mask','frozen','equal_state_counts']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=256)
    p.add_argument('--seeds',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('receipt.json'))
    a=p.parse_args()
    tests=self_test()
    rows=[]
    for seed in range(a.seeds):
        for opt in ('sgd','adam'):
            for mode,d in ARMS:
                rows.append(fit(seed,mode,d,opt,a.steps))
            for mode in ('positive','ternary','random'):
                rows.append(fit(seed,mode,.015,opt,a.steps,normalize='active'))
            for schedule in ('burst','shuffle'):
                for mode,d in [('kl',1.),('binary',1.),('positive',.015),('random',.015)]:
                    rows.append(fit(seed,mode,d,opt,a.steps,schedule=schedule))
    a.out.write_text(json.dumps(dict(config=vars(a)|{'out':str(a.out),'worlds':W,'nodes':N,'batch':B,'depth':D},tests=tests,rows=rows),indent=2)+'\n')
    print(f'{len(rows)} fits; {len(tests["checks"])} checks; {a.out}')


if __name__=='__main__':
    main()
