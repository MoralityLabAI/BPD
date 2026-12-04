"""BLC-01 development-only synthetic algebraic pilot (Python stdlib)."""
import itertools
import json
import random
from fractions import Fraction
from pathlib import Path


def argmax(values):
    return max(range(len(values)), key=lambda i: (values[i], -i))


def rotate(v):
    return v[-1:] + v[:-1]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def run():
    roots = []
    checks = 0
    for root in range(64):
        rng = random.Random(202612040100 + root)
        a = [rng.randint(1, 8) for _ in range(4)]
        b = [rng.randint(1, 8) for _ in range(4)]
        p, w = [x*x for x in a], [x*x for x in b]
        k = [x*y for x, y in zip(p, w)]
        choices = dict(forward=argmax(p), backward=argmax(w), joint=argmax(k))
        total = sum(k)
        scores = {name: Fraction(k[i], total) for name, i in choices.items()}
        shams = [(rng.randrange(4), rng.randrange(4)) for _ in range(8)]
        effect = scores['joint'] - max(scores['forward'], scores['backward'])
        for z in itertools.product((-1, 1), repeat=4):
            # Physical state is z in whitened coordinates; h = diag(a) z.
            h = [x*y for x, y in zip(a, z)]
            lam = b[:]
            invariant = dot(h, lam)
            spectrum = sorted(k)
            for _ in range(8):
                h, lam = rotate(h), rotate(lam)
                p, w = rotate(p), rotate(w)
                assert dot(h, lam) == invariant
                assert sorted(x*y for x, y in zip(p, w)) == spectrum
                checks += 2
            for i in range(4):
                removed = [v if j != i else 0 for j, v in enumerate(z)]
                assert dot(removed, removed) == 3
                assert sum((a[j]*b[j]*removed[j])**2 for j in range(4)) == total-k[i]
                checks += 2
        roots.append(dict(unit_id=f'blc01-dev-{root:03}', a=a, b=b,
                          choices=choices, scores={x:str(y) for x,y in scores.items()},
                          paired_effect=str(effect), sham_pairs=shams,
                          sham_effects=[str(Fraction(k[i]-k[j],total)) for i,j in shams]))
    # Counterexample: derivative of x^2 at 0 vanishes; a finite change to 1 changes output.
    assert 0**2 != 1**2 and 2*0 == 0
    means = {name: float(sum(Fraction(r['scores'][name]) for r in roots)/len(roots))
             for name in ('forward','backward','joint')}
    spec = dict(schema_version=1, experiment_id='BLC-01-SYNTHETIC-DEV',
                independent_unit='independently seeded four-dimensional diagonal linear system',
                alpha='0.05', scientific_min_effect='0.08', target_effect='0.20',
                measurement_resolution='0', sham_quantile='0.95', sham_confidence='0.95',
                planned_comparisons=1, confirm_units_planned=64,
                pilot_from_development_only=True, heldout_sealed=False, units_independent=True,
                pilot=roots)
    return spec, dict(roots=len(roots), sign_states=len(roots)*16,
                      exact_assertions=checks+1, mean_retained_energy=means,
                      mean_gain_over_best_marginal=float(sum(Fraction(r['paired_effect']) for r in roots)/len(roots)),
                      strict_wins=sum(Fraction(r['paired_effect'])>0 for r in roots),
                      evidence='synthetic linear development only; no trained models')


if __name__ == '__main__':
    spec, summary = run()
    out = Path(__file__).resolve().parent
    (out/'pilot.json').write_text(json.dumps(spec, indent=2)+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
