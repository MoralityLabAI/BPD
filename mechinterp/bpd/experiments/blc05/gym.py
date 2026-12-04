"""BLC-05: dependency-free permutation reasoning gym; development splits only."""
import argparse
import hashlib
import json
import random
from pathlib import Path

N = 8
DEPTHS = {'train': (2, 3, 4), 'dev': (2, 3, 4), 'depth_dev': (5, 6)}


def graph_hash(graph):
    return hashlib.sha256(json.dumps(graph, separators=(',', ':')).encode()).hexdigest()


def split_ok(graph, split):
    bucket = int(graph_hash(graph), 16) % 10
    return len(graph) in DEPTHS[split] and (bucket < 8 if split == 'train' else bucket >= 8)


def trace(graph, start):
    out = [start]
    for p in graph:
        out.append(p[out[-1]])
    return out


def inverse_trace(graph, answer):
    out = [answer]
    for p in reversed(graph):
        out.append(p.index(out[-1]))
    return out[::-1]


def swap(graph, layer, a, b):
    edited = [list(p) for p in graph]
    edited[layer][a], edited[layer][b] = edited[layer][b], edited[layer][a]
    return edited


def sample(seed, split, count, seen=None):
    if split not in DEPTHS or count < 1:
        raise ValueError('development splits only; positive count required')
    rng = random.Random(seed)
    seen = set() if seen is None else seen
    out = []
    for i in range(count):
        while True:
            depth = DEPTHS[split][i % len(DEPTHS[split])]
            g = [rng.sample(range(N), N) for _ in range(depth)]
            s, layer = rng.randrange(N), rng.randrange(depth)
            t = trace(g, s)
            p = t[layer]
            others = [j for j in range(N) if j != p]
            a, b = rng.sample(others, 2)
            causal, nuisance = swap(g, layer, p, a), swap(g, layer, a, b)
            graphs = [g, causal, nuisance]
            hashes = [graph_hash(q) for q in graphs]
            if any(not split_ok(q, split) for q in graphs) or any(h in seen for h in hashes):
                continue
            seen.update(hashes)
            break
        c, u = trace(causal, s), trace(nuisance, s)
        assert c[-1] != t[-1] == u[-1]
        assert sum(x != y for x, y in zip(g[layer], causal[layer])) == 2
        assert sum(x != y for x, y in zip(g[layer], nuisance[layer])) == 2
        assert inverse_trace(g, t[-1]) == t
        boundary = layer + 1
        donor = c[boundary]
        patched = t[:boundary] + trace(g[boundary:], donor)
        assert patched[-1] == c[-1]
        out.append({'id': f'{split}:{seed}:{i}', 'graph': g, 'start': s,
                    'causal': causal, 'nuisance': nuisance, 'boundary': boundary,
                    'donor': donor})
    return out


def gold(case):
    g, s = case['graph'], case['start']
    t = trace(g, s)
    c, u = trace(case['causal'], s), trace(case['nuisance'], s)
    b = case['boundary']
    return {'answer': t[-1], 'trace': t[1:], 'causal_answer': c[-1],
            'nuisance_answer': u[-1], 'patched_answer': trace(g[b:], case['donor'])[-1]}


def score(cases, predictions):
    ids = {c['id'] for c in cases}
    if len(ids) != len(cases) or set(predictions) != ids or not ids:
        raise ValueError('prediction ids must match unique case ids exactly')
    sums = dict(exact=0, trace_exact=0, trace_steps=0, trace_total=0,
                causal_both=0, nuisance_both=0, causal_change=0, nuisance_change=0,
                patch_exact=0, recovery=0, corruption=0)
    for c in cases:
        p, y = predictions[c['id']], gold(c)
        for k in ('answer', 'causal_answer', 'nuisance_answer', 'patched_answer'):
            if type(p[k]) is not int or not 0 <= p[k] < N:
                raise ValueError('invalid categorical answer')
        tr = p['trace']
        if not isinstance(tr, list) or len(tr) != len(y['trace']) or any(type(v) is not int or not 0 <= v < N for v in tr):
            raise ValueError('invalid trace')
        ok = p['answer'] == y['answer']
        ca, nu = p['causal_answer'] == y['causal_answer'], p['nuisance_answer'] == y['nuisance_answer']
        sums['exact'] += ok
        sums['trace_exact'] += tr == y['trace']
        sums['trace_steps'] += sum(a == b for a, b in zip(tr, y['trace']))
        sums['trace_total'] += len(tr)
        sums['causal_both'] += ok and ca
        sums['nuisance_both'] += ok and nu
        sums['causal_change'] += p['answer'] != p['causal_answer']
        sums['nuisance_change'] += p['answer'] != p['nuisance_answer']
        sums['patch_exact'] += p['patched_answer'] == y['patched_answer']
        sums['recovery'] += (not ok and ca) + (not ok and nu)
        sums['corruption'] += (ok and not ca) + (ok and not nu)
    return {'n': len(cases), **sums}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    gen = sub.add_parser('generate'); gen.add_argument('--seed', type=int, required=True)
    gen.add_argument('--split', choices=DEPTHS, required=True); gen.add_argument('--count', type=int, default=128)
    gen.add_argument('--out', type=Path, required=True)
    ev = sub.add_parser('score'); ev.add_argument('--cases', type=Path, required=True)
    ev.add_argument('--predictions', type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == 'generate':
        cases = sample(args.seed, args.split, args.count)
        args.out.write_text(json.dumps(cases, indent=2)+'\n')
    else:
        print(json.dumps(score(json.loads(args.cases.read_text()), json.loads(args.predictions.read_text())), indent=2))


if __name__ == '__main__':
    main()
