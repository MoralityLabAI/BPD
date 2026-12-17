"""BLC-07: isolated forward/reverse text-model development gym, stdlib only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import (HTTPRedirectHandler, ProxyHandler, Request, build_opener)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'blc05'))
import gym

ARMS = ('forward', 'causal', 'nuisance', 'patch', 'reverse', 'meet_yes', 'meet_no')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def requests(cases):
    """Keep arm, root, gold and case IDs private to the harness."""
    for c in cases:
        g, s, b = c['graph'], c['start'], c['boundary']
        t = gym.trace(g, s)
        bad = (t[-1] + 1 + int(digest(c['id']), 16) % (gym.N - 1)) % gym.N
        for arm in ARMS:
            if arm in ('forward', 'causal', 'nuisance'):
                graph = c[arm] if arm != 'forward' else g
                task = dict(task='forward', graph=graph, start=s)
                path = gym.trace(graph, s)
                expected = dict(answer=path[-1], trace=path[1:])
            elif arm == 'patch':
                task = dict(task='patch', graph=g, start=s, boundary=b, donor=c['donor'])
                expected = dict(answer=gym.gold(c)['patched_answer'])
            elif arm == 'reverse':
                task = dict(task='reverse', graph=g, target=t[-1])
                expected = dict(start=s, trace=t[:-1][::-1])
            else:
                target = t[-1] if arm == 'meet_yes' else bad
                task = dict(task='meet', graph=g, start=s, target=target, boundary=b)
                f, r = t[b], gym.inverse_trace(g, target)[b]
                expected = dict(forward=f, backward=r, match=f == r)
            yield dict(id=digest([c['id'], arm]), case_id=c['id'], arm=arm,
                       task=task, expected=expected)


INSTRUCTIONS = {
    'forward': 'Each row is a permutation indexed from zero. Starting at start, apply the rows in order. Return JSON {"answer": final node, "trace": [node after each row]}.',
    'patch': 'Apply rows in order from start. Immediately after the boundary-th row (boundary is one-indexed), replace the current node with donor. Return JSON {"answer": final node}.',
    'reverse': 'Starting at target, undo the rows in reverse order. For each row, find the unique index mapping to the current node. Return JSON {"start": recovered initial node, "trace": [node after each inverse row, including recovered start]}.',
    'meet': 'Compute the node after boundary rows from start, and independently undo the suffix from target to that boundary. Return JSON {"forward": first node, "backward": second node, "match": boolean equality}. Boundary is a count of rows.'
}


def prompt(task):
    return INSTRUCTIONS[task['task']] + '\nReturn only the requested JSON object.\n' + json.dumps(task, separators=(',', ':'))


def reference(task):
    """Structural control implemented separately from the gold trace helpers."""
    g = task['graph']
    def walk(rows, start):
        seq = []
        for row in rows:
            start = row[start]
            seq.append(start)
        return seq
    def undo(rows):
        return [[row.index(k) for k in range(gym.N)] for row in reversed(rows)]
    kind = task['task']
    if kind == 'forward':
        p = walk(g, task['start'])
        return dict(answer=p[-1], trace=p)
    if kind == 'reverse':
        p = walk(undo(g), task['target'])
        return dict(start=p[-1], trace=p)
    b = task['boundary']
    if kind == 'patch':
        p = walk(g[b:], task['donor'])
        return dict(answer=p[-1] if p else task['donor'])
    f = walk(g[:b], task['start'])[-1]
    p = walk(undo(g[b:]), task['target'])
    r = p[-1] if p else task['target']
    return dict(forward=f, backward=r, match=f == r)


def strict_json(raw):
    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise ValueError('duplicate JSON key')
            obj[k] = v
        return obj
    return json.loads(raw, object_pairs_hook=pairs)


def parse(raw, expected):
    obj = strict_json(raw)
    if not isinstance(obj, dict) or obj.keys() != expected.keys():
        raise ValueError('wrong response keys')
    for k, v in expected.items():
        p = obj[k]
        if type(v) is bool:
            valid = type(p) is bool
        elif type(v) is list:
            valid = type(p) is list and len(p) == len(v) and all(type(x) is int and 0 <= x < gym.N for x in p)
        else:
            valid = type(p) is int and 0 <= p < gym.N
        if not valid:
            raise ValueError('invalid field: ' + k)
    return obj


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_client(url, model, timeout, max_tokens):
    u = urlsplit(url)
    if u.scheme != 'http' or u.hostname not in ('127.0.0.1', '::1', 'localhost') or u.username or u.password or u.query or u.fragment or u.path != '/v1/chat/completions':
        raise ValueError('explicit loopback http://HOST:PORT/v1/chat/completions required')
    opener = build_opener(ProxyHandler({}), NoRedirect())
    def call(task):
        body = json.dumps(dict(model=model, messages=[dict(role='user', content=prompt(task))],
                               temperature=0, max_tokens=max_tokens, stream=False)).encode()
        with opener.open(Request(url, data=body, headers={'Content-Type': 'application/json'}), timeout=timeout) as r:
            data = r.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError('oversized response')
        obj = json.loads(data)
        msg = obj['choices'][0]['message']['content']
        if not isinstance(msg, str):
            raise ValueError('missing text content')
        usage = obj.get('usage') or {}
        tokens = {k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                  if type(usage.get(k)) is int and usage[k] >= 0}
        return msg, tokens
    return call


def evaluate(rows, call):
    """One attempt per request. Every error remains in the denominator."""
    receipts = []
    for q in rows:
        start = time.monotonic()
        r = {k: q[k] for k in ('id', 'case_id', 'arm')}
        r.update(status='error', output=None, usage={}, raw_sha256=None)
        try:
            raw, usage = call(q['task'])
            r.update(usage=usage, raw_sha256=hashlib.sha256(raw.encode()).hexdigest())
            r['output'] = parse(raw, q['expected'])
            r['status'] = 'ok'
        except Exception as exc:
            r['error_type'] = type(exc).__name__
            if isinstance(exc, HTTPError):
                r['http_status'] = exc.code
        r['elapsed_s'] = time.monotonic() - start
        receipts.append(r)
    return receipts


def summarize(rows, receipts):
    by_id = {r['id']: r for r in receipts}
    if len(by_id) != len(receipts) or set(by_id) != {q['id'] for q in rows} or len(rows) != len(by_id):
        raise ValueError('missing, duplicate or unexpected receipts')
    counts = {a: Counter(n=0, valid=0, exact=0, answer_exact=0, trace_steps=0, trace_total=0) for a in ARMS}
    groups = {}
    for q in rows:
        r = by_id[q['id']]; a = q['arm']; expected = q['expected']; p = r['output'] if r['status'] == 'ok' else None
        if r['case_id'] != q['case_id'] or r['arm'] != a:
            raise ValueError('receipt identity mismatch')
        if p is not None:
            p = parse(json.dumps(p), expected)
        c = counts[a]; c['n'] += 1; c['valid'] += p is not None; c['exact'] += p == expected
        key = 'answer' if 'answer' in expected else 'start' if 'start' in expected else 'match'
        c['answer_exact'] += p is not None and p[key] == expected[key]
        if 'trace' in expected:
            c['trace_total'] += len(expected['trace'])
            c['trace_steps'] += sum(x == y for x, y in zip(p['trace'], expected['trace'])) if p else 0
        groups.setdefault(q['case_id'], {})[a] = (p, expected)
    joint = Counter(n=len(groups), causal_both=0, nuisance_both=0, causal_change=0, nuisance_change=0,
                    recovery=0, corruption=0, unavailable_pairs=0, forward_reverse_both=0,
                    forward_reverse_agree=0, forward_reverse_agree_wrong=0, meet_both=0)
    for g in groups.values():
        if set(g) != set(ARMS):
            raise ValueError('incomplete arm group')
        f, fg = g['forward']; rev, rg = g['reverse']
        f_ok = f is not None and f['answer'] == fg['answer']
        for arm in ('causal', 'nuisance'):
            p, e = g[arm]; ok = p is not None and p['answer'] == e['answer']
            joint[arm + '_both'] += f_ok and ok
            joint[arm + '_change'] += f is not None and p is not None and f['answer'] != p['answer']
            joint['unavailable_pairs'] += f is None or p is None
            joint['recovery'] += f is not None and p is not None and not f_ok and ok
            joint['corruption'] += f is not None and p is not None and f_ok and not ok
        both = f == fg and rev == rg
        agree = f is not None and rev is not None and f['trace'][:-1] == rev['trace'][-2::-1]
        joint['forward_reverse_both'] += both
        joint['forward_reverse_agree'] += agree
        joint['forward_reverse_agree_wrong'] += agree and not both
        joint['meet_both'] += all(g[a][0] == g[a][1] for a in ('meet_yes', 'meet_no'))
    usage = Counter(); known = Counter()
    for r in receipts:
        for k, v in r['usage'].items():
            usage[k] += v; known[k] += 1
    return dict(requests=len(rows), arms={a: dict(c) for a, c in counts.items()}, pairs=dict(joint),
                usage=dict(usage), usage_reported_requests=dict(known))


def write_jsonl(path, rows):
    with path.open('x') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('reference', 'local', 'export-train'), default='reference')
    p.add_argument('--seed', type=int, required=True); p.add_argument('--roots', type=int, default=1)
    p.add_argument('--count', type=int, default=16); p.add_argument('--split', choices=gym.DEPTHS, default='depth_dev')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--url'); p.add_argument('--model')
    p.add_argument('--max-requests', type=int, default=1024); p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--timeout', type=float, default=30)
    a = p.parse_args()
    if not (1 <= a.roots <= 256 and 1 <= a.count <= 1024 and 1 <= a.max_tokens <= 4096 and 0 < a.timeout <= 120):
        p.error('invalid bounded run parameters')
    if a.roots*a.count*len(ARMS) > a.max_requests:
        p.error('request budget exceeded')
    if a.mode == 'export-train' and a.split != 'train':
        p.error('training export requires train split')
    if a.mode == 'local' and (not a.url or not a.model):
        p.error('local mode requires explicit URL and model')
    call = local_client(a.url, a.model, a.timeout, a.max_tokens) if a.mode == 'local' else lambda t: (json.dumps(reference(t)), {})
    a.out.mkdir(parents=True, exist_ok=False)
    seen = set(); root_scores = []; all_rows = []; all_receipts = []; cases_all = []
    for i in range(a.roots):
        seed = a.seed + i
        cases = gym.sample(seed, a.split, a.count, seen); cases_all.extend(cases)
        rows = list(requests(cases)); random.Random(seed ^ 0xB1C07).shuffle(rows)
        all_rows.extend(rows)
        if a.mode != 'export-train':
            receipts = evaluate(rows, call); all_receipts.extend(receipts)
            root_scores.append(dict(seed=seed, **summarize(rows, receipts)))
    write_jsonl(a.out/'cases.jsonl', cases_all)
    if a.mode == 'export-train':
        write_jsonl(a.out/'sft.jsonl', (dict(id=q['id'], group=q['case_id'], split='train', arm=q['arm'],
            messages=[dict(role='user', content=prompt(q['task'])), dict(role='assistant', content=json.dumps(q['expected'], separators=(',', ':')))]) for q in all_rows))
    else:
        write_jsonl(a.out/'private_requests.jsonl', all_rows); write_jsonl(a.out/'receipts.jsonl', all_receipts)
        write_jsonl(a.out/'root_scores.jsonl', root_scores)
    manifest = dict(schema='blc07/dev/v1', mode=a.mode, split=a.split, seed=a.seed, roots=a.roots,
                    cases=len(cases_all), graph_hashes=len(seen), requests=len(all_rows), model=a.model,
                    evidence='structural_reference' if a.mode == 'reference' else 'verified_solver_labels' if a.mode == 'export-train' else 'exposed_text_model_development',
                    native_activations=False, confirmation=False, max_tokens=a.max_tokens, max_requests=a.max_requests, timeout_s=a.timeout,
                    source_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (('runner.py', Path(__file__)), ('blc05/gym.py', Path(gym.__file__)))},
                    files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.out.iterdir())})
    if root_scores:
        manifest['score'] = summarize(all_rows, all_receipts)
    (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
