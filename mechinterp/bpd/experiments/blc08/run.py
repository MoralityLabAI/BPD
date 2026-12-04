"""BLC-08 development-only compact-state campaign, Python stdlib."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
URL = 'https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions'
SEED = 202612051800
ARMS = ('full', 'chunk', 'chunk_repeat', 'chunk_inverse')
DEPTHS = (8, 12, 16, 32)
CAPS = (512, 1024, 2048, 4096)
CHUNK = 4


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cases(roots, depths):
    seen = set()
    for root in range(SEED, SEED + roots):
        for depth in depths:
            rng = random.Random(f'blc08:{root}:{depth}')
            while True:
                graph = [rng.sample(range(8), 8) for _ in range(depth)]
                h = digest(graph)
                if int(h, 16) % 10 >= 8 and h not in seen:
                    break
            seen.add(h)
            yield dict(root=root, depth=depth, graph=graph, start=rng.randrange(8), graph_hash=h)


def solve(task):
    x = task['node']
    if task['direction'] == 'inverse':
        for row in reversed(task['rows']):
            x = row.index(x)
    else:
        for row in task['rows']:
            x = row[x]
    return x


def prompt(task):
    direction = ('Apply rows in order: replace the node with row[node].' if task['direction'] == 'forward'
                 else 'Undo rows in reverse order: replace the node with the index where the row equals node.')
    return ('Each row is a zero-indexed permutation of 0..7. ' + direction
            + ' Use only the necessary lookups in your scratchpad. Return only JSON {"answer": integer}.\n'
            + json.dumps(task, separators=(',', ':')))


def strict_answer(raw):
    def pairs(items):
        if len({k for k, _ in items}) != len(items):
            raise ValueError('duplicate keys')
        return dict(items)
    obj = json.loads(raw, object_pairs_hook=pairs)
    if type(obj) is not dict or set(obj) != {'answer'} or type(obj['answer']) is not int or not 0 <= obj['answer'] < 8:
        raise ValueError('invalid answer')
    return obj['answer']


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def transport(task, cap):
    payload = dict(model=MODEL, messages=[dict(role='user', content=prompt(task))],
                   temperature=0, max_tokens=cap, reasoning_effort=0.1)
    t = time.monotonic()
    result = dict(usage={}, answer=None, status='error', stop=False)
    try:
        req = Request(URL, data=json.dumps(payload).encode(), headers={
            'Authorization': 'Bearer ' + os.environ['TINKER_API_KEY'], 'Content-Type': 'application/json'})
        with build_opener(NoRedirect()).open(req, timeout=70) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('oversized body')
        result['body'] = raw.decode('utf-8', errors='replace')
        obj = json.loads(result['body'])
        if obj.get('model') != MODEL:
            result['stop'] = True
            raise ValueError('model identity mismatch')
        usage = obj.get('usage') or {}
        result['usage'] = {k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                           if type(usage.get(k)) is int and usage[k] >= 0}
        choice = obj['choices'][0]
        result['finish'] = choice.get('finish_reason')
        if result['usage'].get('completion_tokens', 0) > cap:
            result['stop'] = True
            raise ValueError('provider exceeded per-call completion cap')
        if result['finish'] != 'stop':
            raise ValueError('non-stop completion')
        result['answer'] = strict_answer(choice['message']['content'])
        result['status'] = 'ok'
    except HTTPError as exc:
        result.update(http_status=exc.code, body=exc.read(2_000_000).decode('utf-8', errors='replace'),
                      stop=exc.code in (401, 402, 403, 429), error='HTTPError')
    except Exception as exc:
        result['error'] = type(exc).__name__
    result['latency_s'] = time.monotonic() - t
    return result


def reference(task, cap):
    return dict(status='ok', answer=solve(task), usage={}, stop=False, latency_s=0., finish='stop')


def planned_calls(depth, arm):
    return 1 if arm == 'full' else math.ceil(depth / CHUNK) * (1 if arm == 'chunk' else 2)


def evaluate(case, arm, budget, call):
    """The inference path never receives gold answers; compare only after completion."""
    graph, x = case['graph'], case['start']
    rows = [graph] if arm == 'full' else [graph[i:i+CHUNK] for i in range(0, len(graph), CHUNK)]
    n = planned_calls(len(graph), arm)
    per_call, remainder = divmod(budget, n)
    receipts = []
    stop = False

    def ask(task):
        nonlocal stop
        i = len(receipts)
        cap = per_call + int(i < remainder)
        r = call(task, cap, i)
        receipts.append(dict(r, cap=cap, task=task))
        stop = stop or r.get('stop', False)
        return r['answer'] if r['status'] == 'ok' and not stop else None

    failure = None
    for block in rows:
        task = dict(direction='forward', rows=block, node=x)
        y = ask(task)
        if y is None:
            failure = 'forward_failure'
            break
        if arm in ('chunk_repeat', 'chunk_inverse'):
            inverse = arm == 'chunk_inverse'
            check = dict(direction='inverse', rows=block, node=y) if inverse else task
            z = ask(check)
            if z is None or z != (x if inverse else y):
                failure = 'check_failure'
                break
        x = y
    target = solve(dict(direction='forward', rows=graph, node=case['start']))
    complete = failure is None
    totals = {k: sum(r['usage'][k] for r in receipts) if all(k in r.get('usage', {}) for r in receipts) else None
              for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    return dict(root=case['root'], depth=len(graph), graph_hash=case['graph_hash'], arm=arm, budget=budget,
                exact=complete and x == target, accepted=complete, answer=x if complete else None,
                target=target, failure=failure, stop=stop, calls=len(receipts), planned_calls=n,
                assigned_cap=sum(r['cap'] for r in receipts), capped=sum(r.get('finish') == 'length' for r in receipts),
                usage=totals, latency_s=sum(r['latency_s'] for r in receipts), receipts=receipts)


def summarize(results, planned):
    groups = defaultdict(list)
    for r in results:
        groups[(r['depth'], r['budget'], r['arm'])].append(r)
    out = []
    for (depth, budget, arm), rows in sorted(groups.items()):
        exact = sum(r['exact'] for r in rows)
        accepted = sum(r['accepted'] for r in rows)
        total = sum(r['usage']['total_tokens'] for r in rows) if all(r['usage']['total_tokens'] is not None for r in rows) else None
        out.append(dict(depth=depth, budget=budget, arm=arm, n=len(rows), exact=exact, accepted=accepted,
                        false_accepts=accepted-exact, calls=sum(r['calls'] for r in rows),
                        capped=sum(r['capped'] for r in rows), total_tokens=total,
                        tokens_per_exact=total/exact if total is not None and exact else None,
                        cost_complete=total is not None))
    return dict(planned_cells=planned, recorded_cells=len(results), complete=len(results) == planned, groups=out)


def append(path, obj):
    with path.open('a') as f:
        f.write(json.dumps(obj, separators=(',', ':')) + '\n')
        f.flush()
        os.fsync(f.fileno())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('reference', 'inkling'), default='reference')
    p.add_argument('--roots', type=int, default=8)
    p.add_argument('--depths', nargs='+', type=int, choices=DEPTHS, default=list(DEPTHS))
    p.add_argument('--caps', nargs='+', type=int, choices=CAPS, default=list(CAPS))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-requests', type=int, default=0, help='cumulative API attempt ceiling; required for Inkling')
    p.add_argument('--rps', type=float, default=.5)
    a = p.parse_args()
    if not 1 <= a.roots <= 64 or not 0 < a.rps <= 1 or len(set(a.depths)) != len(a.depths) or len(set(a.caps)) != len(a.caps):
        p.error('invalid roots, rate or repeated grid dimensions')
    if a.backend == 'inkling' and (a.max_requests <= 0 or not os.getenv('TINKER_API_KEY')):
        p.error('Inkling requires TINKER_API_KEY and positive --max-requests')
    a.out.mkdir(parents=True, exist_ok=True)
    config = dict(backend=a.backend, roots=a.roots, depths=a.depths, caps=a.caps, seed=SEED, chunk=CHUNK, model=MODEL,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    lock = a.out/'config.json'
    if lock.exists() and json.loads(lock.read_text()) != config:
        p.error('existing campaign configuration differs')
    lock.write_text(json.dumps(config, indent=2)+'\n')
    journal = a.out/'calls.jsonl'
    cells = a.out/'cells.jsonl'
    entries = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    started = {r['id']: r for r in entries if r['event'] == 'start'}
    ended = {r['id']: r['response'] for r in entries if r['event'] == 'end'}
    results = [json.loads(s) for s in cells.read_text().splitlines()] if cells.exists() else []
    done = {r['id'] for r in results}
    last = 0.
    halt = False
    all_cases = list(cases(a.roots, a.depths))
    planned = len(all_cases)*len(a.caps)*len(ARMS)
    for case in all_cases:
        grid = [(b, arm) for b in a.caps for arm in ARMS]
        random.Random(f"order:{case['root']}:{case['depth']}").shuffle(grid)
        for budget, arm in grid:
            cell_id = digest([config, case['graph_hash'], arm, budget])
            if cell_id in done:
                continue
            n = planned_calls(case['depth'], arm)
            remaining = sum(digest([cell_id, i]) not in started for i in range(n))
            if a.backend == 'inkling' and len(started)+remaining > a.max_requests:
                halt = True
                break

            def call(task, cap, i):
                nonlocal last
                cid = digest([cell_id, i])
                record = dict(event='start', id=cid, cell=cell_id, task=task, cap=cap)
                if cid in started:
                    if started[cid] != record:
                        raise RuntimeError('replay input mismatch')
                    return ended.get(cid, dict(status='error', answer=None, usage={}, stop=False, latency_s=0., error='unknown_interrupted_attempt'))
                if a.backend == 'inkling':
                    time.sleep(max(0., 1/a.rps-(time.monotonic()-last)))
                append(journal, record)
                started[cid] = record
                last = time.monotonic()
                response = (reference if a.backend == 'reference' else transport)(task, cap)
                append(journal, dict(event='end', id=cid, response=response))
                ended[cid] = response
                return response

            row = dict(evaluate(case, arm, budget, call), id=cell_id)
            append(cells, row)
            results.append(row)
            done.add(cell_id)
            if row['stop']:
                halt = True
                break
        if halt:
            break
    summary = summarize(results, planned)
    (a.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(dict(planned=planned, recorded=len(results), attempts=len(started), complete=summary['complete']), indent=2))
    return 0 if summary['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
