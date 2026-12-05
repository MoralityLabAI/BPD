"""BPD-CL-01 Stage 0: audit externally generated greedy token receipts."""
import argparse
import hashlib
import json
import unittest
from collections import Counter, defaultdict

OLD, NEW = 384, 1536
IDENTITY = ('checkpoint_sha256', 'tokenizer_sha256', 'runner_sha256', 'decode_config')


def index(rows, cap):
    out = {}
    for r in rows:
        key = r['root_id']
        if not isinstance(key, str) or not key or key in out:
            raise ValueError('invalid or duplicate root ID')
        if not isinstance(r['family'], str) or not r['family']:
            raise ValueError('invalid family')
        for field in ('prompt_sha256', *IDENTITY[:3]):
            s = r[field]
            if not isinstance(s, str) or len(s) != 64 or any(c not in '0123456789abcdef' for c in s):
                raise ValueError(f'invalid hash: {field}')
        if r['decode_config'].get('do_sample') is not False or r['max_new_tokens'] != cap:
            raise ValueError('wrong cap or non-greedy generation')
        tokens = r['generated_token_ids']
        if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError('invalid generated token IDs')
        if r['stop_reason'] not in ('eos', 'cap') or len(tokens) > cap:
            raise ValueError('invalid termination')
        if r['stop_reason'] == 'cap' and len(tokens) != cap:
            raise ValueError('incomplete capped trace')
        if type(r['target']) is not int or (r['parsed_final'] is not None and type(r['parsed_final']) is not int):
            raise ValueError('invalid integer or parser result')
        out[key] = r
    return out


def manifest(original, eos_per_family=2):
    old = index(original, OLD)
    if len(old) != 768 or sum(r['stop_reason'] == 'cap' for r in old.values()) != 207:
        raise ValueError('expected 768 original roots and 207 cap events')
    cap = sorted(k for k, r in old.items() if r['stop_reason'] == 'cap')
    if sum(old[k]['parsed_final'] == old[k]['target'] for k in cap) != 3:
        raise ValueError('expected three correct-at-cap roots')
    eos = defaultdict(list)
    for k, r in old.items():
        if r['stop_reason'] == 'eos':
            eos[r['family']].append(k)
    controls = {f: sorted(keys, key=lambda k: (hashlib.sha256(('CL01-EOS:'+k).encode()).hexdigest(), k))[:eos_per_family]
                for f, keys in sorted(eos.items())}
    return {'cap_roots': cap, 'eos_controls_by_family': controls,
            'families_without_eos': sorted({r['family'] for r in old.values()}-set(eos))}


def correct(r):
    return r['parsed_final'] == r['target']


def audit(original, replay):
    plan = manifest(original)
    old, new = index(original, OLD), index(replay, NEW)
    selected = set(plan['cap_roots']) | {k for keys in plan['eos_controls_by_family'].values() for k in keys}
    if set(new) != selected:
        raise ValueError('replay must match frozen manifest exactly')
    final = dict(old)
    stats = defaultdict(Counter)
    for k, a in old.items():
        s = stats[a['family']]
        s['assigned'] += 1
        s['original_correct'] += int(correct(a))
        if k not in new:
            continue
        b = new[k]
        for field in (*IDENTITY, 'family', 'prompt_sha256', 'target'):
            if a[field] != b[field]:
                raise ValueError(f'{k}: changed {field}')
        x, y = a['generated_token_ids'], b['generated_token_ids']
        if y[:len(x)] != x:
            raise ValueError(f'{k}: prefix mismatch')
        if a['stop_reason'] == 'eos':
            if x != y or b['stop_reason'] != 'eos' or a['parsed_final'] != b['parsed_final']:
                raise ValueError(f'{k}: EOS control mismatch')
            s['eos_controls'] += 1
            continue
        final[k] = b
        s['cap_replays'] += 1
        s['added_tokens'] += len(y)-len(x)
        if b['stop_reason'] == 'cap':
            s['still_capped'] += 1
            s['still_capped_correct'] += int(correct(b))
        elif b['parsed_final'] is None:
            s['completed_malformed'] += 1
        elif correct(b):
            s['completed_correct'] += 1
        else:
            s['completed_wrong'] += 1
        s['wrong_to_correct'] += int(not correct(a) and correct(b))
        s['correct_to_wrong'] += int(correct(a) and not correct(b))
    for k, r in final.items():
        stats[r['family']]['extended_correct'] += int(correct(r))
    total = Counter()
    for s in stats.values():
        total.update(s)
    for key in ('completed_correct', 'completed_wrong', 'completed_malformed', 'still_capped',
                'still_capped_correct', 'wrong_to_correct', 'correct_to_wrong'):
        total.setdefault(key, 0)
    assert sum(total[k] for k in ('completed_correct', 'completed_wrong', 'completed_malformed', 'still_capped')) == 207
    return {'scope': 'receipt_audit_only', 'manifest': plan, 'total': dict(total),
            'families': {f: dict(s) for f,s in sorted(stats.items())},
            'original_accuracy': total['original_correct']/768, 'extended_accuracy':total['extended_correct']/768}


def fixture():
    old = []
    for i in range(768):
        capped = i < 207
        old.append({'root_id': str(i), 'family':str(i%6), 'prompt_sha256':hashlib.sha256(str(i).encode()).hexdigest(),
                    **dict.fromkeys(IDENTITY[:3], 'a'*64), 'decode_config':{'do_sample':False}, 'target':1,
                    'max_new_tokens':OLD,'stop_reason':'cap' if capped else 'eos',
                    'generated_token_ids':[4]*(OLD if capped else 2),'parsed_final':1 if i<3 or not capped else None})
    m = manifest(old)
    selected = set(m['cap_roots']) | {k for ks in m['eos_controls_by_family'].values() for k in ks}
    new = [dict(r,max_new_tokens=NEW,stop_reason='eos',parsed_final=1,
                generated_token_ids=r['generated_token_ids']+([9] if r['stop_reason']=='cap' else []))
           for r in old if r['root_id'] in selected]
    return old,new


class Tests(unittest.TestCase):
    def test_recovery(self):
        a,b = fixture()
        r = audit(a,b)
        self.assertEqual(r['total']['wrong_to_correct'],204)
        self.assertEqual(r['total']['cap_replays'],207)
        self.assertEqual(r['total']['assigned'],768)
        self.assertEqual(r['extended_accuracy'],1.)

    def test_prefix(self):
        a,b = fixture()
        b[0]['generated_token_ids'] = [5]+b[0]['generated_token_ids'][1:]
        with self.assertRaisesRegex(ValueError,'prefix mismatch'): audit(a,b)

    def test_missing(self):
        a,b = fixture()
        with self.assertRaisesRegex(ValueError,'manifest'): audit(a,b[:-1])

    def test_eos(self):
        a,b = fixture()
        b[-1]['generated_token_ids'] += [9]
        with self.assertRaisesRegex(ValueError,'EOS control'): audit(a,b)

    def test_categories(self):
        a,b = fixture()
        b[0]['parsed_final']=0
        b[1]['parsed_final']=None
        b[2].update(stop_reason='cap',generated_token_ids=[4]*NEW)
        r=audit(a,b)['total']
        self.assertEqual((r['completed_wrong'],r['completed_malformed'],r['still_capped'],r['correct_to_wrong']), (1,1,1,2))


def read(path):
    with open(path,encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original')
    p.add_argument('--replay')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        unittest.main(argv=['cap_replay'],verbosity=2)
    elif a.original:
        original=read(a.original)
        print(json.dumps(audit(original,read(a.replay)) if a.replay else manifest(original),indent=2))
    else:
        p.error('--original or --self-test required')
