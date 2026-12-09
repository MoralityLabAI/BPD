"""TRN-09 exact CPU engineering fixture; never a native model adapter."""
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
import random
import sys
import unittest

N = 8
SITES = (17, 29, 41)
POS = 1
NAMES = ('main', 'messages', 'snapshots')
SUPPORTS = tuple(c for k in range(1, 4) for c in combinations(NAMES, k))
MODES = ('main_causal', 'bundle_causal', 'context_recompute')


def one(i):
    return tuple(int(j == i) for j in range(N))


def label(v):
    if len(v) != N or any(type(x) is not int or x not in (0, 1) for x in v) or sum(v) != 1:
        raise ValueError('not a toy one-hot vector')
    return v.index(1)


def sqdist(a, b):
    return sum((x-y)**2 for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class State:
    root: int
    site: int
    pos: int
    context: tuple
    rule: tuple
    fields: tuple

    def validate(self):
        if self.site not in SITES or self.pos != POS:
            raise ValueError('wrong site or position')
        label(self.context)
        if tuple(sorted(self.rule)) != tuple(range(N)) or len(self.fields) != 3:
            raise ValueError('invalid state layout')
        for field in self.fields:
            if len(field) != 3:
                raise ValueError('invalid token count')
            for vector in field:
                label(vector)


def fixture(root, site, side):
    rng = random.Random(390900 + root)
    rule = list(range(N)); rng.shuffle(rule)
    a, b = rng.sample(range(N), 2)
    x = (a, b)[side]
    field = (one((root+2) % N), one(x), one((root+3) % N))
    return State(root, site, POS, one(x), tuple(rule), (field, field, field))


def aligned(host, donor):
    host.validate(); donor.validate()
    if (host.root, host.site, host.pos, host.rule) != (donor.root, donor.site, donor.pos, donor.rule):
        raise ValueError('unaligned capture')


def support_indices(support):
    if support not in SUPPORTS and support != ():
        raise ValueError('invalid or duplicate support')
    return tuple(NAMES.index(name) for name in support)


def transport(host, donor, support):
    aligned(host, donor)
    ids = support_indices(support)
    fields = tuple(tuple(donor.fields[i][p] if i in ids and p == POS else v
                         for p, v in enumerate(field)) for i, field in enumerate(host.fields))
    return replace(host, fields=fields)


def audit(host, source, delivered, support):
    aligned(host, source); aligned(host, delivered)
    ids = support_indices(support)
    if delivered.context != host.context:
        raise ValueError('recipient context changed')
    doses = []
    for i, field in enumerate(host.fields):
        for p, old in enumerate(field):
            wanted = source.fields[i][p] if i in ids and p == POS else old
            if delivered.fields[i][p] != wanted:
                raise ValueError('wrong value or off-support write')
        new = delivered.fields[i][POS]
        doses.append(sqdist(field[POS], new))
        if sqdist(new, (0,)*N) != sqdist(field[POS], (0,)*N):
            raise ValueError('radius mismatch')
    return tuple(doses)


def sham_source(host, donor):
    aligned(host, donor)
    # Match the actual vectors; the choice does not access answer labels or rule.
    allowed = [one(i) for i in range(N) if all(one(i) not in (h[POS], d[POS])
                for h, d in zip(host.fields, donor.fields, strict=True))]
    if not allowed:
        raise ValueError('no exact sham')
    v = random.Random(901000 + host.root*101 + host.site).choice(allowed)
    return replace(host, fields=tuple((f[0], v, f[2]) for f in host.fields))


def argmax(logits):
    return logits.index(max(logits))


def reads(state, mode):
    state.validate()
    main, message, snapshot = (label(f[POS]) for f in state.fields)
    direct = one(main)
    context_coda = state.context
    # A synthetic recurrence with three explicitly selectable causal mechanisms.
    # At the first remaining pass it chooses the routed concept, then propagates it.
    if mode == 'main_causal':
        routed = main
    elif mode == 'bundle_causal':
        routed = max(range(N), key=lambda i: ((main, message, snapshot).count(i), i == main))
    elif mode == 'context_recompute':
        routed = label(state.context)
    else:
        raise ValueError('unknown mode')
    remaining = len(SITES) - SITES.index(state.site)
    for _ in range(remaining-1):
        routed = label(one(routed))
    return {'direct': direct, 'context_coda': context_coda, 'native': one(state.rule[routed])}


def campaign():
    rows = []
    for root in range(8):
        for site in SITES:
            for side in (0, 1):
                h, d = fixture(root, site, side), fixture(root, site, 1-side)
                s = sham_source(h, d)
                hi, di = label(h.context), label(d.context)
                for support in ((), *SUPPORTS):
                    arms = [('clean', h)] if not support else [('self', h), ('donor', d), ('sham', s)]
                    delivered = {}
                    for arm, source in arms:
                        t = transport(h, source, support)
                        dose = audit(h, source, t, support)
                        delivered[arm] = dose
                        for mode in MODES:
                            logits = reads(t, mode)
                            gold = {'direct': di, 'context_coda': di, 'native': h.rule[di]}
                            host_gold = {'direct': hi, 'context_coda': hi, 'native': h.rule[hi]}
                            rows.append({'root': root, 'site': site, 'direction': side, 'mode': mode,
                                         'support': support, 'arm': arm, 'dose_squared': dose,
                                         'logits': logits, 'donor_gold': gold, 'host_gold': host_gold,
                                         'donor_hits': {k: argmax(v) == gold[k] for k,v in logits.items()},
                                         'host_hits': {k: argmax(v) == host_gold[k] for k,v in logits.items()}})
                    if support and (delivered['donor'] != delivered['sham'] or any(delivered['self'])):
                        raise AssertionError('physical sham or self parity failed')
    return rows


class Contract(unittest.TestCase):
    def setUp(self):
        self.h, self.d = fixture(0, 29, 0), fixture(0, 29, 1)

    def test_wrong_site_position_root_rule(self):
        for d in (replace(self.d, site=41), replace(self.d, pos=0), replace(self.d, root=1),
                  replace(self.d, rule=tuple(reversed(self.d.rule)))):
            with self.assertRaises(ValueError): transport(self.h, d, NAMES)

    def test_duplicate_unknown_support(self):
        for names in (('main', 'main'), ('missing',)):
            with self.assertRaises(ValueError): transport(self.h, self.d, names)

    def test_wrong_position_context_donor_value(self):
        t = transport(self.h, self.d, ('main',))
        f = t.fields[0]; altered = replace(t, fields=((self.d.fields[0][POS], f[1], f[2]), *t.fields[1:]))
        for bad in (altered, replace(t, context=self.d.context), self.h):
            with self.assertRaises(ValueError): audit(self.h, self.d, bad, ('main',))

    def test_alias_and_self(self):
        t = transport(self.h, self.d, ('main',))
        self.assertEqual(t.fields[1:], self.h.fields[1:])
        for support in SUPPORTS:
            self.assertEqual(transport(self.h, self.h, support), self.h)
            self.assertEqual(audit(self.h, self.h, self.h, support), (0,0,0))

    def test_all_exact_shams(self):
        for root in range(8):
            for site in SITES:
                for side in (0,1):
                    h,d = fixture(root,site,side),fixture(root,site,1-side)
                    s=sham_source(h,d)
                    for support in SUPPORTS:
                        dose = tuple(2 if n in support else 0 for n in NAMES)
                        self.assertEqual(audit(h,d,transport(h,d,support),support),dose)
                        self.assertEqual(audit(h,s,transport(h,s,support),support),dose)

    def test_oracle_mechanisms_and_full_logits(self):
        rows=campaign()
        self.assertEqual(len(rows), 8*3*2*3*(1+7*3))
        for r in rows:
            names,arm,mode = r['support'],r['arm'],r['mode']
            donor = arm == 'donor'
            native = donor and (('main' in names and mode=='main_causal') or
                                (len(names)>=2 and mode=='bundle_causal'))
            self.assertEqual(r['donor_hits'], {'direct':donor and 'main' in names,
                                               'context_coda':False,'native':native})
            if arm in ('clean','self'):
                self.assertTrue(all(r['host_hits'].values()))
            self.assertTrue(all(len(v)==N and sum(v)==1 for v in r['logits'].values()))

    def test_replay(self):
        self.assertEqual(campaign(), campaign())


def main():
    rows = campaign()
    raw = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    summaries = []
    for mode in MODES:
        for support in (('main',), NAMES):
            for arm in ('donor','sham'):
                a=[r for r in rows if r['mode']==mode and r['site']==29 and r['support']==support and r['arm']==arm]
                summaries.append({'mode':mode,'support':support,'arm':arm,'n':len(a),
                                  'hits':{k:sum(r['donor_hits'][k] for r in a) for k in ('direct','context_coda','native')}})
    print(json.dumps({'evidence':'exact synthetic fixture only','native_roots':0,'fixture_roots':8,
                      'rows':len(rows),'rows_sha256':sha256(raw).hexdigest(),'summaries':summaries},indent=2))
    if len(sys.argv)==3 and sys.argv[1]=='--rows':
        with open(sys.argv[2],'wb') as f: f.write(raw)
    elif len(sys.argv)!=1:
        raise SystemExit('usage: toy_transport.py [--rows FILE]')


if __name__ == '__main__':
    if sys.argv[1:] == ['--test']:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        main()
