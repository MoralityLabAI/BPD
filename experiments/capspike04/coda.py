"""CAPSPIKE-04: bounded candidate-index compiler and fresh stream contract."""
import hashlib
import json
import math

MAX_CANDIDATES = 64
MAX_TERMS = 12
MAX_Q = 8


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def feature(term):
    return {k: term[k] for k in ('op', 'rows', 'value')} | {'coeffs': term.get('coeffs', [])}


def candidate_packet(table, validator):
    """Bind IDs to an ordered, deduplicated, support/calibration-only table."""
    p = table['p']
    if type(p) is not int or p not in (5, 7):
        raise ValueError('unsupported modulus')
    rows, seen = [], set()
    for family in sorted(table['families']):
        for item in table['families'][family]:
            f = feature(item)
            validator({'terms': [dict(f, weight=1)]}, p)
            key = canonical(f)
            if key in seen:
                continue
            seen.add(key)
            stats = [float(item[k]) for k in ('sup_gap', 'cal_gap', 'cal_auc')]
            if not all(math.isfinite(x) for x in stats) or not 0 <= stats[-1] <= 1:
                raise ValueError('invalid candidate statistic')
            rows.append({'id': len(rows), 'feature': f, 'stats': stats})
    if len(rows) > MAX_CANDIDATES:
        raise ValueError('candidate budget exceeded')
    body = {'schema': 'capspike04-coda-v1', 'p': p, 'candidates': rows}
    return dict(body, table_sha256=digest(body))


def compile_ids(packet, selection, expected_sha, validator):
    """Selection is [[candidate_id, signed integer weight], ...]; [] abstains.

    The trusted harness, not generated text, binds expected_sha to the episode.
    An empty selection is a valid abstention; invalid selections raise.
    """
    body = {k: packet[k] for k in ('schema', 'p', 'candidates')}
    if packet['schema'] != 'capspike04-coda-v1' or digest(body) != expected_sha or packet['table_sha256'] != expected_sha:
        raise ValueError('candidate table identity mismatch')
    if not isinstance(selection, list) or len(selection) > MAX_TERMS:
        raise ValueError('invalid selection or term budget')
    rows = packet['candidates']
    if len(rows) > MAX_CANDIDATES or any(r['id'] != i for i, r in enumerate(rows)):
        raise ValueError('invalid candidate IDs')
    seen, terms = set(), []
    for pair in selection:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair):
            raise ValueError('expected integer ID and weight')
        i, q = pair
        if not 0 <= i < len(rows) or i in seen or q == 0 or abs(q) > MAX_Q:
            raise ValueError('invalid or repeated ID/weight')
        seen.add(i)
        terms.append(dict(rows[i]['feature'], weight=q))
    out = {'terms': terms}
    validator(out, packet['p'])  # includes original 36-node cap
    return out


def compact_analytical(program, p, validator, width=12, qmax=8):
    """Deterministic magnitude pruning + common-scale integer quantization.

    Compare ranking and utility after quantization; selection of width/qmax
    must use only training or calibration evidence. No query-based repair.
    """
    validator(program, p)
    if type(width) is not int or not 0 <= width <= MAX_TERMS or type(qmax) is not int or not 1 <= qmax <= MAX_Q:
        raise ValueError('unregistered compactness budget')
    terms = sorted(program['terms'], key=lambda t: (-abs(t['weight']), canonical(feature(t))))[:width]
    maximum = max((abs(t['weight']) for t in terms), default=0)
    quant = []
    for t in terms:
        q = round(qmax * t['weight'] / maximum) if maximum else 0
        if q:
            quant.append(dict(feature(t), weight=q))
    out = {'terms': quant}
    validator(out, p)
    return out


def encode_ids(packet, program, validator):
    """Require exact feature coverage; no silent substitution/drop for missing IDs."""
    validator(program, packet['p'])
    ids = {canonical(x['feature']): x['id'] for x in packet['candidates']}
    selection = []
    for t in program['terms']:
        key = canonical(feature(t)); q = t['weight']
        if key not in ids or type(q) is not int or not 0 < abs(q) <= MAX_Q:
            raise ValueError('program not representable by this table')
        selection.append([ids[key], q])
    compile_ids(packet, selection, packet['table_sha256'], validator)
    return selection


def fresh_stream(make_world, split, index, salt, repeats=5):
    """Use v2 query_start extension: same latent law, distinct query samples.

    Caller supplies an evaluator-owned development salt. Never open confirmation.
    """
    if split not in ('train', 'dev', 'transfer_mod', 'transfer_size', 'transfer_joint') or not 1 <= repeats <= 128:
        raise ValueError('development only, bounded repeats')
    base = make_world(split, index, salt=salt, query_start=0)
    seen = {digest(ex['task']) for ex in base['support'] + base['calibration']}
    episodes = []
    for rep in range(repeats):
        w = base if rep == 0 else make_world(split, index, salt=salt, query_start=4*rep)
        if any(w[k] != base[k] for k in ('root', 'family', 'support', 'calibration')) or len(w['query']) != 4:
            raise ValueError('latent-world contract changed')
        for ex in w['query']:
            h = digest(ex['task'])
            if h in seen:
                raise ValueError('duplicate query or label leakage')
            seen.add(h)
        episodes.append(dict(w, episode_id=f"{base['episode_id']}_rep{rep}", latent_root=base['root']))
    return episodes
