"""Post-hoc audit of held-out label support in the exploratory multi-gym folds."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent.parent / 'outputs'
cross = base / 'q4-more-gym-crossfit-cpu'
source = base / 'q4-more-lens-pilot' / 'fit-captures.jsonl'
rows = [json.loads(line) for line in source.read_text().splitlines()]
folds = json.loads((cross / 'folds.json').read_text())['folds']
units = {(r['family'], r['root'], r['target_token']) for r in rows}
items = []
for fold_id, fold in enumerate(folds):
    test = {tuple(x) for x in fold}
    train = {u for u in units if u[:2] not in test}
    test_units = {u for u in units if u[:2] in test}
    global_labels = {u[2] for u in train}
    family_labels = defaultdict(set)
    for family, _, token in train:
        family_labels[family].add(token)
    scores = json.loads((cross / f'fold-{fold_id}-forward-scores.json').read_text())['rows']
    by_unit = defaultdict(list)
    for row in scores:
        unit = (row['family'], row['root'], row['target_token'])
        assert unit in test_units
        by_unit[unit].append(row['top1'])
    assert set(by_unit) == test_units
    for family, root, token in sorted(test_units):
        items.append({'fold': fold_id, 'family': family, 'root': root, 'target_token': token,
                      'seen_in_same_family': token in family_labels[family],
                      'seen_anywhere': token in global_labels,
                      'forward_mean_over_sites': mean(by_unit[(family, root, token)]),
                      'site_rows': len(by_unit[(family, root, token)])})
assert len({(x['family'], x['root']) for x in items}) == 45
assert len(items) == len(units)
families = {}
for family in sorted({x['family'] for x in items}):
    group = [x for x in items if x['family'] == family]
    families[family] = {'roots': len({x['root'] for x in group}), 'target_units': len(group),
                        'same_family_unseen_units': sum(not x['seen_in_same_family'] for x in group),
                        'globally_unseen_units': sum(not x['seen_anywhere'] for x in group)}
result = {'scope': 'Post-hoc descriptive label-support audit of previously exposed roots. A target unit is a distinct root/target token, with repeated sites collapsed. Training labels from other families do not imply transferable semantics. The cross-fit uses mixed CPU and CUDA backends; this is not a sealed test.',
          'root_count': 45, 'target_units': len(items),
          'same_family_unseen_units': sum(not x['seen_in_same_family'] for x in items),
          'globally_unseen_units': sum(not x['seen_anywhere'] for x in items),
          'by_family': families, 'units': items}
result['forward_by_same_family_support'] = {
    str(seen).lower(): {'target_units': len(group),
                        'mean_unit_accuracy_over_sites': mean(x['forward_mean_over_sites'] for x in group)}
    for seen in (True, False)
    for group in [[x for x in items if x['seen_in_same_family'] == seen]]}
(cross / 'LABEL_COVERAGE.json').write_text(json.dumps(result, indent=2) + '\n')
lines = ['# Held-out target label coverage', '', result['scope'], '',
         '| Family | Roots | Root/target units | Unseen in family training | Unseen in all training |',
         '| --- | ---: | ---: | ---: | ---: |']
for family, x in families.items():
    lines.append(f"| {family} | {x['roots']} | {x['target_units']} | {x['same_family_unseen_units']} | {x['globally_unseen_units']} |")
lines += ['', f"Total: {len(items)} root/target units across 45 roots; {result['same_family_unseen_units']} unseen in their family’s training data and {result['globally_unseen_units']} unseen anywhere in the fold’s training data.",
          '', f"The forward lens scored {result['forward_by_same_family_support']['true']['mean_unit_accuracy_over_sites']:.1%} averaged over {result['forward_by_same_family_support']['true']['target_units']} seen target units and {result['forward_by_same_family_support']['false']['mean_unit_accuracy_over_sites']:.1%} over {result['forward_by_same_family_support']['false']['target_units']} unseen target units. These are unit-weighted site averages, not the equal-root overall score. Support, family, fold and difficulty differ, so this comparison cannot identify a cause.",
          '', 'This counts token identities, not semantic labels; the same token can mean different things across gyms. Repeated activation sites are not independent examples. Tied valid actions and the fixed global roster remain limitations.']
(cross / 'LABEL_COVERAGE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({k: result[k] for k in ('root_count', 'target_units', 'same_family_unseen_units', 'globally_unseen_units')}))
