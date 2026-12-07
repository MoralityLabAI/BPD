"""Count elementary library overlap under bit and operator relabeling."""
import itertools
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / 'work/BPD-lens/tournament/storyworld_sae'))
from phase2.lens_native_semantics import bit_orders, inverse

def canonical(library):
    candidates = []
    for order in bit_orders():
        undo = inverse(order)
        candidates.append(tuple(sorted(tuple(order[op[undo[j]]] for j in range(8)) for op in library)))
    return min(candidates)

def canonical_program(root):
    candidates = []
    for order in bit_orders():
        undo = inverse(order)
        ops = [tuple(order[op[undo[j]]] for j in range(8)) for op in root['library']]
        ranked = tuple(sorted(ops))
        word = tuple(ranked.index(ops[i]) for i in root['word'])
        candidates.append((ranked, word))
    return min(candidates)

train = json.loads((root/'outputs/q4-boolean-semantic-gym/roots.json').read_text())
explore_path = root/'outputs/q4-boolean-exploratory-roots/roots.json'
explore = json.loads(explore_path.read_text())
for item in train + explore:
    for permutation in itertools.permutations(range(3)):
        remapped = {'library':[item['library'][i] for i in permutation],
                    'word':[permutation.index(i) for i in item['word']]}
        assert canonical(item['library']) == canonical(remapped['library'])
        assert canonical_program(item) == canonical_program(remapped)
train_groups = {canonical(x['library']) for x in train}
explore_groups = {canonical(x['library']) for x in explore}
ops = []
for target in range(3):
    ops.append(tuple(x^(1<<target) for x in range(8)))
    for source in range(3):
        if target != source:
            ops.append(tuple(x^(((x>>source)&1)<<target) for x in range(8)))
universe = {canonical(combo) for combo in itertools.combinations(ops, 3)}
assert train_groups <= universe and explore_groups <= universe
result = {'scope':'Post-hoc equivalence of unordered operation libraries under bit relabeling and bit-complement conjugations. It ignores instruction ordering and program word, so it is a library-overlap diagnostic, not proof that complete tasks or prompts are identical. Original registered canonical IDs preserve operation order.',
          'possible_unordered_classes':len(universe), 'training_roots':len(train),
          'training_unordered_classes':len(train_groups), 'exploratory_roots':len(explore),
          'exploratory_unordered_classes':len(explore_groups),
          'shared_unordered_classes':len(train_groups & explore_groups),
          'exploratory_roots_in_training_class':sum(canonical(x['library']) in train_groups for x in explore),
          'classes_unused_by_these_two_panels':len(universe-(train_groups|explore_groups)),
          'caveat':'Unused here does not mean available: other registered, reserved, or exposed cohorts are not included in this count.'}
train_programs = {canonical_program(x) for x in train}
explore_programs = {canonical_program(x) for x in explore}
result['program_word_audit'] = {
    'scope':'Canonical library plus ordered program word under the same relabelings and operation renumbering. Includes all starts, but treats differently rendered prompts as equivalent structural problems; it is not a claim of identical text or activations.',
    'training_classes':len(train_programs), 'exploratory_classes':len(explore_programs),
    'shared_classes':len(train_programs & explore_programs),
    'exploratory_roots_in_training_class':sum(canonical_program(x) in train_programs for x in explore),
    'operator_renumbering_self_check':'All six operator reorderings and remapped words agree for every one of the 24 exposed roots.'}
out=root/'outputs/q4-boolean-exploratory-readout/UNORDERED_LIBRARY_AUDIT.json'
out.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
