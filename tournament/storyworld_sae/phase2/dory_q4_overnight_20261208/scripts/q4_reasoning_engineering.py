"""Fresh engineering retry allowing reasoning before a final answer line."""
import json
import sys
import q4_engineering as base
import q4_reduced_engineering as reduced

OUT = base.ROOT.parent / 'outputs' / 'q4-reasoning-engineering'
OLD = ' Give only the answer, exactly one line in the form ANSWER: <state or choice>. Do not add any other text.'
NEW = ' Explain your reasoning briefly, then put ANSWER: <state or choice> alone on the final line.'

def register():
    reduced.OUT = OUT
    reduced.register()
    path = OUT / 'cases.json'
    cases = json.loads(path.read_text(encoding='utf8'))
    for case in cases:
        if not case['prompt'].endswith(OLD):
            raise ValueError('unexpected reduced prompt')
        case['prompt'] = case['prompt'][:-len(OLD)] + NEW
    path.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    spec_path = OUT / 'registration.json'
    spec = json.loads(spec_path.read_text(encoding='utf8'))
    spec.update(schema='dory-q4-reasoning-engineering-v1', cases_sha256=base.digest(path),
                changes='Fresh permutation and Relay Audit engineering roots; one-edit Boolean root is reused; reasoning allowed and ANSWER required on final line.',
                scope='Engineering retry after an exposed failure. No independent efficacy, original Boolean depth, lens, or mechanism claim.')
    spec_path.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print('registered reasoning-allowed retry',flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'register': register()
    elif sys.argv[1] == 'run':
        base.DEST = OUT
        base.run()
    else: raise ValueError('expected register or run')
