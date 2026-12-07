"""Register a separate adaptive, journalled CPU retry of exposed Relay case 5."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
work = root / 'work'
out = root / 'outputs/q4-long-relay-cpu'
if out.exists():
    raise FileExistsError('Relay output already exists; inspect before preparing again')
out.mkdir()
source_runner = (work / 'run_long_boolean_cpu.py').read_text()
replacements = {
    'outputs/q4-long-boolean-cpu\'': 'outputs/q4-long-relay-cpu\'',
    "SOURCE/'result-03.json'": "SOURCE/'result-05.json'",
    "'id':'boolean-inverse'": "'id':'relay-audit'",
    "reply['id']!='boolean-inverse'": "reply['id']!='relay-audit'",
    'Resume a journalled native CPU Q4 Boolean inverse engineering trace.': 'Resume a journalled native CPU Q4 Relay Audit engineering trace.',
}
for old, new in replacements.items():
    if old not in source_runner:
        raise ValueError(f'missing runner substitution {old}')
    source_runner = source_runner.replace(old, new)
runner = work / 'run_long_relay_cpu.py'
if runner.exists():
    raise FileExistsError(runner)
runner.write_text(source_runner, encoding='utf-8', newline='\n')
shell = (work / 'run_long_boolean_cpu_supervised.sh').read_text()
for old, new in [('codex-q4-long-boolean-cpu', 'codex-q4-long-relay-cpu'),
                 ('outputs/q4-long-boolean-cpu', 'outputs/q4-long-relay-cpu'),
                 ('run_long_boolean_cpu.py', 'run_long_relay_cpu.py')]:
    if old not in shell:
        raise ValueError(f'missing supervisor substitution {old}')
    shell = shell.replace(old, new)
shell_path = work / 'run_long_relay_cpu_supervised.sh'
if shell_path.exists():
    raise FileExistsError(shell_path)
shell_path.write_text(shell, encoding='utf-8', newline='\n')
source = root / 'outputs/q4-lens-engineering'
cases = json.loads((source / 'cases.json').read_text())
case = cases[5]
prior = json.loads((source / 'result-05.json').read_text())
assert prior['case'] == case and prior['stop'] == 'cap' and prior['oracle_pass'] is None
assert len(prior['reply']['prompt_ids']) + 3800 <= 4096
case_path = out / 'case.json'
case_path.write_text(json.dumps(case, indent=2) + '\n')
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()
base = json.loads((root / 'outputs/q4-long-boolean-cpu/registration.json').read_text())
base.update(schema='q4-long-relay-cpu-v1', case_sha256=sha(case_path),
            source_gpu_result_sha256=sha(source / 'result-05.json'), runner_sha256=sha(runner),
            scope='Adaptive longer retry of an exposed Relay Audit engineering case previously capped at 2048 on CUDA. CPU-native Q4 backend and 4096 context differ; no BF16 or same-backend equivalence claim. Capped output is unresolved.')
(out / 'registration.json').write_text(json.dumps(base, indent=2) + '\n')
print(json.dumps({'case_index': 5, 'prior_prompt_tokens': len(prior['reply']['prompt_ids']),
                  'cap': base['generation_cap'], 'context': base['context'],
                  'runner_sha256': base['runner_sha256']}))
