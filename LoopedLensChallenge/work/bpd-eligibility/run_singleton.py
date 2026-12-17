"""Run the frozen standalone singleton candidate on the authorized public dev prompts."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]
PREVIOUS = PROJECT.parents[1] / '2026-12-04/deadline-saturday-dec-5-7-59'
SOURCE = PROJECT / 'outputs/bpd-dev/singleton-l1-source'
RECEIPTS = PROJECT / 'outputs/bpd-dev'
WORK = PROJECT / 'work/bpd-eligibility'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = PREVIOUS / 'work/diagnostics/development/inputs'
    registration = json.loads((PROJECT / 'outputs/original-local-freeze.json').read_bytes())
    bank_sha = sha(data / 'questions.jsonl')
    assert bank_sha == registration['data']['development/inputs']
    freeze_path = RECEIPTS / 'singleton-freeze.json'
    archive_script = PREVIOUS / ('outputs/BPD/mechinterp/bpd/experiments/'
                                 'inkling_loop_lens/lens_ladder/score.py')
    freeze = {
        'model': 'thinkingmachines/Inkling-2-Mini',
        'public_development_prompt_sha256': bank_sha,
        'development_roots': 72,
        'singleton_visits': [11, 17, 23, 29, 35, 41],
        'native_late_visits': [44, 45, 46, 47],
        'singleton_state': 'pre-layer positional argument [0, read_position]; BF16; rebuild a length-one sequence with position 0 and an empty bank; native layers 18–23, final mix, norm and head',
        'archive_reference_sha256': sha(archive_script),
        'contest_checkout_commit': 'c595881e163230ac91a2503c9505d8c32b72a154',
        'source_sha256': {p.name: sha(p) for p in sorted(SOURCE.iterdir()) if p.is_file()},
        'source_ancestry': {'full_sequence_coda_lenses_sha256': sha(PROJECT / 'outputs/coda-source/lenses.py'),
                            'protocol_sha256': sha(RECEIPTS / 'protocol.md')},
        'capture': 'raw native top-10 ID ranking; standalone package additionally filters duplicates and unusable strings for format',
    }
    if freeze_path.exists():
        assert json.loads(freeze_path.read_bytes()) == freeze
    else:
        freeze_path.write_text(json.dumps(freeze, indent=2) + '\n', encoding='utf-8')
    if sys.argv[1:] == ['--freeze-only']:
        return
    assert not (RECEIPTS / 'singleton-ids.npz').exists()
    credential = Path(sys.argv[1])
    setting = next(line for line in credential.read_text().splitlines() if 'set_default_api_key(' in line)
    key = re.search(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b', setting).group()
    env = dict(os.environ)
    for variable in ('HF_TOKEN', 'OPENAI_API_KEY', 'OPENROUTER_API_KEY', 'TINKER_API_KEY'):
        env.pop(variable, None)
    run = WORK / 'singleton-run'
    run.mkdir(exist_ok=True)
    env.update(NDIF_API_KEY=key, NDIF_HOST='https://api.ndif.us', DATASET_NAME='development',
               MODEL_ID=freeze['model'], DATASET_PATH=str(data), OUTPUT_DIR=str(run),
               LLC_L1_TOKEN_IDS=str(run / 'singleton-ids.npz'),
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    python = PREVIOUS / 'work/starter/.venv/Scripts/python.exe'
    with subprocess.Popen([str(python), 'main.py'], cwd=SOURCE, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding='utf-8', errors='replace') as proc:
        for line in proc.stdout:
            print(line.replace(key, '[redacted]'), end='', flush=True)
        code = proc.wait()
    if code:
        sys.exit(code)
    archives = run / 'singleton-ids.npz'
    readouts = run / 'readouts.jsonl'
    assert len(readouts.read_bytes().splitlines()) == 72
    archives.replace(RECEIPTS / 'singleton-ids.npz')
    readouts.replace(RECEIPTS / 'singleton-package-readouts.jsonl')
    print('singleton-ids.npz SHA256', sha(RECEIPTS / 'singleton-ids.npz'), flush=True)


if __name__ == '__main__':
    main()
