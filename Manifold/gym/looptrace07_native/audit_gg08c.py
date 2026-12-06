"""Verify and independently replay an existing local GG-BPD-08C evidence tree."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True, help='GG-BPD-08C source directory')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    evidence = a.source/'evidence'
    manifest = evidence/'manifest.json'
    entries = json.loads(manifest.read_text(encoding='utf-8'))['files']
    for name, entry in entries.items():
        path = evidence/name
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise ValueError('evidence manifest mismatch: '+name)
    sys.path.insert(0, str(a.source))
    script = a.source/'audit_native.py'
    spec = importlib.util.spec_from_file_location('lt07_external_gg08c_audit', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.audit(evidence/'native-first', evidence/'native-replay')
    receipt = {'scope': 'offline replay of previously executed exposed-root native results; no new model calls',
               'source_commit': '7245e3fb19ef71880af07fe9c12daf4133ce6146',
               'manifest_sha256': sha(manifest), 'source_sha256': sha(script),
               'manifest_files_verified': len(entries), 'audit': result}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
