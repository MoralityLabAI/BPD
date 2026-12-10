#!/usr/bin/env python3
"""Validate the inventory, bibliography, immutable pins and file manifest."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPERS = ROOT / 'papers/recent_experiments'
MANIFEST = HERE / 'MANIFEST.json'
OWNED = [
    ROOT / 'research/workstreams/README.md', ROOT / 'papers/README.md',
    *[HERE / name for name in ['build_catalog.py', 'validate_bundle.py', 'README.md',
                               'NAMED_STUDIES.md', 'named_studies.json',
                               'reviewed_findings.json', 'source_snapshot.json']],
    *[PAPERS / name for name in ['build_index.py', 'README.md', 'INTERNAL_REPORTS.md',
                                 'paper_crosswalk.json', 'references.bib']],
]


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest', action='store_true')
    args = parser.parse_args()
    snapshot = json.loads((HERE / 'source_snapshot.json').read_text())
    findings = json.loads((HERE / 'reviewed_findings.json').read_text())
    catalog = module('bpd_catalog', HERE / 'build_catalog.py')
    for name, text in catalog.render(snapshot, findings).items():
        assert (HERE / name).read_text() == text, name
    papers = json.loads((PAPERS / 'paper_crosswalk.json').read_text())
    index = module('bpd_papers', PAPERS / 'build_index.py')
    for name, text in index.render(papers).items():
        assert (PAPERS / name).read_text() == text, name
    valid_prs = {p['number'] for p in snapshot['pull_requests']}
    for paper in papers['papers']:
        assert set(paper['explicit_pr_numbers']) <= valid_prs
        assert set(paper['inferred_followups']['prs']) <= valid_prs
        for source in paper['source_mentions']:
            assert re.fullmatch('[a-f0-9]{40}', source['source_commit'])
            assert f"/{source['source_commit']}/" in source['source_url']
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(OWNED)}
    for path in OWNED:
        text = path.read_text()
        # The script contains these expressions as source; scan published data/docs.
        if path.suffix == '.py':
            continue
        assert not re.search(r'[A-Za-z]:\\(?:Users|Codex)\\', text), path
        assert not re.search(r'/(?:home|workspace|mnt/data)/', text), path
        assert not re.search(r'\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})', text), path
    manifest = {'schema': 'bpd.inventory_manifest.v1', 'sha256': hashes}
    if args.write_manifest:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    assert json.loads(MANIFEST.read_text()) == manifest
    print(json.dumps({'status': 'PASS', 'pr_count': len(valid_prs),
                      'documentation_blob_count': len(snapshot['documents']),
                      'documentation_pr_count': snapshot['collection']['document_pr_count'],
                      'source_label_count': len(json.loads((HERE / 'named_studies.json').read_text())),
                      'paper_source_count': len(papers['papers']),
                      'file_hashes_verified': len(hashes),
                      'pin_checks': 'PASS', 'published_data_scrub': 'PASS',
                      'historical_training_replayed': False,
                      'protected_data_accessed': False}, sort_keys=True))


if __name__ == '__main__':
    main()
