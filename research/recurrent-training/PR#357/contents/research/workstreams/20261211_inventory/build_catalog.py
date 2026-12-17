#!/usr/bin/env python3
"""Rebuild the public inventory from its immutable metadata snapshot.

This renderer reads only source_snapshot.json and reviewed_findings.json.
It performs no network requests, training, evaluation or protected-data reads.
Refresh metadata through GitHub's paginated pulls and pulls/{n}/files APIs;
fetch only public Markdown/BibTeX blobs and verify their git object SHA.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = r"(?:BPD[-_])?(?:DORY-RLT-GPU|RLT-MAXIMIN|RLT-MUON-CPU|RLT-BALANCE|NAN-THETA|THETA-BPD|AUTH-BPD|RAM-BPD|SW-ROTATE|LDT-COMP|SDA-BPD|MOLT-BPD|PF-BPD|QMA-BPD|HCM-BPD|TRMP-GYM|FG-LDT|CAPSPIKE|LENS-CAT|INK-ATLAS|INK-BPD|TRN|MLT|LVMI|HB|HARNESS|GRADER|IKEY|FDN|CIM|NFM|BLC|CTC|SCCG|FUSE|AMM|ECA|EFD|SUB|OUT|CQ|NC|PD|SF|LT|CM|CA|RP|SGD|DT|ER|HAD|COG|COL|CV|FSI|BASIS|FLOOR|DGL|CURV|MD|SR|SLT|DISTILL|SAU-TRACE|SAU-BPD)"
CODE = re.compile(r"\b(" + PREFIX + r"[-_]?(\d{1,3})(?:[A-Z])?)(?:(?:\u2013|\u2014|[-/])(?:\d{1,3}))?\b")


def esc(value: str) -> str:
    return value.replace('|', '\\|').replace('\n', ' ').replace('\r', ' ')


def labels(text: str) -> list[str]:
    found = set()
    for match in CODE.finditer(text):
        raw = match.group(0).replace('_', '-')
        range_match = re.fullmatch(r'(.+?)(\d{1,3})[\u2013\u2014/](\d{1,3})', raw)
        if range_match and 0 < int(range_match[3]) - int(range_match[2]) <= 40:
            prefix, low, high = range_match.groups()
            found.update(prefix + str(i).zfill(len(low)) for i in range(int(low), int(high) + 1))
        else:
            found.add(raw)
    return sorted(found)


def validate(snapshot: dict) -> None:
    prs = snapshot['pull_requests']
    docs = snapshot['documents']
    assert len({r['number'] for r in prs}) == len(prs)
    assert len(prs) == snapshot['collection']['pulls_count']
    assert len({d['blob_sha'] for d in docs}) == len(docs)
    assert len(docs) == snapshot['collection']['documentation_blob_count']
    assert sum(len(r['changed_files']) for r in prs) == snapshot['collection']['changed_path_count']
    known = {d['blob_sha'] for d in docs}
    for row in prs:
        assert re.fullmatch('[0-9a-f]{40}', row['head_sha'])
        assert set(row['documentation_blob_shas']) <= known
        assert row['result_validation'] == 'not_replayed_in_this_inventory'
        assert bool(row['merged_commit_sha']) == bool(row['merged_at'])
    assert sum(bool(r['documentation_blob_shas']) for r in prs) == snapshot['collection']['document_pr_count']
    for doc in docs:
        assert doc['git_blob_verified']
        assert re.fullmatch('[0-9a-f]{64}', doc['sha256'])
        assert f"/{doc['source_commit']}/" in doc['source_url']
    assert not snapshot['collection']['protected_cohorts_accessed']


def render(snapshot: dict, findings: dict) -> dict[str, str]:
    validate(snapshot)
    prs = snapshot['pull_requests']
    docs = {d['blob_sha']: d for d in snapshot['documents']}
    counts = collections.Counter(r['status'] for r in prs)
    groups = collections.defaultdict(list)
    for row in prs:
        groups[row['workstream']].append(row)
    out = ['# BPD experiment and PR inventory', '',
           f"Snapshot: **{snapshot['snapshot_date']}**, based on `" + snapshot['base_commit'] + '`.', '',
           f"All **{len(prs)} PRs** returned by the repository listing are included: "
           f"**{counts['merged']} merged**, **{counts['open']} open**, and **{counts['closed']} closed without merge**. "
           f"The collection covers **{snapshot['collection']['changed_path_count']:,} changed-path entries** "
           f"and **{len(docs):,} distinct Markdown/BibTeX blobs**. "
           f"Documents were available for **{snapshot['collection']['document_pr_count']}/{len(prs)} PRs**. "
           'Each retrieved text was checked against its Git blob SHA.', '',
           'The numbered list below enumerates research campaigns and supporting PRs. A PR can contain multiple studies or successive audits. '
           '[Named study labels](NAMED_STUDIES.md) expand source headings and explicit ranges, while the immutable '
           '[source snapshot](source_snapshot.json) preserves every changed path and document source. '
           'Several labels refer to one study at different stages. They do not count independent experimental units.', '',
           'The collector inspected public source documents. It did not replay historical training, inspect protected cohorts, '
           'or certify reported numerical claims. GitHub merge state describes integration. Scientific status remains in each pinned report. '
           'The `github_test_merge_sha` field is kept separate from an actual merged commit.', '',
           '## Workstreams', '', '| Workstream | PRs |', '|---|---:|']
    for name, rows in sorted(groups.items()):
        out.append(f'| {name} | {len(rows)} |')
    for name, rows in sorted(groups.items()):
        out += ['', f'## {name}', '', '| PR | Campaign or supporting work | GitHub state | Source at recorded head |', '|---|---|---|---|']
        for row in rows:
            candidates = [docs[h] for h in row['documentation_blob_shas']]
            candidates.sort(key=lambda d: (0 if re.search(r'RESULT|REPORT', Path(d['path']).name, re.I) else 1, len(d['path'])))
            source = candidates[0] if candidates else None
            href = f"https://github.com/{snapshot['repository']}/tree/{row['head_sha']}"
            source_label = f"[head {row['head_sha'][:8]}]({href})"
            if source:
                source_label += f"; [{esc(Path(source['path']).name)}]({source['source_url']})"
            else:
                source_label += '; metadata and paths only'
            state = row['status'] + (' (draft)' if row['draft'] else '')
            out.append(f"| [#{row['number']}]({row['url']}) | {esc(row['title'])} | {state} | {source_label} |")
    out += ['', '## Reviewed findings for the operator gym', '',
            'These selections were read for benchmark design. Values are reported historical outcomes; this inventory supplies no new model score.', '',
            '| Source | Reported finding | Requirement for GoblinBench |', '|---|---|---|']
    for item in findings['findings']:
        out.append(f"| [{esc(item['label'])}]({item['source_url']}) | {esc(item['finding'])} | {esc(item['benchmark_requirement'])} |")
    out += ['', '## Rebuild and audit', '', '```sh',
            'python research/workstreams/20261211_inventory/build_catalog.py --check', '```', '',
            'The check validates PR coverage, source hashes, merged-state semantics, and deterministic generated output. '
            'It reads only this metadata bundle. `source_snapshot.json` deliberately omits PR bodies and retrieved document text. '
            'The retrieval ledger includes content hashes and immutable source URLs so another worker can repeat the public-document collection.', '',
            'To refresh, paginate `GET /repos/MoralityLabAI/BPD/pulls?state=all&per_page=100&page=N` until empty, '
            'then paginate `pulls/{number}/files` until empty for every PR. Preserve each head SHA before reading documents. '
            'Read added or changed `.md` and `.bib` files at that SHA, deduplicate by blob SHA, and verify '
            '`sha1(b"blob " + str(len(bytes)).encode() + b"\\0" + bytes)`. Keep private paths, secrets and protected datasets out of the snapshot.', '']
    studies = collections.defaultdict(lambda: {'prs': set(), 'sources': {}})
    for row in prs:
        for label in labels(row['title']):
            studies[label]['prs'].add(row['number'])
    for doc in docs.values():
        for label in labels(doc['heading']):
            studies[label]['prs'].update(doc['pr_numbers'])
            studies[label]['sources'][doc['source_url']] = doc['heading']
    study_lines = ['# Source-labelled studies', '',
                   f"The parser found **{len(studies)} distinct source labels** in PR titles and first document headings. "
                   'Ranges are expanded; aliases and historical stage names remain separate. These labels index experiments, protocols and audit stages. '
                   'The full PR inventory provides coverage for work without a numeric study label.', '',
                   '| Source label | PRs | Pinned document |', '|---|---|---|']
    study_json = []
    for label, item in sorted(studies.items()):
        numbers = sorted(item['prs'])
        links = ', '.join(f'[#{n}](https://github.com/{snapshot["repository"]}/pull/{n})' for n in numbers)
        sources = item['sources']
        source = next(iter(sorted(sources.items())), None)
        source_link = f'[{esc(source[1])}]({source[0]})' if source else 'PR title; see campaign index'
        study_lines.append(f'| `{label}` | {links} | {source_link} |')
        study_json.append({'source_label': label, 'pr_numbers': numbers, 'sources': sorted(sources)})
    return {'README.md': '\n'.join(out), 'NAMED_STUDIES.md': '\n'.join(study_lines) + '\n',
            'named_studies.json': json.dumps(study_json, indent=2) + '\n'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    snapshot = json.loads((HERE / 'source_snapshot.json').read_text())
    findings = json.loads((HERE / 'reviewed_findings.json').read_text())
    outputs = render(snapshot, findings)
    for filename, text in outputs.items():
        path = HERE / filename
        if args.check:
            if not path.exists() or path.read_text() != text:
                raise SystemExit(f'Generated file differs: {filename}')
        else:
            path.write_text(text)
    count = len(json.loads(outputs['named_studies.json']))
    print(json.dumps({'status': 'PASS', 'pull_requests': len(snapshot['pull_requests']),
                      'source_labels': count, 'source_documents': len(snapshot['documents']),
                      'historical_experiments_replayed': 0,
                      'snapshot_sha256': hashlib.sha256((HERE / 'source_snapshot.json').read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
