#!/usr/bin/env python3
"""Render the paper/source crosswalk from reviewed provenance metadata."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def safe(text: str) -> str:
    return text.replace('|', '\\|').replace('\n', ' ')


def render(data: dict) -> dict[str, str]:
    papers = data['papers']
    assert len({p['id'] for p in papers}) == len(papers)
    statuses = collections.Counter(p['metadata_status'] for p in papers)
    primary = sum(n for status, n in statuses.items() if status.startswith('primary_'))
    lines = ['# Papers and research sources linked to recent BPD work', '',
             f"Snapshot: **{data['snapshot_date']}**. **{len(papers)} records**, including "
             f"**{sum('arxiv_id' in p for p in papers)} arXiv identifiers**. Primary pages or primary search records "
             f"were checked for **{primary} records**. The remaining status is explicit in the table.", '',
             'The crosswalk joins citations found in 1,173 changed Markdown/BibTeX blobs across the 326-PR inventory with '
             'the existing manuscript bibliography. Citations can occur in inherited documents changed by a stacked PR. It keeps a separate field for inferred follow-ups. A source link '
             'records where an experiment got its question or method; it does not claim reproduction of that paper.', '',
             'Existing manuscripts and source reports are indexed in [INTERNAL_REPORTS.md](INTERNAL_REPORTS.md). '
             'The earlier [licensed literature manifest](../shared_weights_dark_fibers/literature/manifest.json) remains intact. '
             'This update adds canonical links and metadata, with no additional PDF copies.', '',
             '## Crosswalk', '',
             '| Paper or research source | Explicit PR links | Inferred follow-ups | Metadata check | Source evidence |',
             '|---|---|---|---|---|']
    bibliography = []
    for p in sorted(papers, key=lambda row: row.get('arxiv_id', 'z' + row['id'])):
        title = safe(p['title'])
        link = f"[{title}]({p['url']})" if p['url'] else title
        explicit = ', '.join(f'[#{{n}}](https://github.com/MoralityLabAI/BPD/pull/{{n}})'.format(n=n) for n in p['explicit_pr_numbers']) or 'Existing bibliography'
        inferred = ', '.join(f'[#{{n}}](https://github.com/MoralityLabAI/BPD/pull/{{n}})'.format(n=n) for n in p['inferred_followups']['prs']) or 'None recorded'
        source = p['source_mentions'][0]
        evidence = f"[{safe(source['path'])}]({source['source_url']})"
        lines.append(f"| {link} | {explicit} | {inferred} | `{p['metadata_status']}` | {evidence} |")
        if 'arxiv_id' in p:
            aid = p['arxiv_id']; key = 'bpd_arxiv_' + aid.replace('.', '_')
            clean_title = p['title'].replace('{', '\\{').replace('}', '\\}')
            bibliography.append('@misc{' + key + ',\n  title = {' + clean_title + '},\n  year = {20' + aid[:2] + '},\n  eprint = {' + aid + '},\n  archivePrefix = {arXiv},\n  url = {' + p['url'] + '},\n  note = {Metadata status: ' + p['metadata_status'].replace('_', '-') + '; experiment relation: explicit source citation}\n}')
    lines += ['', '## Inferred links and unresolved identities', '']
    for p in papers:
        inf = p['inferred_followups']
        if inf['reason']:
            lines.append(f"- **{p['title']}:** {inf['reason']}")
    lines += ['', 'The iKey studies name their inspiration without a unique paper identifier. Its identity stays unresolved. '
              'LoRAcles reached an OpenReview browser challenge during this pass. Some older bibliography entries still need '
              'a fresh primary metadata check. A topical match is insufficient to replace any of these sources.', '',
              '## Metadata corrections', '']
    for p in papers:
        if p.get('historical_title_aliases'):
            lines.append(f"- **{p['arxiv_id']}:** the current primary title is *{p['title']}*. The historical bibliography used " + '; '.join(f'*{t}*' for t in p['historical_title_aliases']) + '. Historical files are preserved.')
    lines += ['', '## Rebuild', '', '```sh', 'python papers/recent_experiments/build_index.py --check', '```', '',
              '[paper_crosswalk.json](paper_crosswalk.json) contains every citation occurrence, source commit and '
              'relation rationale. [references.bib](references.bib) provides an arXiv entry for each identifier; '
              'its notes retain the metadata status. Author lists remain in the JSON and primary pages so that partial '
              'metadata cannot silently become a complete bibliography claim.', '']
    return {'README.md': '\n'.join(lines), 'references.bib': '\n\n'.join(bibliography) + '\n'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = json.loads((HERE / 'paper_crosswalk.json').read_text())
    for name, content in render(data).items():
        path = HERE / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f'Generated file differs: {name}')
        else:
            path.write_text(content)
    print(json.dumps({'status': 'PASS', 'records': len(data['papers']),
                      'unresolved_identities': sum(p['metadata_status'] == 'unresolved' for p in data['papers'])}))


if __name__ == '__main__':
    main()
