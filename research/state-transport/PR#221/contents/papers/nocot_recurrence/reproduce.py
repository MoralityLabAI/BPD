"""Reproduce the yellow paper's new development analyses without running a model.

Use Python 3.11+ and Matplotlib. In the paper directory, run
    python reproduce.py PATH/TO/nocot_recurrence_02/evidence PATH/TO/ARCHIVES

Use LoopedTransformers revision de40bc426674c75c18dfc265a17af8d74c71890f.
Download the four original ZIPs listed in ARCHIVE_IDS using the corresponding
URLs in evidence/artifacts.json. Name them github-actions-artifact-ID.zip
anywhere under PATH/TO/ARCHIVES. Pass --output-dir DIR for a separate replay.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ARCHIVE_IDS = {
    'gaoxin492': ('15660712957', '15663115803'),
    'yagizdevre': ('15660208668', '15662840734'),
}
DEPTHS = (1, 2, 3, 4, 6, 8, 16)
CELL_ARMS = ('dense', 'reconstruction', 'sham', 'bpd_keep', 'rand_keep', 'svd_keep',
             'ablate', 'random_ablate', 'reset_high', 'reset_low')


def checked_zip(directory, registry, artifact_id):
    path = next(directory.rglob(f'github-actions-artifact-{artifact_id}.zip'), None)
    if path is None:
        raise FileNotFoundError(f'Missing artifact {artifact_id} from {registry[artifact_id]["url"]}')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if f'sha256:{digest}' != registry[artifact_id]['digest']:
        raise ValueError(f'ZIP digest differs from the pinned registry for {path}')
    return ZipFile(path)


def sudoku_audit(evidence, archives, output):
    registry = {str(r['id']): r for r in json.loads((evidence / 'artifacts.json').read_text())}
    counts = []
    common_roots = None
    for checkpoint, (dense_id, factor_id) in ARCHIVE_IDS.items():
        with checked_zip(archives, registry, dense_id) as dense_zip:
            records = [r for r in json.loads(dense_zip.read('capture.json'))['development']
                       if r['arm'] == 'dense']
        with checked_zip(archives, registry, factor_id) as factor_zip:
            for member in ('selection', 'ablation', 'state', 'structure'):
                records.extend(json.loads(line) for line in factor_zip.read(f'{member}.jsonl').splitlines())

        rows = {(r['arm'], r['depth'], r['root']): r for r in records}
        roots = sorted({r['root'] for r in records})
        assert len(roots) == 16 and len(rows) == len(records)
        assert common_roots is None or roots == common_roots
        common_roots = roots
        repaired = corrupted = same_grid = changed_digits = 0
        for board in roots:
            first = rows['dense', 1, board]
            second = rows['dense', 2, board]
            target = second['target']
            assert board.count('.') == 42 and len(board) == 81
            assert all(clue == '.' or clue == gold for clue, gold in zip(board, target, strict=True))
            for clue, gold, early, late in zip(board, target, first['prediction'], second['prediction'], strict=True):
                repaired += clue == '.' and early != gold and late == gold
                corrupted += early == gold and late != gold
            for depth in DEPTHS:
                assert rows['dense', depth, board]['prediction'] == rows['sham', depth, board]['prediction']
                raw = rows['bpd_keep', depth, board]['prediction']
                scaled = rows['rescaled_keep', depth, board]['prediction']
                same_grid += raw == scaled
                differences = sum(a != b for a, b in zip(raw, scaled, strict=True))
                if differences:
                    print(f'{checkpoint} rescale at R{depth}: {differences} digit(s), '
                          f'exact before/after {raw == target}/{scaled == target}')
                changed_digits += differences
            board_hash = hashlib.sha256(board.encode()).hexdigest()
            for arm, depth in [('dense', 1), *((arm, 2) for arm in CELL_ARMS)]:
                row = rows[arm, depth, board]
                assert row['target'] == target
                svd = rows['svd_keep', depth, board]
                assert svd['target'] == target
                blanks = clues = gains = losses = 0
                for clue, gold, digit, svd_digit in zip(board, target, row['prediction'], svd['prediction'], strict=True):
                    if clue == '.':
                        blanks += digit == gold
                        gains += digit == gold and svd_digit != gold
                        losses += digit != gold and svd_digit == gold
                    else:
                        clues += digit == gold
                assert (blanks + clues == 81) == row['correct']
                counts.append((checkpoint, board_hash, arm, depth, int(row['correct']), blanks, clues, gains, losses))
        total_grids = len(roots) * len(DEPTHS)
        print(f'{checkpoint}: R1 to R2 repaired {repaired} blanks, corrupted {corrupted} correct digits. '
              f'Rescaled grids identical {same_grid}/{total_grids}, changed digits {changed_digits}.')
    with (output / 'sudoku-cell-counts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('checkpoint', 'board_sha256', 'arm', 'depth', 'exact', 'blanks_correct_of_42',
                         'clues_correct_of_39', 'blank_gains_vs_svd_same_depth', 'blank_losses_vs_svd_same_depth'))
        writer.writerows(sorted(counts))


def depth_and_rank(evidence, output):
    def selected(row):
        return row['checkpoint'] == 'SLM/compress/compute' and row['seed'] == '163'

    with (evidence / 'cells.csv').open() as stream:
        cells = {(r['arm'], int(r['depth'])): r for r in csv.DictReader(stream) if selected(r)}
    dense, keep = cells['dense', 3], cells['bpd_keep', 3]
    assert all(int(r['n']) == 64 for r in cells.values())
    cost_ratio = float(keep['median_core_matmul_flops']) / float(dense['median_core_matmul_flops'])
    cutoff = math.ceil(int(dense['correct']) * cost_ratio)
    yield_ratio = int(keep['correct']) / int(dense['correct']) / cost_ratio
    with gzip.open(evidence / 'paired-observations.csv.gz', 'rt') as stream:
        transitions = {(r['root_sha256'], int(r['budget'])): int(r['correct']) for r in csv.DictReader(stream)
                       if selected(r) and r['arm'] == 'dense'}
    roots = {root for root, _ in transitions}
    assert len(roots) == 64
    for start, finish in ((1, 3), (3, 4)):
        deltas = [transitions[root, finish] - transitions[root, start] for root in roots]
        print(f'Dense R{start} to R{finish}: {deltas.count(1)} repairs, {deltas.count(-1)} regressions.')
    print(f'Rank-eight break-even {cutoff}/64. BPD/dense correct answers per core FLOP {yield_ratio:.3f}.')

    colors = {'ink': '#162e38', 'dense': '#115269', 'bpd': '#ac7111', 'muted': '#637780', 'grid': '#d6dfe1'}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': colors['ink'],
                         'axes.labelcolor': colors['ink'], 'xtick.color': colors['muted'],
                         'ytick.color': colors['muted'], 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False}):
        fig, (depth_ax, rank_ax) = plt.subplots(1, 2, figsize=(8.3, 2.85), gridspec_kw={'width_ratios': [1.22, 1]})
        fig.subplots_adjust(left=.07, right=.98, bottom=.22, top=.82, wspace=.44)
        for ax in (depth_ax, rank_ax):
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=4)
        depth_ax.set_title('A   Direct readout by depth', loc='left', weight='bold', pad=11)
        depth_ax.set_xscale('log', base=2)
        depth_ax.set_xticks(DEPTHS, labels=[str(d) for d in DEPTHS])
        depth_ax.set_yticks([0, 16, 32, 48, 64])
        depth_ax.set_ylim(-2, 67)
        depth_ax.set_xlabel('Block visits on one fixed input')
        depth_ax.set_ylabel('Correct graphs / 64')
        depth_ax.grid(axis='y', color=colors['grid'], linewidth=.6)
        for arm, label, style, marker, color in [('dense', 'Dense', '-', 'o', colors['dense']),
                                                  ('reset', 'Reset', '--', 's', colors['muted'])]:
            values = [int(cells[arm, d]['correct']) for d in DEPTHS]
            depth_ax.plot(DEPTHS, values, linestyle=style, marker=marker, markersize=4.2, lw=1.8,
                          markerfacecolor='white' if arm == 'reset' else color, color=color, label=label)
        depth_ax.annotate('62', (3, int(dense['correct'])), xytext=(5, -1), textcoords='offset points',
                          color=colors['dense'], weight='bold')
        depth_ax.legend(loc='upper right', fontsize=8, frameon=False, handlelength=1.8)
        rank_ax.set_title('B   Rank eight at three visits', loc='left', weight='bold', pad=11)
        arms = ('bpd_keep', 'svd_keep', 'random_keep')
        assert all(cells[arm, 3]['median_core_matmul_flops'] == keep['median_core_matmul_flops'] for arm in arms)
        y = (2, 1, 0)
        values = [int(cells[arm, 3]['correct']) for arm in arms]
        rank_ax.barh(y, values, height=.5, color=[colors['bpd'], colors['dense'], colors['muted']])
        for pos, value in zip(y, values, strict=True):
            rank_ax.text(value + 1.3, pos, str(value), va='center', weight='bold')
        rank_ax.set_yticks(y, labels=['BPD', 'SVD', 'Random'])
        rank_ax.set_xticks([0, 16, 32, 48, 64])
        rank_ax.set_xlim(0, 64)
        rank_ax.set_ylim(-.5, 2.9)
        rank_ax.grid(axis='x', color=colors['grid'], linewidth=.6)
        rank_ax.axvline(cutoff, color=colors['bpd'], ls='--', lw=1.3)
        rank_ax.text(cutoff, 2.57, f'{cutoff} to break even', ha='center', fontsize=8, color='#80530a',
                     bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5})
        rank_ax.set_xlabel('Correct graphs / 64')
        fig.savefig(output / 'depth-and-rank.png', dpi=210, facecolor='white', metadata={'Software': 'Matplotlib'})
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('archives', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sudoku_audit(args.evidence, args.archives, args.output_dir)
    depth_and_rank(args.evidence, args.output_dir)
