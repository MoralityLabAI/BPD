"""Replay CV-03 descriptive bootstrap from compact committed panel deltas."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
POLICIES = ('PILOT_ONLY', 'ADD_FRESH_ROOTS', 'ADD_FIT_SEEDS', 'RESAMPLE_SPLITS', 'ADAPTIVE')
CHOICE = {'F': 1, 'S': 2, 'R': 3, 'P': 0}


def replay(path):
    rows = list(csv.DictReader(path.open(newline='')))
    assert [int(row['panel']) for row in rows] == list(range(64))
    a = np.array([[float(row[k]) for k in ('pilot_delta', 'fresh_delta', 'seed_delta', 'split_delta')] for row in rows])
    a = np.column_stack([a, [a[i, CHOICE[row['choice']]] for i, row in enumerate(rows)]]) ** 2
    result = {}
    for key, x in [('all_64', a), ('repeated_16', a[:16]), ('new_48', a[16:])]:
        idx = np.random.default_rng(20261208).integers(len(x), size=(20000, len(x)))
        b = x[idx].mean(axis=1)
        result[key] = {'mse': x.mean(axis=0).tolist(),
                       'reduction_ci': [None] + [np.quantile(1-b[:, i]/b[:, 0], [.025, .975]).tolist() for i in range(1, 5)],
                       'adaptive_minus_fresh_ci': np.quantile(b[:, 4]-b[:, 1], [.025, .975]).tolist()}
    return result


if __name__ == '__main__':
    print(json.dumps(replay(ROOT / 'expansion_deltas.csv'), indent=2))
