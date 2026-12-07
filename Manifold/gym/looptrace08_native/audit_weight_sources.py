"""Verify the registered native weight sources without loading the TRM."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    registration_path = ROOT / 'REGISTRATION.json'
    reg = json.loads(registration_path.read_text())
    adapter_path = ROOT.parent / 'looptrace07_native/fit_receipts/adapter.npz'
    control_folder = REPO / reg['control_source']
    control_path = control_folder / 'responses.npz'
    receipt_path = control_folder / 'receipt.json'
    receipt = json.loads(receipt_path.read_text())
    adapter_sha = sha(adapter_path)
    control_sha = sha(control_path)
    assert adapter_sha == reg['adapter_sha256'] == receipt['adapter_sha256']
    assert control_sha == receipt['responses_sha256']
    assert receipt['status'] == 'ALL_ADMITTED'
    assert receipt['checkpoint_sha256'] == reg['checkpoint_sha256']

    with np.load(adapter_path, allow_pickle=False) as adapter:
        coordinates = adapter['coordinates'].astype(np.float64)
        left = adapter['u_sigma'].astype(np.float64)
        projection = adapter['projection'].astype(np.float64)
        right = adapter['vh'].astype(np.float64)
        fitted = adapter['delta']
    assert fitted.dtype == np.float32 and np.isfinite(fitted).all()
    basis = (left @ projection @ right).reshape(len(coordinates), -1)
    singular = np.linalg.svd(basis, compute_uv=False)
    assert singular[0] > 0
    relative_cutoff = 1e-6  # The LT-07N physical-frame convention.
    direction = coordinates @ basis
    fitted_vector = fitted.astype(np.float64).ravel()
    fit_scale = float((direction @ fitted_vector) / (direction @ direction))
    fit_error = float(np.linalg.norm(fit_scale * direction - fitted_vector) / np.linalg.norm(fitted_vector))
    assert fit_scale > 0 and fit_error < 2e-5

    # The signed matrix enters the write as F.linear(x, delta), so the
    # input-wise dose invariant is delta.T @ delta.
    fitted_fp64 = fitted.astype(np.float64)
    gram = fitted_fp64.T @ fitted_fp64
    gram_norm = np.linalg.norm(gram)
    control_errors = {}
    with np.load(control_path, allow_pickle=False) as archive:
        assert np.array_equal(fitted, archive['fit_delta'])
        for i in range(4):
            arm = f'control_{i}'
            control = archive[f'{arm}_delta']
            assert control.dtype == np.float32 and control.shape == fitted.shape
            assert np.isfinite(control).all()
            control = control.astype(np.float64)
            error = float(np.linalg.norm(control.T @ control - gram) / gram_norm)
            assert error < 2e-6
            control_errors[arm] = error

    spectrum = np.linalg.svd(fitted_fp64, compute_uv=False)
    return {
        'status': 'PASS',
        'scope': 'offline archived weight coordinates and controls',
        'registration_sha256': sha(registration_path),
        'adapter_sha256': adapter_sha,
        'control_archive_sha256': control_sha,
        'control_receipt_sha256': sha(receipt_path),
        'checkpoint_sha256_declared_by_source': reg['checkpoint_sha256'],
        'matrix_shape': list(fitted.shape),
        'relative_rank_cutoff': relative_cutoff,
        'original_coordinate_count': len(coordinates),
        'physical_weight_span_rank': int(np.count_nonzero(singular > singular[0] * relative_cutoff)),
        'physical_map_singular_values': singular.tolist(),
        'fitted_matrix_rank': int(np.count_nonzero(spectrum > spectrum[0] * relative_cutoff)),
        'fitted_direction_scale': fit_scale,
        'fitted_direction_reconstruction_error': fit_error,
        'control_right_gram_relative_errors': control_errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    report = json.dumps(audit(), indent=2, allow_nan=False) + '\n'
    out.write_text(report, encoding='utf-8', newline='\n')
    print(report, end='')


if __name__ == '__main__':
    main()
