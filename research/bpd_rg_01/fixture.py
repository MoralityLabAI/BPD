"""BPD-RG-01: finite spectral control; no trained model or confirmation data.
Replay: python fixture.py (Python 3 + NumPy). Enumerates four sign pairs.
"""
import itertools
import json
import numpy as np


def main():
    n = 16
    t = np.arange(n)
    k = np.arange(n)[:, None]
    q = np.sqrt(2/n)*np.cos(np.pi*k*(t+.5)/n)
    q[0] /= np.sqrt(2)
    np.testing.assert_allclose(q @ q.T, np.eye(n), atol=1e-12)
    rows = []
    for g, b in itertools.product((-1, 1), repeat=2):
        z = np.zeros(n)
        z[0], z[-1] = 8*g, b
        h = q.T @ z
        np.testing.assert_allclose(q @ h, z, atol=1e-12)
        low = z.copy(); low[-1] = 0
        donor = z.copy(); donor[-1] = -b
        sham = z.copy(); sham[0] -= 2*g
        decode = lambda a: [int(a[0] > 0), int(a[-1] > 1e-10)]
        dose = lambda a: float(np.linalg.norm(q.T @ a - h))
        np.testing.assert_allclose(dose(donor), dose(sham), atol=1e-12)
        np.testing.assert_allclose(dose(donor), 2, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(low)**2/np.linalg.norm(z)**2, 64/65)
        assert decode(donor) == [int(g > 0), int(b < 0)]
        assert decode(sham) == decode(z)
        rows.append(dict(global_sign=g, detail_sign=b, full=decode(z), low=decode(low), donor=decode(donor), sham=decode(sham)))
    assert sum(r['full']==r['low'] for r in rows)==2
    print(json.dumps(dict(evidence='finite constructed control', n_cases=4, trained_models=0, retained_energy=64/65, donor_dose=2, sham_dose=2, rows=rows), indent=2))


if __name__ == '__main__':
    main()
