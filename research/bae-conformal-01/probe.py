"""Finite-difference qualification of the conformal band on blind CPU fixtures."""
import argparse
import numpy as np

from audit import save_or_check
from geometry import polar


def probe(f, x, basis, m, n, radius, noise=0.):
    """f returns a vector in a fixed receiving chart. Columns span excited inputs.

    noise bounds one function evaluation in output metric norm. The discrepancy
    term is a resolution diagnostic, not a rigorous truncation-error bound.
    """
    w = np.linalg.cholesky(basis.T @ m @ basis)
    q = np.linalg.solve(w, basis.T).T
    z = np.linalg.cholesky(n).T
    if q.shape[1] == 0 or radius <= 0 or noise < 0:
        raise ValueError("missing excitation or invalid radius/noise")

    def diff(h):
        return np.column_stack([(f(x+h*v) - f(x-h*v))/(2*h) for v in q.T])

    h = .001*radius
    coarse, fine = diff(h), diff(h/2)
    diff_norm = np.linalg.norm(z @ (coarse-fine), 2)
    relative = np.linalg.norm(z @ (coarse-fine))/max(np.linalg.norm(z @ fine), 1e-30)
    floor = max(2*diff_norm, np.sqrt(q.shape[1])*noise/(h/2))
    spectra = [polar(fine, np.eye(q.shape[1]), n, rtol=c*1e-6, atol=c*floor)
               for c in (.5, 1., 2.)]
    p = spectra[1]
    stable = bool(relative <= .1 and min(a.rank for a in spectra) ==
                  max(a.rank for a in spectra) and p.rank >= 2 and not p.lost)
    return dict(rank=p.rank, lost=p.lost, delta=p.defect, gain=p.scale,
                step_discrepancy=float(relative), cutoff=p.cut,
                band="UNKNOWN" if not stable else ("inside" if p.defect <= .20 else "outside"))


def examples():
    # Different worlds for block calibration and derivative testing.
    rng = np.random.default_rng(4107)
    x = rng.normal(size=(64, 4))
    eye = np.eye(4)
    # One common input/output physical chart, two independent block scales.
    variances = np.mean(x[:32].reshape(32, 2, 2)**2, axis=(0, 2))
    m = np.diag(np.repeat(1/np.maximum(variances, 1e-6), 2))
    cases = {
        "scale": lambda v: 2.5*v,
        "collapse": lambda v: v*np.array([1, 1, 1, 0]),
        "stretch": lambda v: v*np.array([3, 1/3, 1, 1]),
        "coordinate_cycle": lambda v: np.roll(v, 1),
        "saturation": np.tanh,
    }
    report = {}
    for name, f in cases.items():
        for chart, metric in [("physical", eye), ("calibrated", m)]:
            rows = [probe(f, y, eye, metric, metric, np.sqrt(y@metric@y)) for y in x[32:]]
            report[name+"/"+chart] = dict(
                roots=len(rows), inside=sum(t["band"] == "inside" for t in rows),
                outside=sum(t["band"] == "outside" for t in rows),
                unknown=sum(t["band"] == "UNKNOWN" for t in rows),
                max_loss=max(t["lost"] for t in rows),
                max_delta=round(max(t["delta"] for t in rows), 7),
                max_relative_discrepancy=round(max(t["step_discrepancy"] for t in rows), 7))
    return dict(calibration_block_rms2=variances.round(8).tolist(), measurements=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = examples()
    save_or_check("probe.json", result, args.write)
    for key, row in result["measurements"].items():
        print(key, row["inside"], row["outside"], row["unknown"], row["max_delta"])
