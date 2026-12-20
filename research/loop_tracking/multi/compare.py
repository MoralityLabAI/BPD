"""Descriptive comparison to the original single-meter monitor at one observation."""
import numpy as np

from design import rates, routes
from experiment import infer
from ledger import HERE, FITS, ROOTS, parent, emit, read, pins, sha256_file
from score import fixed


def compare():
    scores = read("scores")
    file = HERE/"observations.npz"
    assert sha256_file(file)==scores["observations"]
    with np.load(file, allow_pickle=False) as z:
        a, b = z["a"], z["b"]
    # Original view 1 only, with original scale, centering and bilinear coefficients.
    params = {k:v[1:2] for k,v in fixed().items()}
    table = np.stack(np.broadcast_arrays(a[:, :, :, None], b[None, :, None]), axis=-2)
    table = table.reshape(-1, 2, 2, 1, 2, 32).astype(np.float64)
    h = infer(table, params, scores["seed"]).reshape(2*FITS, ROOTS, 2, 2)
    assert np.array_equal(h, infer(table, params, scores["seed"] ^ 91).reshape(h.shape))
    path = HERE/"margins.npz"
    assert sha256_file(path) == scores["margins"]
    with np.load(path, allow_pickle=False) as z:
        multi = z["h1"]
    single = routes(read("tx")["adapters"][1:])[0]
    out = {}
    for j, cohort in enumerate(("unseen", "familiar")):
        before, after = [rates(v, single)[j::2, :, 0].mean(axis=1) for v in (h, multi)]
        diff = after-before
        out[cohort] = dict(old=float(before.mean()), multi=float(after.mean()),
                           gain=float(diff.mean()), better=int(sum(diff>0)), tied=int(sum(diff==0)),
                           per_fit=before.tolist())
    return dict(scores=scores["receipt_sha256"], detector=parent.HASH, values=out,
                source=pins("compare.py", "../blind/experiment.py", "../blind/monitor.py",
                            "../transfer/score.py"))


if __name__ == "__main__":
    emit("comparison", **compare())
