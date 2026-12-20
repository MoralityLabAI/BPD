"""Exploratory only, added after the primary readout. Keep both links genuine."""
import numpy as np

from design import SECOND, predict, rates, routes
from ledger import HERE, FITS, read, emit, pins, sha256_file, check_freeze


def swapped():
    scores = read("scores")
    assert scores["frozen"] == check_freeze()
    path = HERE/"observations.npz"
    assert sha256_file(path)==scores["observations"]
    with np.load(path, allow_pickle=False) as z:
        a, b = z["a"][::2].copy(), z["b"]
    # A fixed involution on the unseen fits. The second observation keeps its
    # own actual sender and sign, and the receiver response table is common.
    other = np.arange(FITS) ^ 1
    a[:, SECOND] = a[other[:, None], SECOND]
    with np.load(HERE/"detector.npz", allow_pickle=False) as params:
        values = predict(a, b, dict(params), scores["seed"] ^ 133)
    # Join only after prediction.
    tx = read("tx")["adapters"][1::2]
    r = routes(tx)[0]
    r[:, SECOND] = r[other[:, None], SECOND]
    signs = routes([dict(route=row) for row in r])
    assert sha256_file(HERE/"margins.npz")==scores["margins"]
    with np.load(HERE/"margins.npz", allow_pickle=False) as z:
        original = z["h1"][::2]
    original[:, SECOND] = original[other[:, None], SECOND]
    np.testing.assert_array_equal(values["h1"], original)
    single, pair = [rates(values[f"h{k}"], q).mean((0,1)) for k,q in enumerate(signs, 1)]
    return dict(source=pins("swap_control.py"), scores=scores["receipt_sha256"],
                exploratory=True, single=single.tolist(), pair=pair.tolist())


if __name__ == "__main__":
    result = swapped()
    print(result["single"], result["pair"])
    emit("swap", **result)
