"""Exact paired sign tail and descriptive whole-world statistics."""
import math
import numpy as np

from gate import contrast, shams


def interval(series):
    return np.quantile(series, [.025, .975], axis=0).T.tolist()


def resample(n, seed):
    indices = np.random.default_rng(seed).integers(0, n, size=(4096, n))
    return np.stack([np.bincount(row, minlength=n) for row in indices]) / n


def sign_tail(win, n):
    return sum(math.comb(n, j) for j in range(win, n+1)) / 2**n


def outcomes(rows, signals, off):
    n = len(rows)
    perm = np.random.default_rng(90103).permutation(np.ravel(signals)).reshape(n, 2)
    ctrl = np.array([max(map(abs, shams(row))) for row in rows])
    weights = resample(n, 49507)
    clean = np.array([row["clean"] for row in rows])
    out = dict(worlds=n, clean_correct=int(sum(clean > 0)), clean_wrong=int(sum(clean < 0)),
               clean_tie=int(sum(clean == 0)), strongest_sham_mean=ctrl.mean().item())
    for tag, pairs in [("trained", signals), ("disabled", off), ("shuffle", perm),
                       ("oracle", [[-1, 1]]*n), ("null", None)]:
        if pairs is None:
            m = np.repeat(clean[:, None], 2, 1)
        else:
            m = np.array([[row["arms"][0][int(s > 0)]["margin"] for s in pair]
                          for row, pair in zip(rows, pairs, strict=True)])
            assert np.array_equal(m[:, 0]-m[:, 1],
                                  [contrast(r, p) for r, p in zip(rows, pairs, strict=True)])
        raw = m[:, 0]-m[:, 1]
        d = raw-ctrl
        correct = None if pairs is None else (np.sign(pairs) == [-1, 1]).mean(1)
        out[tag] = dict(contrast=raw.mean().item(), ci=interval(weights @ raw),
                        accuracy=correct.mean().item() if pairs is not None else None,
                        accuracy_ci=interval(weights @ correct) if pairs is not None else None,
                        repairs=((clean[:, None]<0) & (m>0)).sum(0).tolist(),
                        corruptions=((clean[:, None]>0) & (m<0)).sum(0).tolist(),
                        ties=(m==0).sum(0).tolist(), mean_margins=m.mean(0).tolist())
        if tag == "trained":
            wins = int(sum(d>0))
            out["primary"] = dict(excess=d.mean().item(), ci=interval(weights @ d),
                                  wins=wins, sign_p=sign_tail(wins, n))
    return out
