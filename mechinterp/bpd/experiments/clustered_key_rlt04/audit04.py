"""NumPy replay of soft and discrete routes, including held-out membership and exam."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cluster import ARMS, RANGES, panel
from measure import MODES, SEEDS, grader


def check(flag, what):
    if not flag:
        raise ValueError(what)


def pack(inputs):
    q, k, g, s = (a.numpy() for a in inputs)
    slots = (q @ k.swapaxes(-1, -2)).argmax(-1)
    exact = np.take_along_axis(g, slots[..., None], axis=2)
    state = np.eye(8, dtype=bool)[s]
    answer = []
    for step in exact.transpose(1, 0, 2, 3):
        state = (state[:, :, None] & step.astype(bool)).any(1)
        answer.append(state)
    return q, k, g, s, slots, np.stack(answer, 1)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def soft(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def center(x):
    t = x - x.mean(2, keepdims=True)
    return t * (np.float32(24**0.5) / np.linalg.norm(t, axis=-1, keepdims=True))


def simulate(data, w, ctrl):
    q, k, g, s, slots, _y = data
    score = w["bias"] + (q @ w["match"]) @ k.swapaxes(-1, -2) / np.float32(24**0.5)
    scales = {
        "one": 1.0,
        "four": 4.0,
        "sixteen": 16.0,
        "center": 1.0,
        "mean": ctrl["mean"],
    }
    saved = []
    for method in MODES:
        z = (
            w["bias"]
            + (center(q) @ w["match"])
            @ center(k).swapaxes(-1, -2)
            / np.float32(24**0.5)
            if method == "center"
            else score
        )
        h = np.zeros_like(g)
        for i, t in enumerate((1 / 3, 1 / 2, 1)):
            l = z + 0.25 * (h @ z)
            if i == 0:
                first = l.argmax(-1)
            if method == "hard":
                att = np.eye(8, dtype=np.float32)[l.argmax(-1)]
            else:
                if method == "adaptive":
                    a, b, c, d = map(np.float32, ctrl[method])
                    pair = np.sort(l, axis=-1)
                    margin = pair[..., -1:] - pair[..., -2:-1]
                    p = soft(l)
                    ent = -(p * np.log(np.maximum(p, 1.0e-30))).sum(
                        -1, keepdims=True
                    ) / np.float32(np.log(8))
                    gain = 1 + 15 * sigmoid(
                        a - np.float32(np.log(14)) + margin * b + ent * c + d * i
                    )
                    saved.append(gain)
                elif method.startswith("roll"):
                    gain = np.roll(saved[i], int(method[-1]), axis=2)
                elif method == "scalar":
                    gain = np.float32(1 + 15 * sigmoid(ctrl["scalar"][0] - np.log(14)))
                else:
                    gain = scales[method]
                att = soft(l * gain)
            h = h + t * (att @ g - h)
        state = np.eye(8, dtype=np.float32)[s]
        path = []
        for u in h.transpose(1, 0, 2, 3):
            mass = (state[:, None] @ u)[:, 0]
            x = mass[..., None] * w["decoder.0.weight"][:, 0] + w["decoder.0.bias"]
            logit = (x * sigmoid(x)) @ w["decoder.2.weight"][0] + w["decoder.2.bias"][0]
            path.append(logit)
            state = sigmoid(logit)
        yield method, np.stack(path, 1), first == slots, l.argmax(-1) == slots, l


@torch.inference_mode()
def investigate(root, arm, seed, ctrl, data, mode, z, raw, ref):
    from cluster import base
    from regulate import read

    net = base(root, arm, seed)
    q, k, g, s = [torch.from_numpy(x) for x in data[:4]]
    logits = net.scores(q, k)
    beta = read(net, logits, g, s, torch.tensor(ctrl["adaptive"]))[1]
    pred, _, scores, _ = read(
        net, logits, g, s, [b.roll(int(mode[-1]), 2) for b in beta], True
    )
    check(np.array_equal(pred.numpy() >= 0, ref), "unreproduced PyTorch output")
    result = []
    for point in np.argwhere((z >= 0) != ref):
        i = tuple(point)
        result.append(
            {
                "kind": "membership",
                "index": point.tolist(),
                "numpy": float(z[i]),
                "torch": float(pred[i]),
            }
        )
    r = scores[-1].numpy()
    for point in np.argwhere(r.argmax(-1) != raw.argmax(-1)):
        i = tuple(point)
        choices = [int(raw[i].argmax()), int(r[i].argmax())]
        result.append(
            {
                "kind": "rank",
                "index": point.tolist(),
                "slots": choices,
                "numpy": raw[i][choices].tolist(),
                "torch": r[i][choices].tolist(),
            }
        )
    return result


def audit(root, out):
    torch.set_num_threads(1)
    sets = {}
    for name in (*RANGES, "dense"):
        dense = name == "dense"
        _, x, _, gold = panel(
            root, "dense" if dense else "long", "shift" if dense else name
        )
        data = pack(x)
        check(np.array_equal(gold, data[-1].reshape(gold.shape)), "structural mismatch")
        sets[name] = data
    eg, target, truth = grader(root)
    sets["exam"] = pack(eg)
    check(np.array_equal(sets["exam"][-1][np.arange(288), -1, target], truth), "exam")

    def index(name, cols):
        with (root / "results" / name).open() as f:
            return {tuple(r[c] for c in cols): r for r in csv.DictReader(f)}

    rows = index("seeds.csv", ["arm", "seed", "panel", "mode"])
    exams = index("exam.csv", ["arm", "seed", "mode"])
    result = Counter()
    rank = {}
    differences = []
    for arm in ARMS:
        for seed in SEEDS:
            tag = f"{arm}-{seed}"
            with np.load(
                root / "base" / f"{arm}-rlt-{seed}-320.npz", allow_pickle=False
            ) as z:
                w = dict(z)
            with np.load(root / "results" / (tag + ".npz"), allow_pickle=False) as z:
                pred = dict(z)
            ctrl = json.loads((root / "controls" / (tag + ".json")).read_text())
            for name, data in sets.items():
                y = data[-1]
                for m, znum, first, last, raw in simulate(data, w, ctrl):
                    path = znum >= 0
                    ref = np.unpackbits(
                        pred.pop(name + "_" + m), axis=-1, bitorder="little"
                    ).reshape(y.shape)
                    result["bits"] += path.size
                    result["bit_mismatch"] += int((ref != path).sum())
                    if (path != ref).any():
                        check(name != "exam", "exam prediction mismatch")
                    if name == "exam":
                        hit = ref[np.arange(288), -1, target] == truth
                        r = exams.pop((arm, str(seed), m))
                        check(
                            int(hit.sum()) == int(r["questions"])
                            and int(hit.reshape(-1, 4).all(1).sum())
                            == int(r["families"]),
                            "exam counts",
                        )
                        continue
                    r = rows.pop((arm, str(seed), name, m))
                    for label, hits in (("first_hit", first), ("last_hit", last)):
                        result["read_count_difference"] += abs(
                            int(hits.sum()) - int(r[label])
                        )
                    if (
                        (ref != path).any()
                        or int(first.sum()) != int(r["first_hit"])
                        or int(last.sum()) != int(r["last_hit"])
                    ):
                        check(
                            m.startswith("roll") and name == "extreme",
                            "unexpected disagreement",
                        )
                        detail = investigate(
                            root, arm, seed, ctrl, data, m, znum, raw, ref
                        )
                        differences.append(
                            {"model": tag, "panel": name, "mode": m, "details": detail}
                        )
                    ok = (ref == y).reshape(-1, 3, 6, 8)
                    complete = ok[:, :, -1].all((1, 2))
                    check(
                        int(complete.sum()) == int(r["complete"])
                        and int(ok.all((1, 2, 3)).sum()) == int(r["trace"]),
                        "total",
                    )
                    num_ok = (path == y).reshape(-1, 3, 6, 8)
                    result["different_terminal_pass"] += int(
                        (num_ok[:, :, -1].all((1, 2)) != complete).sum()
                    )
                    result["different_trace_pass"] += int(
                        (num_ok.all((1, 2, 3)) != ok.all((1, 2, 3))).sum()
                    )
                    if m == "hard":
                        active = np.concatenate(
                            (np.eye(8, dtype=bool)[data[3]][:, None, :], y[:, :-1]),
                            axis=1,
                        )
                        miss = (~last & active).reshape(-1, 3, 6, 8).any((1, 2, 3))
                        rank.setdefault(arm + "_" + name, Counter()).update(
                            families=len(complete),
                            failed=int((~complete).sum()),
                            active_error=int(miss.sum()),
                            both=int((miss & ~complete).sum()),
                        )
            check(not pred, "extra arrays")
    check(not rows and not exams, "missing rows")
    print(result)
    report = {
        "verification": dict(result),
        "hard_rank": rank,
        "disagreements": differences,
    }
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    check(result["different_terminal_pass"] == 0, "terminal metric disagreement")
    if differences:
        print(
            "Non-identical numerical decisions. Inspect disagreements in the audit JSON."
        )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
