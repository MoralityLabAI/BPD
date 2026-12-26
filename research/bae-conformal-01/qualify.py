"""Deterministic synthetic development, never a model runner."""
import hashlib
import json
from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import numpy as np

from geometry import describe, polar, predict
from observers import ARMS, Observer, unit

HERE = Path(__file__).resolve().parent
R, D = 4, 96


def fixture(kind):
    rng = np.random.default_rng(4103)
    n = 64 + 352 + 64
    # Independent root innovations. Shared deterministic transition, fixed external drive.
    x = np.zeros((n, R, D))
    x[:, 0] = rng.normal(size=(n, D))
    maps = []
    base = rng.normal(size=(D, 16)) / np.sqrt(D)
    for i in range(1, R):
        j = np.eye(D)
        if kind == "rotating":
            j[2*i, 2*i], j[2*i+1, 2*i+1] = 3, 1/3
        maps.append(j)
        x[:, i] = x[:, i-1] @ j.T + .12*rng.normal(size=(n, D))
    if kind == "shock":
        # Sparse, independent across visits, with root-conditioned additive forcing.
        x = rng.standard_t(4, x.shape) * (rng.random(x.shape) < .055) * 3
        x += .002 * rng.normal(size=x.shape)
        maps = [.01*np.eye(D)]*(R-1)
        for i in range(1, R):
            x[:, i] += .01*x[:, i-1]
    if kind == "scale":
        # Fixed per-root gain, hence scalar transition derivative conditional on the drive.
        x *= np.exp(rng.normal(scale=.7, size=(n, 1, 1)))
    if kind == "shuffled":
        for lo, hi in ((0, 64), (64, 416), (416, 480)):
            for i in range(1, R):
                x[lo:hi, i] = x[rng.permutation(np.arange(lo, hi)), i]
        maps = []  # artificial cross-root mismatch, no derivative
    return x[:64], x[64:416], x[416:], maps, base


def probs(x, w):
    y = x @ w
    p = np.exp(y - y.max(-1, keepdims=True))
    return p/p.sum(-1, keepdims=True)


def tv(a, b):
    return np.abs(a-b).sum(-1)/2


def supervised(x, w):
    # VJP of log probability of symbol zero, local to each visit.
    return w[:, 0] - probs(x, w) @ w.T


def nmse(x, y):
    return float(np.sum((x-y)**2)/np.sum(x**2))


def pilot(test, hats, w):
    rng = np.random.default_rng(4104)
    x = test[:, -1]
    radius = .05*np.linalg.norm(x, axis=1, keepdims=True)
    p = probs(x, w)

    def distortion(direction):
        patch = radius * unit(direction)
        np.testing.assert_allclose(np.linalg.norm(patch, axis=1), radius[:, 0])
        return tv(p, probs(x + patch, w))

    effect = distortion(hats["SAE"][:, -1]-x) - distortion(hats["PCA"][:, -1]-x)
    pairs = np.array([distortion(rng.normal(size=x.shape)) -
                      distortion(rng.normal(size=x.shape)) for _ in range(8)])
    rows = [dict(unit_id=f"synthetic-{i}", paired_effect=f"{a:.8f}",
                 sham_effects=[f"{b:.8f}" for b in pairs[:, i]]) for i, a in enumerate(effect)]
    return dict(schema_version=1, experiment_id="BAE-CONFORMAL-01-synthetic-only",
                independent_unit="fresh Gaussian trajectory conditional on fixed observer training",
                alpha="0.05", scientific_min_effect="0.002", target_effect="0.005",
                measurement_resolution="0.000001", sham_quantile="0.95", sham_confidence="0.95",
                planned_comparisons=12, confirm_units_planned=128, pilot=rows,
                pilot_from_development_only=True, units_independent=True, heldout_sealed=False)


def run():
    out = {}
    for kind in ("smooth", "shock", "scale", "rotating", "shuffled"):
        cal, train, test, maps, w = fixture(kind)
        eye = np.eye(D)
        steps = [polar(j, eye, eye) for j in maps]
        delta = max((p.defect for p in steps), default=None)
        for b in (256, 512):
            g = describe(cal, b)
            # Synthetic direct-rule diagnostic only. Known ambient Jacobians, no native gate.
            prediction = predict(g, b, delta, 0 if maps else None)
            scores, hats = {}, {}
            for arm in ARMS:
                model = Observer.fit(arm, b, train, supervised(train, w))
                codes = model.encode(test)
                hat = model.decode(codes)
                hats[arm] = hat
                clean = probs(test[:, -1], w)
                edited = probs(hat[:, -1], w)
                errors = tv(clean, edited)
                scores[arm] = dict(tv=float(errors.mean()), p95=float(np.quantile(errors, .95)),
                                   top1_change=float(np.mean(clean.argmax(1) != edited.argmax(1))),
                                   nmse=nmse(test, hat),
                                   inc=nmse(np.diff(test, axis=1), np.diff(hat, axis=1)),
                                   bytes_min=min(map(len, codes)), bytes_max=max(map(len, codes)),
                                   layout=model.layout, **model.cost())
                if arm == "Bi":
                    scores[arm]["costate_nmse"] = nmse(supervised(test, w),
                                                       model.decode(codes, costate=True))
            best = min(scores, key=lambda key: scores[key]["tv"])
            out[f"{kind}/{b}"] = dict(geometry=g, delta=delta, raw_policy=prediction,
                                      scores=scores, winner=best,
                                      regret=None if not maps else
                                      scores[prediction[0]]["tv"] - scores[best]["tv"])
            if kind == "smooth" and b == 256:
                pilot_data = pilot(test, hats, w)
    return out, pilot_data


def normalized(obj):
    if isinstance(obj, dict):
        return {k: normalized(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return list(map(normalized, obj))
    return round(obj, 8) if isinstance(obj, float) else obj


def planner(path):
    # Permit CRLF checkout of the exact external script.
    script = path.read_bytes().replace(b"\r\n", b"\n")
    blob = hashlib.sha1(b"blob %d\0" % len(script) + script).hexdigest()
    if blob != json.loads((HERE / "sources.json").read_text())["scripts/preflight.py"]["blob"]:
        raise ValueError("unexpected EvalMath revision")
    with tempfile.TemporaryDirectory() as tmp:
        receipt = Path(tmp) / "report.json"
        command = [sys.executable, str(path), "--pilot", str(HERE / "pilot.json"),
                   "--out", str(receipt), "--report", "--strict"]
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.returncode != 2 or not receipt.exists():
            raise RuntimeError(proc.stderr or proc.stdout)
        result = json.loads(receipt.read_text())
        if result["statistical_gate"] != "BLOCKED":
            raise ValueError("unexpected resolution gate")
        return dict(report=result, strict_exit=proc.returncode, script_blob=blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results, spec = run()
    files = {"synthetic.json": normalized(results), "pilot.json": spec}
    for name in ("synthetic.json", "pilot.json", "preflight.json"):
        if name == "preflight.json":
            if not args.preflight:
                continue
            files[name] = planner(args.preflight)
        path = HERE / name
        if args.write:
            path.write_text(json.dumps(files[name], sort_keys=True, indent=2, allow_nan=False)
                            + "\n", encoding="utf8", newline="\n")
        elif json.loads(path.read_text()) != files[name]:
            raise ValueError(name+" drift")
    for k, v in results.items():
        print(k, v["raw_policy"][0], v["winner"], " ".join(
            f"{m}={row['tv']:.5f}" for m, row in v["scores"].items()))
