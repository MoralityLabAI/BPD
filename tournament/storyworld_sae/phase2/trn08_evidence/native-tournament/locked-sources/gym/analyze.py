"""Fit on train/calibration captures, then evaluate frozen probes on fresh roots.

Targets stay in evaluator-side NPZs containing case_ids, target_names and targets.
The two phases deliberately require separate captures and target files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .sae import TopKSAE, fit_sae
from .trace import file_sha256, load_capture

METHODS = ("raw", "pca", "random", "sae")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_targets(path, rows):
    with np.load(path, allow_pickle=False) as a:
        ids = a["case_ids"].astype(str).tolist()
        names = a["target_names"].astype(str).tolist()
        y = np.asarray(a["targets"], dtype=float)
    if ids != [r["case_id"] for r in rows] or y.shape != (len(rows), len(names)):
        raise ValueError("evaluator target ordering/shape differs from capture")
    if len(set(names)) != len(names) or not np.isfinite(y).all():
        raise ValueError("target coordinates must be uniquely named and finite")
    return y, names


def fit_probe(features, targets, ridge):
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    y_mean = targets.mean(axis=0)
    y_scale = np.maximum(targets.std(axis=0), 1e-6)
    x = (features - mean) / scale
    y = (targets - y_mean) / y_scale
    # Dual form avoids a hidden-width square matrix when the capture bank is small.
    if x.shape[1] > len(x):
        beta = x.T @ np.linalg.solve(x @ x.T + ridge * np.eye(len(x)), y)
    else:
        beta = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    return {"mean": mean, "scale": scale, "beta": beta, "target_mean": y_mean, "target_scale": y_scale}


def predict(features, probe):
    return probe["target_mean"] + (((features-probe["mean"])/probe["scale"]) @ probe["beta"]) * probe["target_scale"]


def score(prediction, y, rows, names, target_scale):
    error = (prediction-y)**2
    roots = sorted({r["root_id"] for r in rows})
    root_mse = []
    for root in roots:
        idx = [i for i, r in enumerate(rows) if r["root_id"] == root]
        root_mse.append(error[idx].mean(axis=0))
    root_mse = np.asarray(root_mse)
    standardized = root_mse / np.maximum(target_scale, 1e-6)**2
    return {"n_cases": len(rows), "n_roots": len(roots),
            "mean_root_standardized_mse": float(standardized.mean()),
            "root_standardized_mse": {r: float(standardized[i].mean()) for i, r in enumerate(roots)},
            "target_root_mse": {name: float(root_mse[:, j].mean()) for j, name in enumerate(names)},
            "target_root_rmse": {name: float(np.sqrt(root_mse[:, j].mean())) for j, name in enumerate(names)}}


def _identity(meta):
    return {key: meta.get(key) for key in ("model_id", "checkpoint_sha256", "tokenizer_sha256", "source_sha256",
            "requested_revision", "observed_config_revision", "read_policy", "hook_path", "visits")}


def _random_dictionary_features(x, mean, scale, dictionary, k):
    control = TopKSAE(mean, float(scale), dictionary.T, np.zeros(len(dictionary)), dictionary, k)
    return control.encode(x)


def _observable_hashes(rows, key):
    values = [row.get(key) for row in rows]
    if any(values) and not all(values):
        raise ValueError(f"partial {key} coverage cannot guard observable contamination")
    return sorted(set(values)) if all(values) else []


def fit(captures, manifest, targets, out, *, n_features=128, k=8, steps=200,
        rank=8, ridge=1.0, seed=0):
    h, meta = load_capture(captures, manifest)
    rows = meta["rows"]
    splits = {r["split"] for r in rows}
    if splits != {"train", "calibration"}:
        raise ValueError("fit requires exactly train and calibration captures; evaluation stays separate")
    if ridge <= 0 or rank < 1:
        raise ValueError("ridge and rank must be positive")
    y, names = load_targets(targets, rows)
    train = np.asarray([r["split"] == "train" for r in rows])
    cal = ~train
    if train.sum() < 2 or cal.sum() < 1:
        raise ValueError("insufficient train/calibration cases")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    target_scale = np.maximum(y[train].std(axis=0), 1e-6)
    # Constant train coordinates receive an absolute-unit scale instead of 1e12 amplification.
    target_scale = np.where(target_scale < 1e-5, 1.0, target_scale)
    visits = []
    exposure = sorted({r["root_id"] for r in rows})
    exposed_prompts = _observable_hashes(rows, "prompt_sha256")
    exposed_tokens = _observable_hashes(rows, "token_ids_sha256")
    rng = np.random.default_rng(seed)
    for visit_index, address in enumerate(meta["visits"]):
        x = h[:, visit_index, :].astype(float)
        sae, fit_log = fit_sae(x[train], n_features=n_features, k=k, steps=steps, seed=seed+visit_index)
        sae.save(out / f"sae_{visit_index}.npz")
        mean = x[train].mean(axis=0)
        _, _, vt = np.linalg.svd(x[train]-mean, full_matrices=False)
        r = min(rank, x.shape[1], int(train.sum())-1)
        pca = vt[:r].T
        random_basis, _ = np.linalg.qr(rng.normal(size=(x.shape[1], r)), mode="reduced")
        random_dictionary = rng.normal(size=(n_features, x.shape[1]))
        random_dictionary /= np.linalg.norm(random_dictionary, axis=1, keepdims=True)
        np.savez_compressed(out/f"basis_{visit_index}.npz", mean=mean, scale=sae.scale, pca=pca,
                            random=random_basis, random_dictionary=random_dictionary)
        features = {"raw": x, "pca": (x-mean)@pca,
                    "random": _random_dictionary_features(x, mean, sae.scale, random_dictionary, k),
                    "sae": sae.encode(x)}
        scores = {}
        parameters = {}
        for method in METHODS:
            probe = fit_probe(features[method][train], y[train], ridge)
            np.savez_compressed(out / f"probe_{visit_index}_{method}.npz", **probe)
            pred = predict(features[method][cal], probe)
            scores[method] = score(pred, y[cal], [r for r in rows if r["split"] == "calibration"], names, target_scale)
            parameters[method] = int(sum(a.size for a in probe.values()))
        selected = min(METHODS, key=lambda method: (scores[method]["mean_root_standardized_mse"], METHODS.index(method)))
        visits.append({"address": address, "selected_method": selected, "calibration": scores,
                       "probe_parameters": parameters, "sae_fit": fit_log,
                       "sae_calibration": sae.metrics(x[cal]), "projection_rank": r,
                       "random_control": {"kind": "untrained_relu_topk_dictionary", "n_features": n_features, "k": k}})
    source_hashes = {p.name: file_sha256(p) for p in sorted(out.glob("*.npz"))}
    frozen = {"schema": "swl01/frozen-probes/v1", "evidence_class": "observational_capture_analysis",
              "native_causal_tracing": "requires_separate_interventions_and_continuations",
              "identity": _identity(meta), "provenance_status": meta["provenance_status"],
              "source_capture_sha256": file_sha256(captures), "source_manifest_sha256": file_sha256(manifest),
              "source_targets_sha256": file_sha256(targets), "exposure_root_ids": exposure,
              "exposure_prompt_sha256": exposed_prompts, "exposure_token_ids_sha256": exposed_tokens,
              "prompt_disjointness": "hash_guard_enabled" if exposed_prompts else "unavailable_missing_prompt_hashes",
              "target_names": names, "target_scale": target_scale.tolist(), "visits": visits,
              "config": {"n_features": n_features, "k": k, "steps": steps, "rank": rank,
                         "ridge": ridge, "seed": seed, "candidate_methods": list(METHODS)},
              "artifacts_sha256": source_hashes, "scientific_winner": None}
    write_json(out / "frozen.json", frozen)
    return frozen


def evaluate(captures, manifest, targets, frozen_dir, out):
    frozen_dir = Path(frozen_dir)
    frozen = json.loads((frozen_dir/"frozen.json").read_text())
    if frozen.get("schema") != "swl01/frozen-probes/v1":
        raise ValueError("unknown frozen representation schema")
    for name, expected in frozen["artifacts_sha256"].items():
        if file_sha256(frozen_dir/name) != expected:
            raise ValueError("frozen representation/probe bytes changed")
    h, meta = load_capture(captures, manifest)
    rows = meta["rows"]
    if {r["split"] for r in rows} != {"evaluation"}:
        raise ValueError("evaluation requires a fresh evaluation-only capture")
    if {r["root_id"] for r in rows} & set(frozen["exposure_root_ids"]):
        raise ValueError("evaluation reuses an exposed generator root")
    for key in ("prompt_sha256", "token_ids_sha256"):
        exposed = frozen.get(f"exposure_{key}", [])
        observed = _observable_hashes(rows, key)
        if exposed and not observed:
            raise ValueError(f"evaluation omits the frozen {key} contamination guard")
        if set(exposed) & set(observed):
            raise ValueError(f"evaluation repeats an exposed observable {key}")
    if _identity(meta) != frozen["identity"]:
        raise ValueError("source model/tokenizer/visit identity differs from the frozen fit")
    y, names = load_targets(targets, rows)
    if names != frozen["target_names"]:
        raise ValueError("semantic target coordinates changed")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for v, address in enumerate(meta["visits"]):
        x = h[:, v, :].astype(float)
        sae = TopKSAE.load(frozen_dir/f"sae_{v}.npz")
        with np.load(frozen_dir/f"basis_{v}.npz", allow_pickle=False) as b:
            features = {"raw": x, "pca": (x-b["mean"])@b["pca"],
                        "random": _random_dictionary_features(x, b["mean"], b["scale"], b["random_dictionary"], sae.k),
                        "sae": sae.encode(x)}
        scores = {}
        for method in METHODS:
            with np.load(frozen_dir/f"probe_{v}_{method}.npz", allow_pickle=False) as p:
                pred = predict(features[method], p)
            scores[method] = score(pred, y, rows, names, np.asarray(frozen["target_scale"]))
            np.savez_compressed(out/f"predictions_{v}_{method}.npz", prediction=pred,
                                case_ids=np.array([r["case_id"] for r in rows]), target_names=np.array(names))
        results.append({"address": address, "selected_method": frozen["visits"][v]["selected_method"],
                        "methods": scores, "sae_evaluation": sae.metrics(x)})
    result = {"schema": "swl01/probe-evaluation/v1", "evidence_class": "observational_capture_analysis",
              "provenance_status": meta["provenance_status"], "scientific_winner": None,
              "prompt_disjointness": frozen["prompt_disjointness"],
              "frozen_sha256": file_sha256(frozen_dir/"frozen.json"),
              "capture_sha256": file_sha256(captures), "targets_sha256": file_sha256(targets),
              "n_roots": len({r["root_id"] for r in rows}), "n_cases": len(rows), "visits": results,
              "meaning": "Decodability and reconstruction; causal necessity/sufficiency require native interventions."}
    write_json(out/"results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("--captures", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frozen")
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.phase == "fit":
        result = fit(args.captures, args.manifest, args.targets, args.out, n_features=args.features,
                     k=args.k, steps=args.steps, rank=args.rank, ridge=args.ridge, seed=args.seed)
    else:
        if not args.frozen:
            parser.error("evaluate requires --frozen")
        result = evaluate(args.captures, args.manifest, args.targets, args.frozen, args.out)
    print(json.dumps({"schema": result["schema"], "out": args.out, "scientific_winner": None}))


if __name__ == "__main__":
    main()
