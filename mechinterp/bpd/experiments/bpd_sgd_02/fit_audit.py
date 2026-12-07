"""Freeze fit-only directions and measure independent curvature closure."""

import numpy as np

from .design import ARMS, digest_file, read_json, write_json
from .subspace import fit_enrichment, leakage, oriented_qr, signed_descent


def control_bases(controls, rank):
    return {
        "raw_rankmatched": oriented_qr(controls["bpd"][:, -rank:]),
        "shuffled": oriented_qr(controls["shuffled"][:, -rank:]),
        "random": oriented_qr(controls["random"][:, :rank]),
    }


def fraction(basis, g):
    norm = np.linalg.norm(g)
    return None if norm == 0 else float(np.linalg.norm(basis.T @ g) / norm)


def freeze_fit(fit_paths, destination):
    fit = [read_json(f / "worker.json") for f in fit_paths]
    controls_path = fit_paths[0] / "controls.npz"
    controls_hash = digest_file(controls_path)
    if any(row["control_arrays_sha256"] != controls_hash for row in fit):
        raise ValueError("fit workers disagree about their construction basis")
    with np.load(controls_path, allow_pickle=False) as controls:
        p = controls["p"]
        actions, gradients = [], []
        for source, receipt in zip(fit_paths, fit):
            path = source / "arrays.npz"
            if digest_file(path) != receipt["arrays_sha256"]:
                raise ValueError("fit worker physical data changed")
            with np.load(path, allow_pickle=False) as data:
                actions.append(data["action"])
                gradients.append(data["gradient"])
        e, singular, mean_action, mean_gradient = fit_enrichment(p, actions, gradients)
        rank = e.shape[1]
        comparator = control_bases(controls, rank)
    all_bases = {"expanded": e, "bpd4": p, **comparator}
    if fit[0]["weight_norm"] != fit[1]["weight_norm"]:
        raise ValueError("fit workers disagree about their checkpoint weight")
    dose = 0.005 * fit[0]["weight_norm"]
    directions = {name: signed_descent(b, mean_gradient, dose) for name, b in all_bases.items()}
    full_norm = np.linalg.norm(mean_gradient)
    directions["full_gradient"] = -dose * mean_gradient / full_norm if full_norm > 0 else None
    contrasts = (gradients[0].astype(np.float64) - gradients[1]) @ p
    covariance = np.outer(contrasts, contrasts) / 2
    cov_norm = np.linalg.norm(contrasts)
    # Two-root covariance has one nonzero mode at most. Fix an arbitrary
    # orientation for serialization, and score both signs separately.
    directions["covariance"] = dose * p @ (contrasts / cov_norm) if cov_norm > 0 else None
    directions["no_op"] = np.zeros_like(mean_gradient)
    edits = {f"edit_{arm}": d.astype(np.float32) for arm, d in directions.items() if d is not None}
    np.savez_compressed(destination / "directions.npz", basis=e, **edits)
    result = {
        "fit_seed": fit[0]["fit_seed"], "construction_roots": [r["root"] for r in fit],
        "fit_raw_arrays": [r["arrays_sha256"] for r in fit],
        "controls_sha256": controls_hash, "directions_sha256": digest_file(destination / "directions.npz"),
        "basis_rank": rank, "seed_rank": p.shape[1], "rank_threshold_relative_to_action": 1e-8,
        "residual_singular_values": singular.tolist(),
        "orthogonality_max_abs": float(np.max(np.abs(e.T @ e - np.eye(rank)))),
        "construction_seed_action_leakage": {"p": leakage(p, mean_action), "e": leakage(e, mean_action)},
        "projected_fit_gradient_norm_fraction": {name: fraction(b, mean_gradient) for name, b in all_bases.items()},
        "measured_site_weight_norm": fit[0]["weight_norm"],
        "covariance_rank_at_most_one": True, "covariance_rank": int(cov_norm > 0),
        "two_root_covariance": covariance.tolist(),
        "arms": {
            name: {
                "available": directions[name] is not None,
                "expected_dose": 0.0 if name == "no_op" else dose,
                "first_order_fit_loss_change": None if directions[name] is None else float(
                    mean_gradient @ edits[f"edit_{name}"].astype(np.float64)
                ),
            } for name in ARMS
        },
    }
    write_json(destination / "construction.json", result)
    return result


def audit_fit(blocks, controls_path, frozen, destination):
    metadata, arrays = [], []
    for directory in blocks:
        m = read_json(directory / "worker.json")
        a = directory / "arrays.npz"
        if digest_file(a) != m["arrays_sha256"]:
            raise ValueError("raw audit array hash mismatch")
        with np.load(a, allow_pickle=False) as data:
            arrays.append((data["gradient"], data["action"]))
        metadata.append(m)
    if metadata[0]["root"] != metadata[1]["root"] or not np.array_equal(arrays[0][0], arrays[1][0]):
        raise ValueError("audit blocks disagree on root or gradient")
    action = np.column_stack([row[1] for row in arrays]).astype(np.float64)
    if digest_file(destination / "directions.npz") != frozen["directions_sha256"]:
        raise ValueError("frozen basis changed during independent audit")
    with np.load(destination / "directions.npz", allow_pickle=False) as data:
        e = data["basis"]
    if metadata[0]["columns"] + metadata[1]["columns"] != list(range(e.shape[1])):
        raise ValueError("incomplete audit columns")
    with np.load(controls_path, allow_pickle=False) as controls:
        matched = control_bases(controls, e.shape[1])
    p = e[:, :frozen["seed_rank"]]
    g = arrays[0][0].astype(np.float64)
    seed_action = action[:, :p.shape[1]]
    new_action = action[:, p.shape[1]:]
    seed_p, seed_e, full_e = leakage(p, seed_action), leakage(e, seed_action), leakage(e, action)
    block = e.T @ action
    block_norm = np.linalg.norm(block)
    result = {
        "fit_seed": frozen["fit_seed"], "audit_root": metadata[0]["root"],
        "basis_rank": e.shape[1], "added_columns_measured": new_action.shape[1],
        "audit_raw_arrays": [m["arrays_sha256"] for m in metadata],
        "seed_action_leakage_in_p": seed_p, "seed_action_leakage_in_e": seed_e,
        "expanded_action_leakage_in_e": full_e,
        "added_directions_action_leakage_in_e": leakage(e, new_action),
        "matched_control_seed_action_leakage": {name: leakage(b, seed_action) for name, b in matched.items()},
        "projected_audit_gradient_norm_fraction": {
            name: fraction(b, g) for name, b in {"p": p, "e": e, **matched}.items()
        },
        "action_norms": {"seed": float(np.linalg.norm(seed_action)), "expanded": float(np.linalg.norm(action)),
                         "added": float(np.linalg.norm(new_action))},
        "projected_curvature": block.tolist(),
        "projected_relative_asymmetry": None if block_norm == 0 else float(np.linalg.norm(block - block.T) / block_norm),
        "closure_passed": seed_p is not None and seed_e is not None and full_e is not None
        and seed_e <= .90 and full_e <= .90 and seed_e < seed_p,
    }
    write_json(destination / "audit.json", result)
    return result
