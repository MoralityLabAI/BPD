"""Capture validation and matched finite edits for native tracing adapters."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import numpy as np

SPLITS = {"train", "calibration", "evaluation"}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_capture(captures, manifest):
    meta = json.loads(Path(manifest).read_text())
    if meta.get("schema") != "swl01/activation-capture/v1":
        raise ValueError("unknown activation capture schema")
    if meta.get("complete") is False:
        raise ValueError("capture is incomplete; finish the declared coverage before analysis")
    with np.load(captures, allow_pickle=False) as arrays:
        h = np.asarray(arrays["activations"])
    if h.ndim != 3 or min(h.shape) < 1 or h.dtype.kind != "f" or not np.isfinite(h).all():
        raise ValueError("activations must be finite [cases, visits, hidden]")
    rows, visits = meta.get("rows", []), meta.get("visits", [])
    if len(rows) != h.shape[0] or len(visits) != h.shape[1]:
        raise ValueError("capture/manifest shape mismatch")
    if meta.get("expected_cases", len(rows)) != len(rows):
        raise ValueError("capture case count differs from declared coverage")
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate case IDs")
    root_splits = {}
    for row in rows:
        if row.get("split") not in SPLITS or not row.get("root_id"):
            raise ValueError("every case needs a root and declared split")
        if type(row.get("read_position")) is not int or row["read_position"] < 0:
            raise ValueError("read position must be a nonnegative token index")
        for key in ("prompt_sha256", "token_ids_sha256"):
            if row.get(key) is not None and not re.fullmatch(r"[0-9a-f]{64}", str(row[key])):
                raise ValueError(f"invalid row {key}")
        root = row["root_id"]
        if root in root_splits and root_splits[root] != row["split"]:
            raise ValueError("a generator root crosses training/calibration/evaluation")
        root_splits[root] = row["split"]
    addresses = []
    for visit in visits:
        if any(key not in visit for key in ("visit", "physical_layer", "pass", "hook")):
            raise ValueError("visit must bind physical layer, pass and hook")
        addresses.append((visit["visit"], visit["physical_layer"], visit["pass"], visit["hook"]))
    if len(set(addresses)) != len(visits):
        raise ValueError("duplicate visit addresses")
    for key in ("source_sha256", "tokenizer_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(meta.get(key, ""))):
            raise ValueError(f"capture needs {key}")
    checkpoint = meta.get("checkpoint_sha256")
    if checkpoint is None:
        if not meta.get("model_id"):
            raise ValueError("remote captures need the exact model ID")
        meta["provenance_status"] = "remote_id_only"
    elif not re.fullmatch(r"[0-9a-f]{64}", str(checkpoint)):
        raise ValueError("invalid checkpoint hash")
    else:
        meta["provenance_status"] = "checkpoint_bytes_identified"
    expected = meta.get("capture_sha256")
    actual = file_sha256(captures)
    if expected is not None and expected != actual:
        raise ValueError("capture digest mismatch")
    meta["validated_capture_sha256"] = actual
    return h, meta


def sae_donor_delta(sae, h, donor, features):
    """Changes selected coordinates while preserving the clean SAE residual."""
    z = sae.encode(h)
    donor_z = sae.encode(donor)
    replacement = z.copy()
    ids = np.asarray(features, dtype=int)
    if ids.ndim != 1 or len(set(ids.tolist())) != len(ids) or np.any(ids < 0) or np.any(ids >= z.shape[-1]):
        raise ValueError("invalid feature selection")
    replacement[..., ids] = donor_z[..., ids]
    return sae.edit(h, replacement) - h


def sae_ablation_delta(sae, h, features):
    z = sae.encode(h)
    ids = np.asarray(features, dtype=int)
    if ids.ndim != 1 or len(set(ids.tolist())) != len(ids) or np.any(ids < 0) or np.any(ids >= z.shape[-1]):
        raise ValueError("invalid feature selection")
    z[..., ids] = 0
    return sae.edit(h, z) - h


def select_sae_features(sae, h, target, rows, n_features=1):
    """Freeze feature IDs using root-balanced train/calibration correlations.

    These IDs support a preregistered intervention. Their association with a
    target gives no guarantee of a unique semantic or causal interpretation.
    """
    if len(rows) != len(h) or any(r.get("split") not in {"train", "calibration"} for r in rows):
        raise ValueError("feature selection accepts train/calibration rows only")
    target = np.asarray(target, dtype=float)
    if target.shape != (len(rows),) or not np.isfinite(target).all():
        raise ValueError("feature selection needs one finite target per case")
    z = sae.encode(h)
    if not 1 <= n_features <= z.shape[1]:
        raise ValueError("invalid selected feature count")
    roots, counts = np.unique([r["root_id"] for r in rows], return_counts=True)
    root_count = dict(zip(roots, counts))
    weights = np.array([1 / root_count[r["root_id"]] for r in rows], dtype=float)
    weights /= weights.sum()
    a = z - weights @ z
    b = target - weights @ target
    denominator = np.sqrt((weights @ (a*a)) * (weights @ (b*b)))
    correlations = np.divide(weights @ (a*b[:, None]), denominator,
                             out=np.zeros(z.shape[1]), where=denominator > 1e-12)
    ids = np.argsort(-np.abs(correlations), kind="stable")[:n_features]
    return ids.tolist(), {"selection": "absolute_root_balanced_correlation",
                         "feature_ids": ids.tolist(), "correlations": correlations[ids].tolist(),
                         "exposure_root_ids": roots.tolist(), "causal_semantics": "unverified"}


def reconstruction_delta(sae, h):
    """Explicit reconstruction-loss control, run separately from feature edits."""
    return sae.reconstruct(h) - np.asarray(h)


def reconstruction_head_fidelity(sae, h, full_head):
    """Evaluate an explicit reconstruction control through a supplied full head.

    full_head must return every vocabulary logit at the declared read site.
    This helper measures the supplied function; its provenance belongs in the
    native adapter receipt. A selected-token head cannot establish full fidelity.
    """
    clean = np.asarray(full_head(h), dtype=float)
    reconstructed = np.asarray(full_head(sae.reconstruct(h)), dtype=float)
    if clean.shape != reconstructed.shape or clean.ndim < 1 or not np.isfinite(clean).all() or not np.isfinite(reconstructed).all():
        raise ValueError("full head must return matching finite vocabulary logits")
    def log_softmax(x):
        shifted = x - x.max(axis=-1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    a, b = log_softmax(clean), log_softmax(reconstructed)
    return {"vocabulary_width": int(clean.shape[-1]),
            "max_abs_logit_change": float(np.max(np.abs(clean-reconstructed))),
            "mean_kl_clean_to_reconstruction": float(np.mean(np.sum(np.exp(a)*(a-b), axis=-1))),
            "mean_probability_l1": float(np.mean(np.sum(np.abs(np.exp(a)-np.exp(b)), axis=-1))),
            "argmax_agreement": float(np.mean(np.argmax(clean, axis=-1) == np.argmax(reconstructed, axis=-1))),
            "head_provenance": "supplied_callback_requires_native_receipt"}


def projection_donor_delta(h, donor, basis):
    """Donor difference within a train-frozen PCA or random orthonormal subspace."""
    h, donor, basis = map(np.asarray, (h, donor, basis))
    if h.shape != donor.shape or basis.ndim != 2 or basis.shape[0] != h.shape[-1]:
        raise ValueError("projection donor dimensions disagree")
    if not np.isfinite(basis).all() or not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-6):
        raise ValueError("control basis must have finite orthonormal columns")
    return ((donor-h) @ basis) @ basis.T


def bpd_component_write_delta(x, left, right, components, gain=-1.0):
    """Physical write from supplied native BPD factors W=left@right+residual.

    left is [out, components], right is [components, in]. The adapter must
    supply factor/checkpoint provenance and validate its reconstruction. This
    helper neither learns BPD factors nor treats an activation dictionary as W.
    """
    x, left, right = map(np.asarray, (x, left, right))
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0] or x.shape[-1] != right.shape[1]:
        raise ValueError("native factor dimensions disagree")
    ids = np.asarray(components, dtype=int)
    if len(set(ids.tolist())) != len(ids) or np.any(ids < 0) or np.any(ids >= right.shape[0]):
        raise ValueError("invalid physical component selection")
    return gain * ((x @ right[ids].T) @ left[:, ids].T)


def matched_deltas(directions, requested_norm, *, minimum_retained_fraction=0.5, min_norm=1e-10):
    """Match all arms by down-scaling to their common physically available dose.

    Every raw direction is a finite proposed write. This function never amplifies
    a small SAE donor edit to conceal support failure. Ineligible panels retain
    their recorded status and receive no scientific causal comparison.
    """
    if not directions or requested_norm <= 0 or not 0 <= minimum_retained_fraction <= 1:
        raise ValueError("invalid dose request")
    arrays = {name: np.asarray(delta, dtype=np.float64) for name, delta in directions.items()}
    if len({x.shape for x in arrays.values()}) != 1 or not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("physical directions need identical finite shapes")
    norms = {name: float(np.linalg.norm(x)) for name, x in arrays.items()}
    common = min(requested_norm, min(norms.values()))
    fraction = common / requested_norm
    eligible = common > min_norm and fraction >= minimum_retained_fraction
    scaled = {name: (x * (common / norms[name]) if norms[name] > min_norm else np.zeros_like(x))
              for name, x in arrays.items()}
    return scaled, {"requested_l2": requested_norm, "common_l2": common,
                    "retained_fraction": fraction, "raw_l2": norms, "eligible": eligible,
                    "reason": None if eligible else "insufficient_common_physical_support"}


def apply_and_measure(h, delta, *, readout=None, target_l2=None, tolerance=0.01):
    """Round through the actual state dtype, then audit the delivered edit."""
    h = np.asarray(h)
    proposed = np.asarray(delta)
    if h.shape != proposed.shape or h.dtype.kind != "f" or not np.isfinite(h).all() or not np.isfinite(proposed).all():
        raise ValueError("state and edit need identical floating-point shapes")
    edited = (h.astype(np.float64) + proposed).astype(h.dtype)
    actual = edited.astype(np.float64) - h.astype(np.float64)
    norm = float(np.linalg.norm(actual))
    requested = float(np.linalg.norm(proposed)) if target_l2 is None else float(target_l2)
    if not np.isfinite(requested) or requested < 0 or not 0 <= tolerance < 1:
        raise ValueError("invalid delivered-dose audit tolerance or target")
    eligible = bool(np.isfinite(edited).all() and abs(norm-requested) <= tolerance * max(requested, 1e-12))
    audit = {"delivered_l2": norm, "delivered_rms": float(np.sqrt(np.mean(actual**2))),
             "requested_l2": requested, "state_l2_before": float(np.linalg.norm(h.astype(np.float64))),
             "state_l2_after": float(np.linalg.norm(edited.astype(np.float64))),
             "dtype": str(h.dtype), "dose_eligible": eligible, "full_head_response": None}
    if readout is not None:
        clean_p, edited_p = np.asarray(readout(h)), np.asarray(readout(edited))
        if clean_p.shape != edited_p.shape or not np.isfinite(clean_p).all() or not np.isfinite(edited_p).all():
            raise ValueError("readout returned invalid full-head vectors")
        audit["full_head_response"] = {"width": int(clean_p.shape[-1]),
                                     "max_abs_change": float(np.max(np.abs(clean_p-edited_p)))}
    return edited, audit
