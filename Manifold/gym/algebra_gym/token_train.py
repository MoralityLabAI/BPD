"""CPU token-model fits. Training records only train/dev metrics.

Confirmation evaluation is an explicit, separate caller action. The final
checkpoint always comes from the requested final update, without test selection.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .token_model import ARMS, TokenModel, auxiliary_loss, bank_diagnostics, linear_cka
from .splits import validate_split


DEFAULT_CONFIG = {
    "steps": 320, "batch": 64, "width": 32, "heads": 2, "depth": 4,
    "lr": 0.003, "weight_decay": 0.01, "weight": 0.5, "warm_fraction": 0.05,
    "anchor_weight": 1.0, "bank_law_weight": 1.0, "cka_weight": 1.0,
    "eval_every": 80, "threads": 1,
}


def partition_ids(manifest, partition):
    if partition in manifest:
        values = manifest[partition]
    elif "partitions" in manifest:
        values = manifest["partitions"][partition]
    elif "splits" in manifest:
        values = manifest["splits"][partition]
    else:
        raise KeyError(f"manifest does not contain {partition}")
    ids = np.asarray(values, dtype=np.int64)
    if ids.ndim != 1 or len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("partition IDs must be a nonempty unique 1-D sequence")
    return ids


def _hash_array(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<i8").tobytes()).hexdigest()


def _state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_training_batch(pair_ids, allowed_ids, order):
    ids = np.asarray(pair_ids, dtype=np.int64)
    if np.any(ids < 0) or np.any(ids >= order * order) or not np.isin(ids, allowed_ids).all():
        raise ValueError("training/auxiliary batch contains a forbidden pair")


def _pair_tensors(group, ids):
    ids = np.asarray(ids, dtype=np.int64)
    ab_np = np.column_stack((ids // group.order, ids % group.order))
    ab = torch.tensor(ab_np, dtype=torch.long)
    labels = np.asarray(group.table)[ab_np[:, 0], ab_np[:, 1]]
    return ab, torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def evaluate_token(model, group, pair_ids, depth=4, include_predictions=False):
    """Evaluate only the explicit requested pair IDs; callers own split access."""
    was_training = model.training
    model.eval()
    ab, labels = _pair_tensors(group, pair_ids)
    coords = torch.tensor(np.asarray(group.coords), dtype=torch.float32)
    logits, states = model(ab, depth)
    prediction = logits.argmax(1)
    predicted_coords = model.coordinate_head(states[-1])
    coordinate_prediction = torch.cdist(predicted_coords, coords).argmin(1)
    row = {
        "count": len(labels), "correct": int((prediction == labels).sum().item()),
        "accuracy": (prediction == labels).float().mean().item(),
        "nll": F.cross_entropy(logits, labels).item(),
        "output_cka": linear_cka(states[-1], coords[labels]).item(),
        "coordinate_mse": F.mse_loss(predicted_coords, coords[labels]).item(),
        "coordinate_decode_accuracy": (coordinate_prediction == labels).float().mean().item(),
        "pair_ids_sha256": _hash_array(pair_ids),
    }
    if include_predictions:
        row["pair_ids"] = np.asarray(pair_ids, dtype=np.int64).tolist()
        row["predictions"] = prediction.tolist()
        row["labels"] = labels.tolist()
    model.train(was_training)
    return row


@torch.no_grad()
def predict_pairs(model, pairs, depth=4):
    was_training = model.training
    model.eval()
    tensor = torch.as_tensor(np.asarray(pairs), dtype=torch.long)
    predictions = model(tensor, depth)[0].argmax(1).tolist()
    model.train(was_training)
    return predictions


@torch.no_grad()
def rollout_token(model, operands, initial=0, depth=4):
    """Discrete rollout: each predicted symbol is reencoded on the next step."""
    was_training = model.training
    model.eval()
    state = int(initial)
    trace = [state]
    for operand in operands:
        pair = torch.tensor([[state, int(operand)]], dtype=torch.long)
        state = int(model(pair, depth)[0].argmax(1).item())
        trace.append(state)
    model.train(was_training)
    return {"target": state, "trace": trace, "rollout_kind": "discrete_symbol_feedback"}


def train_token(group, manifest, arm, seed, config, out_dir):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = DEFAULT_CONFIG | dict(config)
    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for key in ("steps", "batch", "width", "heads", "depth", "eval_every", "threads"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= cfg["warm_fraction"] < 1:
        raise ValueError("warm_fraction must be in [0,1)")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(int(seed))
    validate_split(group, manifest)
    train_ids = partition_ids(manifest, "train")
    dev_ids = partition_ids(manifest, "dev")
    if np.intersect1d(train_ids, dev_ids).size:
        raise ValueError("train and dev overlap")
    model = TokenModel(group.order, group.dim, cfg["width"], cfg["heads"])
    initial_state_hash = _state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(20000 + int(seed))
    batches = train_ids[rng.integers(0, len(train_ids), size=(cfg["steps"], cfg["batch"]))]
    validate_training_batch(batches, train_ids, group.order)
    coords = torch.tensor(np.asarray(group.coords), dtype=torch.float32)
    warmup = math.ceil(cfg["steps"] * cfg["warm_fraction"])
    # Split validation can read the oracle table to check symbol coverage.
    # Fitting performs no confirmation model evaluation and sends no
    # confirmation targets to the optimizer.
    def snapshot(step):
        return {"step": step, "train": evaluate_token(model, group, train_ids, cfg["depth"]),
                "dev": evaluate_token(model, group, dev_ids, cfg["depth"]),
                "bank": bank_diagnostics(model, coords)}
    history = [snapshot(0)]
    total_start = time.perf_counter()
    train_seconds = 0.0
    last_components = {}
    model.train()
    for step, ids in enumerate(batches, 1):
        started = time.perf_counter()
        # All labels, geometry targets, law constraints, and anchors below refer
        # to these IDs. A batch guard protects future sampler changes.
        validate_training_batch(ids, train_ids, group.order)
        ab, labels = _pair_tensors(group, ids)
        optimizer.zero_grad(set_to_none=True)
        logits, hidden = model(ab, cfg["depth"])
        ce = F.cross_entropy(logits, labels)
        loss = ce
        if step > warmup and arm != "ce":
            aux, pieces = auxiliary_loss(model, group.family, ab, labels, hidden[-1], coords, arm,
                                        cfg["anchor_weight"], cfg["bank_law_weight"], cfg["cka_weight"])
            loss = loss + cfg["weight"] * aux
            last_components = {k: v.detach().item() for k, v in pieces.items()}
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at update {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_seconds += time.perf_counter() - started
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            history.append(snapshot(step))
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / "checkpoint.pt"
    checkpoint = {
        "model_state": model.state_dict(), "order": group.order, "dim": group.dim,
        "family": group.family, "parameter": group.parameter, "config": cfg,
        "arm": arm, "seed": int(seed), "manifest_sha256": manifest.get("sha256", manifest.get("manifest_sha256")),
    }
    torch.save(checkpoint, checkpoint_path)
    counts = np.bincount(batches.ravel(), minlength=group.order ** 2)
    aux_ids = batches[warmup:].ravel() if arm != "ce" else np.asarray([], dtype=np.int64)
    row = {
        "track": "learned_tokens", "group": group.name, "family": group.family,
        "parameter": group.parameter, "arm": arm, "seed": int(seed), "config": cfg,
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history, "train": history[-1]["train"], "dev": history[-1]["dev"],
        "bank": history[-1]["bank"], "last_auxiliary_components": last_components,
        "train_wall_seconds": train_seconds, "fit_wall_seconds": time.perf_counter() - total_start,
        "checkpoint": str(checkpoint_path.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "initial_state_sha256": initial_state_hash, "final_state_sha256": _state_hash(model),
        "training_examples": int(batches.size), "batch_ids_sha256": _hash_array(batches),
        "train_pair_ids_sha256": _hash_array(train_ids), "train_unique_pair_ids": np.flatnonzero(counts).tolist(),
        "train_pair_counts": counts.tolist(), "auxiliary_pair_ids_sha256": _hash_array(aux_ids),
        "auxiliary_unique_pair_ids": np.unique(aux_ids).tolist(),
        "evaluated_partitions": ["train", "dev"], "checkpoint_selection": "fixed_final_update",
        "wrong_law": "compose(phi(1), compose(E(a), E(b)))" if arm == "wrong_hom" else None,
        "rollout_kind": "discrete_symbol_feedback",
    }
    (destination / "fit.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def load_token(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = TokenModel(checkpoint["order"], checkpoint["dim"], cfg["width"], cfg["heads"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
