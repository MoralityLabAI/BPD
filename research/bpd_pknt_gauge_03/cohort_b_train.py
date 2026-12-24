"""Train and freeze 16 independent small RNN/GRU models (8 TanhRNN + 8 GRU, d=8) on RevReg2Track.

Uses strictly `train_split` from `sealed_splits_data.json` (512 sequences, horizons T in {4, 6}).
NEVER touches `calibration_split_readout_blind` or `eval_split_fresh_roots`.
Saves frozen, portable JSON checkpoints under `checkpoints/<model_id>.json` + manifest.
CPU only; deterministic per independent model initialization seed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from split_generator import NUM_OPCODES

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"


def _seed_from_id(model_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"BPD-PKNT-GAUGE-03::MODEL::{model_id}".encode("utf-8")).digest()[:4], "big")


class SmallTanhRNN(nn.Module):
    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.d = d
        self.cell = nn.RNNCell(NUM_OPCODES, d, nonlinearity="tanh")
        self.head_vis = nn.Linear(d, 1)
        self.head_del = nn.Linear(d, 1)

    def forward(self, x_onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_onehot: (B, T, 5)
        B, T, _ = x_onehot.shape
        h = torch.zeros(B, self.d, dtype=x_onehot.dtype)
        vis_logits = []
        for t in range(T):
            h = self.cell(x_onehot[:, t, :], h)
            vis_logits.append(self.head_vis(h).squeeze(-1))
        del_logit = self.head_del(h).squeeze(-1)
        return torch.stack(vis_logits, dim=1), del_logit

    def export_weights(self) -> dict[str, Any]:
        return {
            "arch": "tanh_rnn",
            "state_dim": self.d,
            "input_dim": NUM_OPCODES,
            "W_ih": self.cell.weight_ih.detach().cpu().double().tolist(),  # (d, 5)
            "W_hh": self.cell.weight_hh.detach().cpu().double().tolist(),  # (d, d)
            "b_h": (self.cell.bias_ih.detach() + self.cell.bias_hh.detach()).cpu().double().tolist(),  # (d,)
            "w_vis": self.head_vis.weight.detach().cpu().double().squeeze(0).tolist(),  # (d,)
            "b_vis": float(self.head_vis.bias.detach().cpu().double().item()),
            "w_del": self.head_del.weight.detach().cpu().double().squeeze(0).tolist(),  # (d,)
            "b_del": float(self.head_del.bias.detach().cpu().double().item()),
        }


class SmallGRU(nn.Module):
    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.d = d
        self.cell = nn.GRUCell(NUM_OPCODES, d)
        self.head_vis = nn.Linear(d, 1)
        self.head_del = nn.Linear(d, 1)

    def forward(self, x_onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x_onehot.shape
        h = torch.zeros(B, self.d, dtype=x_onehot.dtype)
        vis_logits = []
        for t in range(T):
            h = self.cell(x_onehot[:, t, :], h)
            vis_logits.append(self.head_vis(h).squeeze(-1))
        del_logit = self.head_del(h).squeeze(-1)
        return torch.stack(vis_logits, dim=1), del_logit

    def export_weights(self) -> dict[str, Any]:
        # PyTorch GRUCell stores rows stacked as [r, z, n] (each of size d)
        return {
            "arch": "gru",
            "state_dim": self.d,
            "input_dim": NUM_OPCODES,
            "W_ih": self.cell.weight_ih.detach().cpu().double().tolist(),  # (3d, 5) [r, z, n]
            "W_hh": self.cell.weight_hh.detach().cpu().double().tolist(),  # (3d, d) [r, z, n]
            "b_ih": self.cell.bias_ih.detach().cpu().double().tolist(),    # (3d,)
            "b_hh": self.cell.bias_hh.detach().cpu().double().tolist(),    # (3d,)
            "w_vis": self.head_vis.weight.detach().cpu().double().squeeze(0).tolist(),
            "b_vis": float(self.head_vis.bias.detach().cpu().double().item()),
            "w_del": self.head_del.weight.detach().cpu().double().squeeze(0).tolist(),
            "b_del": float(self.head_del.bias.detach().cpu().double().item()),
        }


def _pack_horizon_batch(items: list[dict[str, Any]], horizon: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sub = [it for it in items if it["horizon"] == horizon]
    B = len(sub)
    x = torch.zeros(B, horizon, NUM_OPCODES, dtype=torch.float32)
    a = torch.zeros(B, horizon, dtype=torch.float32)
    b = torch.zeros(B, dtype=torch.float32)
    for i, it in enumerate(sub):
        for t, op in enumerate(it["seq"]):
            x[i, t, op] = 1.0
            a[i, t] = float(it["a_seq"][t])
        b[i] = float(it["b_final"])
    return x, a, b


def train_one_model(
    model_id: str,
    arch: str,
    x4: torch.Tensor,
    a4: torch.Tensor,
    b4: torch.Tensor,
    x6: torch.Tensor,
    a6: torch.Tensor,
    b6: torch.Tensor,
    epochs: int = 380,
    lr: float = 0.015,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    seed = _seed_from_id(model_id)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model: nn.Module = SmallTanhRNN(d=8) if arch == "tanh_rnn" else SmallGRU(d=8)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    first_loss = None
    last_loss = None
    for _ in range(epochs):
        opt.zero_grad()
        v4, d4 = model(x4)
        v6, d6 = model(x6)
        loss = (
            0.5 * (bce(v4, a4) + bce(v6, a6))
            + 1.0 * (bce(d4, b4) + bce(d6, b6))
        )
        if first_loss is None:
            first_loss = float(loss.item())
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        v4, d4 = model(x4)
        v6, d6 = model(x6)
        acc_a4 = float(((v4 >= 0).float() == a4).float().mean().item())
        acc_b4 = float(((d4 >= 0).float() == b4).float().mean().item())
        acc_a6 = float(((v6 >= 0).float() == a6).float().mean().item())
        acc_b6 = float(((d6 >= 0).float() == b6).float().mean().item())

    ckpt = {
        "schema": "bpd-pknt-gauge-03-frozen-checkpoint/v1",
        "model_id": model_id,
        "init_seed": seed,
        "training_split_only": True,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "train_metrics": {
            "first_loss": round(first_loss or 0.0, 6),
            "last_loss": round(last_loss or 0.0, 6),
            "train_acc_a_T4": round(acc_a4, 6),
            "train_acc_b_T4": round(acc_b4, 6),
            "train_acc_a_T6": round(acc_a6, 6),
            "train_acc_b_T6": round(acc_b6, 6),
            "train_wall_s": round(elapsed, 3),
        },
        "weights": model.export_weights(),
    }
    return ckpt


def train_all_models() -> dict[str, Any]:
    torch.set_num_threads(2)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads((HERE / "sealed_splits_data.json").read_text(encoding="utf-8"))
    train_items = splits["train_split"]
    x4, a4, b4 = _pack_horizon_batch(train_items, 4)
    x6, a6, b6 = _pack_horizon_batch(train_items, 6)

    specs = (
        [(f"rnn_s{i:02d}", "tanh_rnn") for i in range(8)]
        + [(f"gru_s{i:02d}", "gru") for i in range(8)]
    )

    manifest_entries: list[dict[str, Any]] = []
    for model_id, arch in specs:
        ckpt = train_one_model(model_id, arch, x4, a4, b4, x6, a6, b6)
        p = CKPT_DIR / f"{model_id}.json"
        raw = (json.dumps(ckpt, indent=2, sort_keys=True) + "\n").encode("utf-8")
        p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        manifest_entries.append({
            "model_id": model_id,
            "arch": arch,
            "init_seed": ckpt["init_seed"],
            "file": f"checkpoints/{model_id}.json",
            "sha256": sha,
            "train_metrics": ckpt["train_metrics"],
        })
        tm = ckpt["train_metrics"]
        print(
            f"{model_id} ({arch}): loss {tm['first_loss']:.3f}->{tm['last_loss']:.4f} "
            f"T4(a={tm['train_acc_a_T4']:.3f},b={tm['train_acc_b_T4']:.3f}) "
            f"T6(a={tm['train_acc_a_T6']:.3f},b={tm['train_acc_b_T6']:.3f}) [{tm['train_wall_s']:.2f}s]"
        )

    manifest = {
        "schema": "bpd-pknt-gauge-03-checkpoints-manifest/v1",
        "total_independent_models": len(manifest_entries),
        "architectures": {"tanh_rnn": 8, "gru": 8},
        "models": manifest_entries,
    }
    (CKPT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


if __name__ == "__main__":
    train_all_models()
