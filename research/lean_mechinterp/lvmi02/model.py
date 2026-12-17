"""LVMI02 3-visit (and 2-visit extrapolation) integer transformer semantics & trainer.

Exact integer deployment semantics use only the Python standard library.
Training uses float64 with straight-through estimators (STE) for round/floor
and is verified exhaustively for bit-exact forward parity against the integer
evaluator on every saved checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from task import (
    D_FF,
    D_MODEL,
    N_CLASSES,
    N_TOKENS,
    OP_NAMES,
    SCALE,
    V1_CANONICAL_4,
    V1_PREFIXES,
    V2_RECIPIENTS,
    embed_init,
    embed_op,
)

SCHEMA = "LVMI02/integer-transformer/v1"
ARCHITECTURES = ("tied", "untied")
TREATMENTS = ("v1_causal_iit", "task_only")


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value))


def _is_int(x: Any) -> bool:
    return type(x) is int


def _check_vec(value: Any, length: int, label: str) -> None:
    if not isinstance(value, list) or len(value) != length or any(not _is_int(v) for v in value):
        raise ValueError(f"malformed integer vector {label} (expected len {length})")


def _check_mat(value: Any, rows: int, cols: int, label: str) -> None:
    if not isinstance(value, list) or len(value) != rows:
        raise ValueError(f"malformed integer matrix {label} (expected {rows}x{cols})")
    for row in value:
        _check_vec(row, cols, label)


def validate_model(model: dict[str, Any]) -> None:
    """Fail-closed validation of exported LVMI02 integer transformer JSON."""
    if not isinstance(model, dict):
        raise ValueError("model must be a JSON object")
    expected = {
        "schema": SCHEMA,
        "d_model": D_MODEL,
        "d_ff": D_FF,
        "n_tokens": N_TOKENS,
        "n_classes": N_CLASSES,
        "attention": "uniform_qk_zero",
        "activation": "relu",
        "arithmetic": "unbounded_integer_floor_division",
    }
    for key, val in expected.items():
        if model.get(key) != val or (isinstance(val, int) and not _is_int(model.get(key))):
            raise ValueError(f"unsupported {key}: {model.get(key)!r}")
    depth = model.get("depth")
    if not _is_int(depth) or depth not in (2, 3):
        raise ValueError(f"depth must be integer 2 or 3, got {depth!r}")
    scale = model.get("scale")
    if not _is_int(scale) or scale <= 0:
        raise ValueError("scale must be a positive integer")
    arch = model.get("architecture")
    if arch not in ARCHITECTURES:
        raise ValueError(f"unsupported architecture: {arch!r}")
    if arch == "untied" and depth != 3:
        raise ValueError("untied comparator is defined for depth=3")
    blocks = model.get("blocks")
    expected_blocks = 1 if arch == "tied" else depth
    if not isinstance(blocks, list) or len(blocks) != expected_blocks:
        raise ValueError(f"expected {expected_blocks} blocks for {arch} depth={depth}")
    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"block {idx} must be a JSON object")
        _check_mat(block.get("attention_weight"), D_MODEL, D_MODEL, f"blocks[{idx}].attention_weight")
        _check_vec(block.get("attention_bias"), D_MODEL, f"blocks[{idx}].attention_bias")
        _check_mat(block.get("mlp_in_weight"), D_FF, D_MODEL, f"blocks[{idx}].mlp_in_weight")
        _check_vec(block.get("mlp_in_bias"), D_FF, f"blocks[{idx}].mlp_in_bias")
        _check_mat(block.get("mlp_out_weight"), D_MODEL, D_FF, f"blocks[{idx}].mlp_out_weight")
        _check_vec(block.get("mlp_out_bias"), D_MODEL, f"blocks[{idx}].mlp_out_bias")
    _check_mat(model.get("head_weight"), N_CLASSES, D_MODEL, "head_weight")
    _check_vec(model.get("head_bias"), N_CLASSES, "head_bias")


def affine(weight: list[list[int]], bias: list[int], x: list[int], scale: int) -> list[int]:
    return [
        sum(w * v for w, v in zip(row, x, strict=True)) // scale + b
        for row, b in zip(weight, bias, strict=True)
    ]


def inject_op(state: list[list[int]], op_name: str, scale: int) -> list[list[int]]:
    """Overwrite Token 2 with op_name's integer embedding (online causal step)."""
    out = [row[:] for row in state]
    out[2] = embed_op(op_name, scale)
    return out


def block_forward(block: dict[str, Any], state: list[list[int]], scale: int) -> list[list[int]]:
    mean = [sum(token[c] for token in state) // N_TOKENS for c in range(D_MODEL)]
    att = affine(block["attention_weight"], block["attention_bias"], mean, scale)
    result: list[list[int]] = []
    for token in state:
        residual = [token[c] + att[c] for c in range(D_MODEL)]
        hidden = [max(0, z) for z in affine(block["mlp_in_weight"], block["mlp_in_bias"], residual, scale)]
        update = affine(block["mlp_out_weight"], block["mlp_out_bias"], hidden, scale)
        result.append([residual[c] + update[c] for c in range(D_MODEL)])
    return result


def block_for_visit(model: dict[str, Any], visit_index: int) -> dict[str, Any]:
    """visit_index is 0-based (0 = Visit 1, 1 = Visit 2, 2 = Visit 3)."""
    if model["architecture"] == "tied":
        return model["blocks"][0]
    return model["blocks"][visit_index]


def step_visit(model: dict[str, Any], state: list[list[int]], op_name: str, visit_index: int) -> list[list[int]]:
    scale = model["scale"]
    return block_forward(block_for_visit(model, visit_index), inject_op(state, op_name, scale), scale)


def head_logits(model: dict[str, Any], state: list[list[int]]) -> list[int]:
    return affine(model["head_weight"], model["head_bias"], state[3], model["scale"])


def argmax4(logits: list[int]) -> int:
    """Deterministic argmax over 4 integer logits (smallest index breaks ties)."""
    best_idx = 0
    best_val = logits[0]
    for idx in range(1, 4):
        if logits[idx] > best_val:
            best_val = logits[idx]
            best_idx = idx
    return best_idx


def strict_margin(logits: list[int], target: int) -> int:
    best_other = max(logits[c] for c in range(4) if c != target)
    return logits[target] - best_other


def visit1_state(model: dict[str, Any], prefix1: tuple[int, int, str]) -> list[list[int]]:
    s0, nu, op1 = prefix1
    h0 = embed_init(s0, nu, model["scale"])
    return step_visit(model, h0, op1, 0)


def visit2_state(model: dict[str, Any], prefix2: tuple[int, int, str, str]) -> list[list[int]]:
    s0, nu, op1, op2 = prefix2
    h1 = visit1_state(model, (s0, nu, op1))
    return step_visit(model, h1, op2, 1)


def resume_from_v1_to_v2(model: dict[str, Any], state_v1: list[list[int]], op2: str) -> list[list[int]]:
    return step_visit(model, state_v1, op2, 1)


def resume_from_v2_to_logits(model: dict[str, Any], state_v2: list[list[int]], op3: str) -> list[int]:
    h3 = step_visit(model, state_v2, op3, 2)
    return head_logits(model, h3)


def resume_from_v1_to_v2_logits(model: dict[str, Any], state_v1: list[list[int]], op2: str) -> list[int]:
    """For 2-visit models evaluated at 2 inference visits."""
    h2 = step_visit(model, state_v1, op2, 1)
    return head_logits(model, h2)


def resume_from_v1_to_v3_logits(model: dict[str, Any], state_v1: list[list[int]], op2: str, op3: str) -> list[int]:
    h2 = step_visit(model, state_v1, op2, 1)
    h3 = step_visit(model, h2, op3, 2)
    return head_logits(model, h3)


def clean_3visit_logits(model: dict[str, Any], prefix2: tuple[int, int, str, str], op3: str) -> list[int]:
    return resume_from_v2_to_logits(model, visit2_state(model, prefix2), op3)


def clean_2visit_logits(model: dict[str, Any], prefix1: tuple[int, int, str], op2: str) -> list[int]:
    return resume_from_v1_to_v2_logits(model, visit1_state(model, prefix1), op2)


def persistent_state_radius_sq(state: list[list[int]]) -> int:
    """Exact integer squared L2 norm of the minimal causally upstream bundle (Tokens 0, 1, 3)."""
    return sum(v * v for tok_idx in (0, 1, 3) for v in state[tok_idx])


def build_torch_model(architecture: str, seed: int, scale: int = SCALE, depth: int = 3):
    """Lazily build the float64 straight-through integer transformer on CPU."""
    import torch
    from torch import nn

    if architecture not in ARCHITECTURES or depth not in (2, 3) or not _is_int(scale) or scale <= 0:
        raise ValueError("invalid architecture, depth, or scale")
    if architecture == "untied" and depth != 3:
        raise ValueError("untied requires depth=3")
    torch.manual_seed(seed)

    class RoundSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.round(x)

        @staticmethod
        def backward(ctx, grad):
            return grad

    class FloorSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.floor(x)

        @staticmethod
        def backward(ctx, grad):
            return grad

    ste_round = RoundSTE.apply
    ste_floor = FloorSTE.apply
    numeric_bounds: list[float] = []
    audit_enabled = [False]

    class IntegerLinear(nn.Module):
        def __init__(self, n_in: int, n_out: int, std: float = 0.25):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(n_out, n_in, dtype=torch.float64) * std)
            self.bias = nn.Parameter(torch.zeros(n_out, dtype=torch.float64))

        def forward(self, x):
            weight = ste_round(self.weight * scale)
            bias = ste_round(self.bias * scale)
            if audit_enabled[0]:
                numeric_bounds.append(float((x.detach().abs() @ weight.detach().abs().T).max()))
                numeric_bounds.append(float(bias.detach().abs().max()))
            return ste_floor(x @ weight.T / scale) + bias

        def export(self):
            return (
                torch.round(self.weight.detach() * scale).to(torch.int64).tolist(),
                torch.round(self.bias.detach() * scale).to(torch.int64).tolist(),
            )

    class IntegerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = IntegerLinear(D_MODEL, D_MODEL, std=0.25)
            self.mlp_in = IntegerLinear(D_MODEL, D_FF, std=0.25)
            self.mlp_out = IntegerLinear(D_FF, D_MODEL, std=0.10)

        def forward(self, x):
            if audit_enabled[0]:
                numeric_bounds.append(float(x.detach().abs().sum(dim=-2).max()))
            mean = ste_floor(x.sum(dim=-2) / N_TOKENS)
            residual = x + self.attention(mean).unsqueeze(-2)
            return residual + self.mlp_out(torch.relu(self.mlp_in(residual)))

        def export(self):
            out = {}
            for name in ("attention", "mlp_in", "mlp_out"):
                w, b = getattr(self, name).export()
                out[name + "_weight"] = w
                out[name + "_bias"] = b
            return out

    class IntegerCrossVisitTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            first = IntegerBlock()
            if architecture == "tied":
                self.blocks = nn.ModuleList([first])
            else:
                self.blocks = nn.ModuleList([first, copy.deepcopy(first), copy.deepcopy(first)])
            self.head = IntegerLinear(D_MODEL, N_CLASSES, std=0.25)
            self.architecture = architecture
            self.scale = scale
            self.depth = depth

        def _block(self, visit_index: int):
            return self.blocks[0] if self.architecture == "tied" else self.blocks[visit_index]

        def step(self, state, op_emb, visit_index: int):
            # Overwrite Token 2 with current op embedding without in-place autograd violation
            nxt = torch.stack([state[:, 0, :], state[:, 1, :], op_emb, state[:, 3, :]], dim=1)
            return self._block(visit_index)(nxt)

        def readout(self, state):
            return self.head(state[:, 3, :])

        def forward_visits(self, h0, op_embs: list):
            h = h0
            for idx, op_emb in enumerate(op_embs):
                h = self.step(h, op_emb, idx)
            return self.readout(h)

        def export(self) -> dict[str, Any]:
            hw, hb = self.head.export()
            result = {
                "schema": SCHEMA,
                "architecture": self.architecture,
                "depth": self.depth,
                "scale": self.scale,
                "d_model": D_MODEL,
                "d_ff": D_FF,
                "n_tokens": N_TOKENS,
                "n_classes": N_CLASSES,
                "attention": "uniform_qk_zero",
                "activation": "relu",
                "arithmetic": "unbounded_integer_floor_division",
                "blocks": [b.export() for b in self.blocks],
                "head_weight": hw,
                "head_bias": hb,
            }
            validate_model(result)
            return result

        def continuous_state(self) -> dict[str, Any]:
            return {name: p.detach().cpu().tolist() for name, p in self.named_parameters()}

        def begin_numeric_audit(self) -> None:
            numeric_bounds.clear()
            audit_enabled[0] = True

        def end_numeric_audit(self) -> float:
            audit_enabled[0] = False
            return max(numeric_bounds, default=0.0)

    return IntegerCrossVisitTransformer()


def audit_torch_parity(torch_model) -> dict[str, Any]:
    """Compare float64 STE forward against arbitrary-precision Python integer inference."""
    import torch

    exported = torch_model.export()
    scale = exported["scale"]
    op_table = {name: torch.tensor(embed_op(name, scale), dtype=torch.float64) for name in OP_NAMES}
    mismatches = []
    n_compared = 0

    torch_model.begin_numeric_audit()
    with torch.no_grad():
        # Check all 8 Visit-1 states
        for idx, p1 in enumerate(V1_PREFIXES):
            h0 = torch.tensor([embed_init(p1[0], p1[1], scale)], dtype=torch.float64)
            h1_t = torch_model.step(h0, op_table[p1[2]].unsqueeze(0), 0)[0].tolist()
            h1_i = visit1_state(exported, p1)
            n_compared += 1
            if h1_t != [[float(v) for v in row] for row in h1_i]:
                mismatches.append({"kind": "v1_state", "index": idx})

        # Check 2-visit logits on V1_CANONICAL_4 x 6 dev ops (if depth==2 or tied)
        if exported["depth"] == 2 or exported["architecture"] == "tied":
            for idx, p1 in enumerate(V1_CANONICAL_4):
                h0 = torch.tensor([embed_init(p1[0], p1[1], scale)], dtype=torch.float64)
                h1 = torch_model.step(h0, op_table[p1[2]].unsqueeze(0), 0)
                for op2 in ("ID", "INC", "DEC", "ADD2", "RST0", "RST2"):
                    h2 = torch_model.step(h1, op_table[op2].unsqueeze(0), 1)
                    lg_t = torch_model.readout(h2)[0].tolist()
                    lg_i = clean_2visit_logits(exported, p1, op2)
                    n_compared += 1
                    if lg_t != [float(v) for v in lg_i]:
                        mismatches.append({"kind": "clean_2visit", "index": idx, "op2": op2})

        # Check all 16 Visit-2 recipients x 6 dev ops (3-visit)
        for idx, p2 in enumerate(V2_RECIPIENTS):
            h0 = torch.tensor([embed_init(p2[0], p2[1], scale)], dtype=torch.float64)
            h1 = torch_model.step(h0, op_table[p2[2]].unsqueeze(0), 0)
            h2 = torch_model.step(h1, op_table[p2[3]].unsqueeze(0), 1)
            for op3 in ("ID", "INC", "DEC", "ADD2", "RST0", "RST2"):
                h3 = torch_model.step(h2, op_table[op3].unsqueeze(0), 2)
                lg_t = torch_model.readout(h3)[0].tolist()
                lg_i = clean_3visit_logits(exported, p2, op3)
                n_compared += 1
                if lg_t != [float(v) for v in lg_i]:
                    mismatches.append({"kind": "clean_3visit", "index": idx, "op3": op3})

    max_bound = torch_model.end_numeric_audit()
    return {
        "schema": "LVMI02/execution-parity/v1",
        "exact_equality": not mismatches,
        "n_compared": n_compared,
        "mismatches": mismatches,
        "torch_dtype": "float64",
        "device": "cpu",
        "max_sum_absolute_integer_products_or_terms": max_bound,
        "integer_sum_bound_below_2pow53": max_bound < 2**53,
        "float_training_autograd_formally_verified": False,
    }
