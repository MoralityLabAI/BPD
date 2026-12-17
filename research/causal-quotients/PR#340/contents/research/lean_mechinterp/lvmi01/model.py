"""LVMI01 integer transformer semantics and a straight-through training model.

The deployed network is the exported integer program. Training uses float64
parameters, rounding/floor straight-through derivatives, and integer-valued
forward activations. Uniform attention is the Q=K=0 specialization of attention;
the learned OV map and residual ReLU MLP are shared across tokens.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

SCHEMA = "LVMI01/integer-transformer/v1"
BITS = list(itertools.product((0, 1), repeat=3))
ARMS = ("task_only", "state_aux", "causal_iit", "shuffled_iit", "cegis_iit")
ARCHITECTURES = ("untied", "tied")


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value))


def validate_model(model: dict) -> None:
    """Reject unsupported dimensions/arithmetic and malformed integer tensors."""
    if not isinstance(model, dict):
        raise ValueError("model must be a JSON object")
    expected = {
        "schema": SCHEMA,
        "depth": 2,
        "d_model": 4,
        "d_ff": 8,
        "n_tokens": 4,
        "attention": "uniform_qk_zero",
        "activation": "relu",
        "arithmetic": "unbounded_integer_floor_division",
    }
    for name, value in expected.items():
        if model.get(name) != value or (type(value) is int and type(model.get(name)) is not int):
            raise ValueError(f"unsupported {name}: {model.get(name)!r}")
    scale = model.get("scale")
    if type(scale) is not int or scale <= 0:
        raise ValueError("scale must be a positive integer")
    architecture = model.get("architecture")
    if architecture not in ARCHITECTURES:
        raise ValueError("unsupported architecture")
    blocks = model.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != (1 if architecture == "tied" else 2):
        raise ValueError("block count does not match architecture")

    def vector(value, length):
        if not isinstance(value, list) or len(value) != length or any(type(x) is not int for x in value):
            raise ValueError("malformed integer vector")

    def matrix(value, rows, columns):
        if not isinstance(value, list) or len(value) != rows:
            raise ValueError("malformed integer matrix")
        for row in value:
            vector(row, columns)

    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("block must be a JSON object")
        matrix(block.get("attention_weight"), 4, 4)
        vector(block.get("attention_bias"), 4)
        matrix(block.get("mlp_in_weight"), 8, 4)
        vector(block.get("mlp_in_bias"), 8)
        matrix(block.get("mlp_out_weight"), 4, 8)
        vector(block.get("mlp_out_bias"), 4)
    vector(model.get("head_weight"), 4)
    if type(model.get("head_bias")) is not int:
        raise ValueError("malformed integer head bias")


def encode(bits: tuple[int, int, int], scale: int) -> list[list[int]]:
    a, b, nuisance = bits
    if any(type(x) is not int or x not in (0, 1) for x in bits):
        raise ValueError("input must consist of three Boolean integers")
    return [
        [scale * (2 * a - 1), 0, 0, 0],
        [0, scale * (2 * b - 1), 0, 0],
        [0, 0, scale * (2 * nuisance - 1), 0],
        [0, 0, 0, scale],
    ]


def affine(weight: list[list[int]], bias: list[int], x: list[int], scale: int) -> list[int]:
    return [sum(w * v for w, v in zip(row, x, strict=True)) // scale + b
            for row, b in zip(weight, bias, strict=True)]


def block_forward(block: dict, state: list[list[int]], scale: int) -> list[list[int]]:
    mean = [sum(token[c] for token in state) // 4 for c in range(4)]
    attention = affine(block["attention_weight"], block["attention_bias"], mean, scale)
    result = []
    for token in state:
        residual = [token[c] + attention[c] for c in range(4)]
        hidden = affine(block["mlp_in_weight"], block["mlp_in_bias"], residual, scale)
        hidden = [max(0, x) for x in hidden]
        update = affine(block["mlp_out_weight"], block["mlp_out_bias"], hidden, scale)
        result.append([residual[c] + update[c] for c in range(4)])
    return result


def first_state(model: dict, bits: tuple[int, int, int]) -> list[list[int]]:
    return block_forward(model["blocks"][0], encode(bits, model["scale"]), model["scale"])


def resume(model: dict, state: list[list[int]]) -> int:
    block = model["blocks"][0 if model["architecture"] == "tied" else 1]
    final = block_forward(block, state, model["scale"])
    return sum(w * v for w, v in zip(model["head_weight"], final[-1], strict=True)) // model["scale"] + model["head_bias"]


def exact_logit(model: dict, bits: tuple[int, int, int]) -> int:
    return resume(model, first_state(model, bits))


def exact_patch_logit(model: dict, base: tuple[int, int, int], donor: tuple[int, int, int]) -> int:
    state = first_state(model, base)
    state[-1][0] = first_state(model, donor)[-1][0]
    return resume(model, state)


def evaluate_exact(model: dict) -> dict:
    """Enumerate the entire declared task and intervention domain.

    Matched shams move the same query token by the same signed integer delta in
    coordinates 1, 2 and 3. Their Euclidean dose is exactly equal to the causal
    coordinate-0 intervention. The original state is restored between arms.
    """
    validate_model(model)
    states = [first_state(model, bits) for bits in BITS]
    clean = []
    for index, bits in enumerate(BITS):
        logit = resume(model, states[index])
        target = bits[0] ^ bits[1]
        prediction = int(logit > 0)
        clean.append({"index": index, "bits": list(bits), "target": target,
                      "logit_integer": logit, "prediction": prediction,
                      "correct": prediction == target,
                      "strict_signed_margin_integer": logit if target else -logit})
    pairs = []
    for base_index, base in enumerate(BITS):
        for donor_index, donor in enumerate(BITS):
            original = states[base_index]
            delta = states[donor_index][-1][0] - original[-1][0]
            patched = copy.deepcopy(original)
            patched[-1][0] += delta
            logit = resume(model, patched)
            target = donor[0] ^ base[1]
            prediction = int(logit > 0)
            shams = []
            for coordinate in (1, 2, 3):
                sham_state = copy.deepcopy(original)
                sham_state[-1][coordinate] += delta
                sham_logit = resume(model, sham_state)
                shams.append({"coordinate": coordinate, "logit_integer": sham_logit,
                              "prediction": int(sham_logit > 0),
                              "counterfactual_correct": int(sham_logit > 0) == target,
                              "dose_squared_integer": delta * delta})
            original_prediction = clean[base_index]["prediction"]
            original_cf_correct = original_prediction == target
            pairs.append({
                "index": base_index * 8 + donor_index,
                "base_index": base_index, "donor_index": donor_index,
                "base_bits": list(base), "donor_bits": list(donor),
                "target": target, "logit_integer": logit,
                "prediction": prediction, "correct": prediction == target,
                "strict_signed_margin_integer": logit if target else -logit,
                "label_changes": base[0] != donor[0],
                "delta_integer": delta, "dose_squared_integer": delta * delta,
                "base_state_radius_squared_integer": sum(v*v for row in original for v in row),
                "base_counterfactual_correct": original_cf_correct,
                "counterfactual_recovery": not original_cf_correct and prediction == target,
                "counterfactual_corruption": original_cf_correct and prediction != target,
                "clean_task_preserved": prediction == (base[0] ^ base[1]),
                "shams": shams,
                "dose_matched": all(s["dose_squared_integer"] == delta * delta for s in shams),
            })
    changing = [row for row in pairs if row["label_changes"]]
    causal_count = sum(row["correct"] for row in changing)
    sham_counts = [sum(row["shams"][j]["counterfactual_correct"] for row in changing) for j in range(3)]
    task_wrong = [row["index"] for row in clean if not row["correct"]]
    patch_wrong = [row["index"] for row in pairs if not row["correct"]]
    return {
        "schema": "LVMI01/exact-evaluation/v1", "model_sha256": sha256(model),
        "evidence_class": "exact finite domain, Python evaluator; Lean certificate issued separately",
        "n_inputs": 8, "n_interchanges": 64, "n_label_changing_interchanges": 32,
        "task_correct": 8 - len(task_wrong), "interchange_correct": 64 - len(patch_wrong),
        "task_wrong_indices": task_wrong, "interchange_wrong_indices": patch_wrong,
        "task_strict_margin_min_integer": min(row["strict_signed_margin_integer"] for row in clean),
        "interchange_strict_margin_min_integer": min(row["strict_signed_margin_integer"] for row in pairs),
        "causal_label_change_correct": causal_count,
        "sham_label_change_correct": sham_counts,
        "causal_minus_strongest_sham": (causal_count - max(sham_counts)) / 32,
        "sham_coordinate_1_minus_other_shams": [(sham_counts[0] - x) / 32 for x in sham_counts[1:]],
        "counterfactual_recovery": sum(row["counterfactual_recovery"] for row in pairs),
        "counterfactual_corruption": sum(row["counterfactual_corruption"] for row in pairs),
        "label_preserving_clean_corruption": sum(
            not row["label_changes"] and clean[row["base_index"]]["correct"] and not row["correct"]
            for row in pairs),
        "label_preserving_clean_recovery": sum(
            not row["label_changes"] and not clean[row["base_index"]]["correct"] and row["correct"]
            for row in pairs),
        "zero_dose_pairs": sum(row["delta_integer"] == 0 for row in pairs),
        "all_sham_doses_exactly_matched": all(row["dose_matched"] for row in pairs),
        "mean_absolute_dose_integer": sum(abs(row["delta_integer"]) for row in pairs) / 64,
        "max_absolute_dose_integer": max(abs(row["delta_integer"]) for row in pairs),
        "clean": clean, "interchanges": pairs,
    }


def build_torch_model(architecture: str, seed: int, scale: int = 64):
    """Construct the differentiable trainer lazily, keeping replay stdlib-only."""
    import torch
    from torch import nn

    if architecture not in ARCHITECTURES or type(scale) is not int or scale <= 0:
        raise ValueError("invalid architecture or scale")
    torch.manual_seed(seed)

    class RoundSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.round(x)

        @staticmethod
        def backward(ctx, gradient):
            return gradient

    class FloorSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.floor(x)

        @staticmethod
        def backward(ctx, gradient):
            return gradient

    ste_round = RoundSTE.apply
    ste_floor = FloorSTE.apply
    numeric_bounds = []
    audit_enabled = [False]

    class IntegerLinear(nn.Module):
        def __init__(self, n_in, n_out, std=0.3):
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
            return (torch.round(self.weight.detach() * scale).to(torch.int64).tolist(),
                    torch.round(self.bias.detach() * scale).to(torch.int64).tolist())

    class IntegerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = IntegerLinear(4, 4)
            self.mlp_in = IntegerLinear(4, 8)
            self.mlp_out = IntegerLinear(8, 4, std=0.1)

        def forward(self, x):
            if audit_enabled[0]:
                numeric_bounds.append(float(x.detach().abs().sum(dim=-2).max()))
            mean = ste_floor(x.sum(dim=-2) / 4)
            residual = x + self.attention(mean).unsqueeze(-2)
            return residual + self.mlp_out(torch.relu(self.mlp_in(residual)))

        def export(self):
            result = {}
            for name in ("attention", "mlp_in", "mlp_out"):
                weight, bias = getattr(self, name).export()
                result[name + "_weight"] = weight
                result[name + "_bias"] = bias
            return result

    class IntegerTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            first = IntegerBlock()
            self.blocks = nn.ModuleList([first] if architecture == "tied" else [first, copy.deepcopy(first)])
            self.head = IntegerLinear(4, 1)
            self.architecture = architecture
            self.scale = scale

        def first_state(self, x):
            return self.blocks[0](x)

        def resume(self, state):
            final = self.blocks[0 if architecture == "tied" else 1](state)
            return self.head(final[..., -1, :]).squeeze(-1)

        def forward(self, x):
            return self.resume(self.first_state(x))

        def export(self):
            weight, bias = self.head.export()
            result = {
                "schema": SCHEMA, "architecture": architecture, "scale": scale,
                "depth": 2, "d_model": 4, "d_ff": 8, "n_tokens": 4,
                "attention": "uniform_qk_zero", "activation": "relu",
                "arithmetic": "unbounded_integer_floor_division",
                "blocks": [block.export() for block in self.blocks],
                "head_weight": weight[0], "head_bias": bias[0],
            }
            validate_model(result)
            return result

        def continuous_state(self):
            return {name: parameter.detach().cpu().tolist() for name, parameter in self.named_parameters()}

        def begin_numeric_audit(self):
            numeric_bounds.clear()
            audit_enabled[0] = True

        def end_numeric_audit(self):
            audit_enabled[0] = False
            return max(numeric_bounds, default=0)

    return IntegerTransformer()


def audit_torch_parity(model) -> dict:
    """Compare all task/interchange logits against arbitrary-precision inference."""
    import torch
    exported = model.export()
    exact = evaluate_exact(exported)
    x = torch.tensor([encode(bits, exported["scale"]) for bits in BITS], dtype=torch.float64)
    model.begin_numeric_audit()
    with torch.no_grad():
        states = model.first_state(x)
        clean_logits = model.resume(states)
        patch_logits = []
        for i in range(8):
            for j in range(8):
                patched = states[i:i+1].clone()
                patched[0, -1, 0] = states[j, -1, 0]
                patch_logits.append(float(model.resume(patched).item()))
    max_integer_sum_bound = model.end_numeric_audit()
    clean_values = [float(x) for x in clean_logits.tolist()]
    expected_clean = [row["logit_integer"] for row in exact["clean"]]
    expected_patch = [row["logit_integer"] for row in exact["interchanges"]]
    mismatches = []
    for kind, actual, expected in (("clean", clean_values, expected_clean),
                                   ("interchange", patch_logits, expected_patch)):
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if a != b:
                mismatches.append({"kind": kind, "index": index, "torch": a, "integer": b})
    return {"scope": "8 inputs plus 64 registered coordinate-0 interchanges",
            "exact_logit_equality": not mismatches, "n_compared": 72,
            "mismatches": mismatches, "torch_dtype": "float64", "device": "cpu",
            "max_sum_absolute_integer_products_or_terms": max_integer_sum_bound,
            "integer_sum_bound_below_2pow53": max_integer_sum_bound < 2**53,
            "status": "empirical execution parity for exhaustive declared finite domain",
            "float_training_autograd_formally_verified": False}
