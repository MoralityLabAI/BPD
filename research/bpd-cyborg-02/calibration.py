"""Unlabeled per-root output-encoding calibration and batched GPU tied trainer for BPD-CYBORG-02.

Freezes the shared 4-state FSM transition rules & input centroids from BPD-CYBORG-01 (#428)
and calibrates ONLY the 4x24 = 96 output prototype integers per root using strictly disjoint,
unlabeled TRANSPORT_FIT_OPS prefixes (zero DEV_OPS, zero oracle labels, zero native head queries).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
for p in (str(LVMI02_DIR), str(CYBORG01_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

SCALE = lvmi_task.SCALE
PERSISTENT_DIM = lvmi_transport.PERSISTENT_DIM

# Strictly disjoint unlabeled calibration prefix banks (ONLY TRANSPORT_FIT_OPS at V1 & V2!)
# Zero overlap with PRIMARY_PREFIXES_32 (which uses DEV_REVERSIBLE_OPS) and zero overlap with DEV_OPS!
CAL_PREFIXES_8: tuple[tuple[int, int, str, str], ...] = tuple(
    (s0, (s0 + j) % 2, "REF0", op2)
    for s0 in range(4)
    for j, op2 in enumerate(("REF0", "REF1"))
)
CAL_PREFIXES_16: tuple[tuple[int, int, str, str], ...] = tuple(
    (s0, (s0 + j) % 2, "REF0", op2)
    for s0 in range(4)
    for j, op2 in enumerate(("REF0", "REF1", "REF2", "REF3"))
)
CAL_PREFIXES_32: tuple[tuple[int, int, str, str], ...] = tuple(
    (s0, nu, "REF0", op2)
    for s0 in range(4)
    for nu in (0, 1)
    for op2 in ("REF0", "REF1", "REF2", "REF3")
)

# 4 fixed derangements of the 4 discrete state indices {0, 1, 2, 3}
STATE_DERANGEMENTS_4: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 3, 0),
    (2, 3, 0, 1),
    (3, 0, 1, 2),
    (1, 0, 3, 2),
)


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _round_half_away(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


def assert_disjoint_calibration_prefixes(prefixes: tuple[tuple[int, int, str, str], ...]) -> None:
    """Enforce zero op1/op2 overlap with DEV_OPS and zero prefix overlap with PRIMARY_PREFIXES_32."""
    dev_ops = set(lvmi_task.DEV_OPS)
    fit_ops = set(lvmi_task.TRANSPORT_FIT_OPS)
    primary_32 = {
        (s0, nu, op1, op2)
        for (s0, nu, op1) in lvmi_task.V1_PREFIXES
        for op2 in lvmi_task.DEV_REVERSIBLE_OPS
    }
    for p in prefixes:
        if p in primary_32:
            raise AssertionError(f"Calibration prefix overlaps PRIMARY_PREFIXES_32: {p}")
        if p[2] in dev_ops or p[3] in dev_ops:
            raise AssertionError(f"Calibration prefix uses DEV_OPS: {p}")
        if p[2] not in fit_ops or p[3] not in fit_ops:
            raise AssertionError(f"Calibration prefix not strictly in TRANSPORT_FIT_OPS: {p}")


assert_disjoint_calibration_prefixes(CAL_PREFIXES_8)
assert_disjoint_calibration_prefixes(CAL_PREFIXES_16)
assert_disjoint_calibration_prefixes(CAL_PREFIXES_32)


def load_frozen_cyborg01_tied_bundle() -> dict[str, Any]:
    path = CYBORG01_DIR / "results" / "fitted_artifacts" / "tied_artifacts.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_wrong_rules_fsm(frozen_fsm: programs.BoundedFSMProgram) -> programs.BoundedFSMProgram:
    """Deranged transition table T_wrong[q][op] = (T[q][op] + 1) % 4, same frozen centroids & shared prototypes."""
    spec = copy.deepcopy(frozen_fsm.spec)
    spec["transition_table"] = [[(q_next + 1) % 4 for q_next in row] for row in frozen_fsm.transition_table]
    return programs.BoundedFSMProgram(spec)


def make_fsm_with_prototypes(
    base_fsm: programs.BoundedFSMProgram,
    prototypes_24d_int: list[list[int]],
) -> programs.BoundedFSMProgram:
    """Clone a BoundedFSMProgram replacing ONLY its 4x24 output prototypes (rules & centroids frozen)."""
    spec = copy.deepcopy(base_fsm.spec)
    spec["prototypes_24d_int"] = [row[:] for row in prototypes_24d_int]
    spec["prototypes_2d_int"] = [[row[16], row[17]] for row in prototypes_24d_int]
    return programs.BoundedFSMProgram(spec)


def make_permuted_proto_fsms(cal_fsm: programs.BoundedFSMProgram) -> list[programs.BoundedFSMProgram]:
    """4 state-derangement shams of calibrated output prototypes (same vectors, permuted state assignment)."""
    out = []
    for perm in STATE_DERANGEMENTS_4:
        permuted = [cal_fsm.prototypes_24d[perm[q]][:] for q in range(4)]
        out.append(make_fsm_with_prototypes(cal_fsm, permuted))
    return out


def calibrate_output_prototypes_v2(
    mdl: dict[str, Any],
    frozen_fsm: programs.BoundedFSMProgram,
    prefixes: tuple[tuple[int, int, str, str], ...] = CAL_PREFIXES_16,
) -> tuple[programs.BoundedFSMProgram, dict[str, Any]]:
    """Tiny per-root label-free output-encoding calibration from Visit-2 native transitions.

    Uses ZERO oracle state labels, ZERO DEV_OPS, ZERO Visit-3 forward passes, and ZERO readout-head queries.
    Freezes frozen_fsm.centroids_2d and frozen_fsm.transition_table; estimates ONLY 4x24 output ints.
    """
    assert_disjoint_calibration_prefixes(prefixes)
    scale = int(mdl["scale"])
    t0 = time.perf_counter_ns()

    buckets: list[list[list[int]]] = [[] for _ in range(4)]
    for s0, nu, op1, op2 in prefixes:
        h1 = lvmi_model.visit1_state(mdl, (s0, nu, op1))
        h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
        x2, op4 = programs.extract_input_slice(h1, op2, scale)
        q_hat = frozen_fsm.next_state(x2, op4)
        buckets[q_hat].append(lvmi_transport.flatten_persistent(h2))

    new_protos: list[list[int]] = []
    empty_buckets: list[int] = []
    for q in range(4):
        if buckets[q]:
            n_b = float(len(buckets[q]))
            proto = [_round_half_away(sum(vec[c] for vec in buckets[q]) / n_b) for c in range(PERSISTENT_DIM)]
            new_protos.append(proto)
        else:
            empty_buckets.append(q)
            new_protos.append(frozen_fsm.prototypes_24d[q][:])

    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    cal_fsm = make_fsm_with_prototypes(frozen_fsm, new_protos)
    meta = {
        "n_cal_prefixes": len(prefixes),
        "n_native_block_calls": 2 * len(prefixes),
        "bucket_counts": [len(b) for b in buckets],
        "empty_buckets": empty_buckets,
        "empty_bucket_fallback": bool(empty_buckets),
        "calibration_us_cpu": round(dt_us, 3),
        "prototypes_24d_int": new_protos,
        "oracle_labels_used": False,
        "visit3_used": False,
        "readout_head_queried": False,
    }
    return cal_fsm, meta


def calibrate_output_prototypes_v3_sep(
    mdl: dict[str, Any],
    frozen_fsm: programs.BoundedFSMProgram,
    prefixes: tuple[tuple[int, int, str, str], ...] = CAL_PREFIXES_16,
    op3: str = "REF0",
) -> tuple[programs.BoundedFSMProgram, dict[str, Any]]:
    """Secondary diagnostic: label-free Visit-3 output-encoding calibration using strictly TRANSPORT_FIT_OPS."""
    assert_disjoint_calibration_prefixes(prefixes)
    if op3 not in lvmi_task.TRANSPORT_FIT_OPS:
        raise AssertionError(f"op3 must be in TRANSPORT_FIT_OPS, got {op3}")
    scale = int(mdl["scale"])
    t0 = time.perf_counter_ns()

    buckets: list[list[list[int]]] = [[] for _ in range(4)]
    for s0, nu, op1, op2 in prefixes:
        h1 = lvmi_model.visit1_state(mdl, (s0, nu, op1))
        h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
        h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
        x2, op4 = programs.extract_input_slice(h2, op3, scale)
        q_hat = frozen_fsm.next_state(x2, op4)
        buckets[q_hat].append(lvmi_transport.flatten_persistent(h3))

    new_protos: list[list[int]] = []
    empty_buckets: list[int] = []
    for q in range(4):
        if buckets[q]:
            n_b = float(len(buckets[q]))
            proto = [_round_half_away(sum(vec[c] for vec in buckets[q]) / n_b) for c in range(PERSISTENT_DIM)]
            new_protos.append(proto)
        else:
            empty_buckets.append(q)
            new_protos.append(frozen_fsm.prototypes_24d[q][:])

    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    cal_fsm = make_fsm_with_prototypes(frozen_fsm, new_protos)
    meta = {
        "n_cal_prefixes": len(prefixes),
        "n_native_block_calls": 3 * len(prefixes),
        "op3": op3,
        "bucket_counts": [len(b) for b in buckets],
        "empty_buckets": empty_buckets,
        "empty_bucket_fallback": bool(empty_buckets),
        "calibration_us_cpu": round(dt_us, 3),
        "prototypes_24d_int": new_protos,
        "oracle_labels_used": False,
        "visit3_used": True,
        "readout_head_queried": False,
    }
    return cal_fsm, meta


def train_fresh_tied_roots_batched_gpu(
    seeds: list[int],
    *,
    steps: int = 2400,
    learning_rate: float = 0.015,
    scale: int = SCALE,
    aux_weight: float = 1.0,
    iit_weight: float = 2.0,
    clean_batch_size: int = 128,
    v1_iit_batch_size: int = 96,
    gradient_clip_norm: float = 2.0,
    reversible_sample_prob: float = 0.85,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Train R independent tied 3-visit v1_causal_iit roots simultaneously on GPU.

    Matches LVMI-02's exact tied recipe (lr=0.015, 2400 cosine AdamW steps, float64 STE),
    strictly independent per-root init (build_torch_model), independent pre-drawn per-root RNG streams,
    independent per-root gradient clipping, and independent per-root AdamW updates.
    Verifies 0-mismatch exact integer export parity against arbitrary-precision lvmi02/model.py!
    """
    dev = torch.device(device)
    R = len(seeds)
    scale_f = float(scale)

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

    # Exact LVMI-02 per-root initialization
    cpu_models = [lvmi_model.build_torch_model("tied", s, scale=scale, depth=3) for s in seeds]
    param_names = ("aw", "ab", "iw", "ib", "ow", "ob", "hw", "hb")
    raw_tensors: dict[str, list[torch.Tensor]] = {k: [] for k in param_names}
    for cm in cpu_models:
        blk = cm.blocks[0]
        raw_tensors["aw"].append(blk.attention.weight.detach().clone())
        raw_tensors["ab"].append(blk.attention.bias.detach().clone())
        raw_tensors["iw"].append(blk.mlp_in.weight.detach().clone())
        raw_tensors["ib"].append(blk.mlp_in.bias.detach().clone())
        raw_tensors["ow"].append(blk.mlp_out.weight.detach().clone())
        raw_tensors["ob"].append(blk.mlp_out.bias.detach().clone())
        raw_tensors["hw"].append(cm.head.weight.detach().clone())
        raw_tensors["hb"].append(cm.head.bias.detach().clone())

    params: dict[str, torch.nn.Parameter] = {
        k: torch.nn.Parameter(torch.stack(raw_tensors[k], dim=0).to(device=dev, dtype=torch.float64))
        for k in param_names
    }
    param_list = [params[k] for k in param_names]

    init_table = torch.tensor(
        [lvmi_task.embed_init(s0, nu, scale) for s0 in range(4) for nu in range(2)],
        dtype=torch.float64, device=dev,
    )
    op_table = torch.tensor([lvmi_task.embed_op(op, scale) for op in lvmi_task.OP_NAMES], dtype=torch.float64, device=dev)
    xy_table = torch.tensor(
        [[lvmi_task.state_xy(s, scale)[0] / scale_f, lvmi_task.state_xy(s, scale)[1] / scale_f] for s in range(4)],
        dtype=torch.float64, device=dev,
    )
    trans_table = torch.tensor(
        [[lvmi_task.apply_op(s, op) for op in lvmi_task.OP_NAMES] for s in range(4)],
        dtype=torch.long, device=dev,
    )

    n_ops = len(lvmi_task.OP_NAMES)
    n_rev = sum(1 for op in lvmi_task.OP_NAMES if lvmi_task.OP_BY_NAME[op].a != 0)
    n_rst = n_ops - n_rev
    op_probs_cpu = torch.tensor(
        [reversible_sample_prob / n_rev if lvmi_task.OP_BY_NAME[op].a != 0 else (1.0 - reversible_sample_prob) / n_rst for op in lvmi_task.OP_NAMES],
        dtype=torch.float64,
    )

    # Pre-draw strictly independent per-root RNG streams in chunks of 200 steps (zero Python overhead in hot loop!)
    gens = [torch.Generator().manual_seed(s * 10007 + 31 + 3 * 997) for s in seeds]
    optimizer = torch.optim.AdamW(param_list, lr=learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=learning_rate * 0.05)

    def _lin(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        wi = ste_round(w * scale_f)
        bi = ste_round(b * scale_f)
        return ste_floor(torch.bmm(x, wi.transpose(-1, -2)) / scale_f) + bi[:, None, :]

    def _step_tied(state: torch.Tensor, op_emb: torch.Tensor) -> torch.Tensor:
        nxt = torch.stack([state[:, :, 0, :], state[:, :, 1, :], op_emb, state[:, :, 3, :]], dim=2)
        mean = ste_floor(nxt.sum(dim=2) / float(lvmi_task.N_TOKENS))
        att = _lin(mean, params["aw"], params["ab"])
        res = nxt + att[:, :, None, :]
        B = res.shape[1]
        res_flat = res.reshape(R, B * lvmi_task.N_TOKENS, lvmi_task.D_MODEL)
        hid = torch.relu(_lin(res_flat, params["iw"], params["ib"]))
        upd = _lin(hid, params["ow"], params["ob"]).reshape(R, B, lvmi_task.N_TOKENS, lvmi_task.D_MODEL)
        return res + upd

    def _readout(state: torch.Tensor) -> torch.Tensor:
        return _lin(state[:, :, 3, :], params["hw"], params["hb"])

    chunk_size = 200
    for chunk_start in range(0, steps, chunk_size):
        cs = min(chunk_size, steps - chunk_start)
        # Draw cs steps independently per root on CPU, transfer once to GPU
        c_init = torch.stack([torch.randint(0, 8, (cs, clean_batch_size), generator=g) for g in gens], dim=1).to(dev)
        c_ops = [
            torch.stack([torch.multinomial(op_probs_cpu, cs * clean_batch_size, replacement=True, generator=g).reshape(cs, clean_batch_size) for g in gens], dim=1).to(dev)
            for _ in range(3)
        ]
        b_init_c = torch.stack([torch.randint(0, 8, (cs, v1_iit_batch_size), generator=g) for g in gens], dim=1).to(dev)
        d_init_c = torch.stack([torch.randint(0, 8, (cs, v1_iit_batch_size), generator=g) for g in gens], dim=1).to(dev)
        b_op1_c = torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)
        d_op1_c = torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)
        sop1_c = torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)
        sop2_c = torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)

        for local_t in range(cs):
            optimizer.zero_grad(set_to_none=True)
            init_idx = c_init[local_t]
            s0 = init_idx // 2
            h1 = _step_tied(init_table[init_idx], op_table[c_ops[0][local_t]])
            s1 = trans_table[s0, c_ops[0][local_t]]
            h2 = _step_tied(h1, op_table[c_ops[1][local_t]])
            s2 = trans_table[s1, c_ops[1][local_t]]
            h3 = _step_tied(h2, op_table[c_ops[2][local_t]])
            s3 = trans_table[s2, c_ops[2][local_t]]
            clean_logits = _readout(h3) / scale_f
            task_losses = F.cross_entropy(clean_logits.reshape(-1, 4), s3.reshape(-1), reduction="none").reshape(R, clean_batch_size).mean(dim=-1)
            aux_losses = ((h1[:, :, 3, 0:2] / scale_f - xy_table[s1]) ** 2).mean(dim=(-1, -2))

            b_init = b_init_c[local_t]
            d_init = d_init_c[local_t]
            b_op1 = b_op1_c[local_t]
            d_op1 = d_op1_c[local_t]
            sop1 = sop1_c[local_t]
            sop2 = sop2_c[local_t]

            h1_b = _step_tied(init_table[b_init], op_table[b_op1])
            h1_d = _step_tied(init_table[d_init], op_table[d_op1])
            s1_d = trans_table[d_init // 2, d_op1]
            patched_t3 = torch.cat([h1_d[:, :, 3, 0:2], h1_b[:, :, 3, 2:]], dim=-1)
            h_patch = torch.stack([h1_b[:, :, 0, :], h1_b[:, :, 1, :], h1_b[:, :, 2, :], patched_t3], dim=2)
            h_patch = _step_tied(h_patch, op_table[sop1])
            s_cf = trans_table[s1_d, sop1]
            h_patch = _step_tied(h_patch, op_table[sop2])
            s_cf = trans_table[s_cf, sop2]
            cf_logits = _readout(h_patch) / scale_f
            iit_losses = F.cross_entropy(cf_logits.reshape(-1, 4), s_cf.reshape(-1), reduction="none").reshape(R, v1_iit_batch_size).mean(dim=-1)

            per_root_loss = task_losses + aux_weight * aux_losses + iit_weight * iit_losses
            if not bool(torch.isfinite(per_root_loss).all().item()):
                raise RuntimeError(f"nonfinite loss at step {chunk_start + local_t + 1}")
            per_root_loss.sum().backward()

            # Exact per-root gradient clipping (zero cross-root coupling!)
            with torch.no_grad():
                sq_norms = torch.zeros(R, dtype=torch.float64, device=dev)
                for p in param_list:
                    if p.grad is not None:
                        sq_norms += p.grad.reshape(R, -1).pow(2).sum(dim=-1)
                clip_coef = torch.clamp_max(gradient_clip_norm / (torch.sqrt(sq_norms) + 1e-6), 1.0)
                for p in param_list:
                    if p.grad is not None:
                        p.grad.mul_(clip_coef.reshape([R] + [1] * (p.grad.ndim - 1)))

            optimizer.step()
            scheduler.step()

    exported: list[dict[str, Any]] = []
    with torch.no_grad():
        for r_i in range(R):
            mdl = {
                "schema": lvmi_model.SCHEMA,
                "architecture": "tied",
                "depth": 3,
                "scale": scale,
                "d_model": lvmi_task.D_MODEL,
                "d_ff": lvmi_task.D_FF,
                "n_tokens": lvmi_task.N_TOKENS,
                "n_classes": lvmi_task.N_CLASSES,
                "attention": "uniform_qk_zero",
                "activation": "relu",
                "arithmetic": "unbounded_integer_floor_division",
                "blocks": [{
                    "attention_weight": torch.round(params["aw"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "attention_bias": torch.round(params["ab"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_in_weight": torch.round(params["iw"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_in_bias": torch.round(params["ib"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_out_weight": torch.round(params["ow"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_out_bias": torch.round(params["ob"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                }],
                "head_weight": torch.round(params["hw"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                "head_bias": torch.round(params["hb"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
            }
            lvmi_model.validate_model(mdl)
            exported.append(mdl)

    # Bit-exact GPU float64 vs arbitrary-precision lvmi02/model.py parity check across all R roots!
    with torch.no_grad():
        init_p = torch.tensor([lvmi_task.embed_init(p[0], p[1], scale) for p in lvmi_task.V2_RECIPIENTS], dtype=torch.float64, device=dev).unsqueeze(0).expand(R, -1, -1, -1)
        op1_p = torch.stack([op_table[lvmi_task.OP_INDEX[p[2]]] for p in lvmi_task.V2_RECIPIENTS], dim=0).unsqueeze(0).expand(R, -1, -1)
        op2_p = torch.stack([op_table[lvmi_task.OP_INDEX[p[3]]] for p in lvmi_task.V2_RECIPIENTS], dim=0).unsqueeze(0).expand(R, -1, -1)
        h1_g = _step_tied(init_p, op1_p)
        h2_g = _step_tied(h1_g, op2_p)
        for op3 in lvmi_task.DEV_OPS:
            op3_p = op_table[lvmi_task.OP_INDEX[op3]].view(1, 1, -1).expand(R, len(lvmi_task.V2_RECIPIENTS), -1)
            lg_g = _readout(_step_tied(h2_g, op3_p)).to(torch.int64).cpu().tolist()
            for r_i, m in enumerate(exported):
                for rec_i, p2 in enumerate(lvmi_task.V2_RECIPIENTS):
                    lg_py = lvmi_model.clean_3visit_logits(m, p2, op3)
                    if lg_g[r_i][rec_i] != lg_py:
                        raise RuntimeError(f"GPU/Python exact parity mismatch on seed={seeds[r_i]} r={rec_i} op3={op3}")

    return exported
