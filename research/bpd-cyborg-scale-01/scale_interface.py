"""Generalized unlabeled per-visit persistent-bundle I/O interface calibration & batched GPU trainer.

Extends BPD-CYBORG-03's Calibrated24DIOFSM to arbitrary:
  - state counts K (4 for Z_4, 6 for non-abelian S_3)
  - persistent bundle dimension d_bundle = 3 * d_model (24D, 36D, 48D)
  - recurrent visit depth D (3 or 5 visits; V2..VD replaced)

Freezes the canonical group transition table T and shared Visit-1 2D centroids c_v1 (fitted strictly
from the n=8 disjoint fit roots on unlabeled TRANSPORT_FIT_OPS prefixes). Per-root calibration fits
ONLY P_v2..P_vD (each K x d_bundle ints) strictly from unlabeled TRANSPORT_FIT_OPS prefixes:
  - ZERO DEV_OPS
  - ZERO oracle state labels
  - ZERO readout-head queries
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

import scale_tasks as st


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _round_half_away(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


class CalibratedBundleFSM:
    """Exact-integer K-state FSM with frozen rules/c_v1 and calibrated d_bundle-D I/O per visit V2..VD."""

    def __init__(
        self,
        *,
        n_states: int,
        d_bundle: int,
        centroids_v1_2d: list[list[int]],
        transition_table: list[list[int]],
        prototypes_by_visit: dict[int, list[list[int]]],  # visit_num (2..D) -> [K][d_bundle]
        input_centroids_override: dict[int, list[list[int]]] | None = None,
    ) -> None:
        self.n_states = n_states
        self.d_bundle = d_bundle
        self.centroids_v1_2d = [r[:] for r in centroids_v1_2d]
        self.transition_table = [r[:] for r in transition_table]
        self.prototypes_by_visit = {v: [r[:] for r in mat] for v, mat in prototypes_by_visit.items()}
        self.input_centroids_override = (
            None
            if input_centroids_override is None
            else {v: [r[:] for r in mat] for v, mat in input_centroids_override.items()}
        )

    def encode_v1_2d(self, x2: list[int]) -> int:
        best_q = 0
        c0 = self.centroids_v1_2d[0]
        dx0 = x2[0] - c0[0]
        dy0 = x2[1] - c0[1]
        best_d = dx0 * dx0 + dy0 * dy0
        for q in range(1, self.n_states):
            cq = self.centroids_v1_2d[q]
            dx = x2[0] - cq[0]
            dy = x2[1] - cq[1]
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_q = q
        return best_q

    def encode_visit_bundle(self, visit_num: int, vec: list[int]) -> int:
        """Encode H_{visit_num-1} persistent bundle using P_{visit_num-1} (for visit_num >= 3)."""
        if self.input_centroids_override is not None and visit_num in self.input_centroids_override:
            cents = self.input_centroids_override[visit_num]
        else:
            cents = self.prototypes_by_visit[visit_num - 1]
        db = self.d_bundle
        best_q = 0
        c0 = cents[0]
        best_d = sum((vec[i] - c0[i]) * (vec[i] - c0[i]) for i in range(db))
        for q in range(1, self.n_states):
            cq = cents[q]
            d = sum((vec[i] - cq[i]) * (vec[i] - cq[i]) for i in range(db))
            if d < best_d:
                best_d = d
                best_q = q
        return best_q

    def predict_v2(self, x2: list[int], op_idx: int) -> list[int]:
        q2 = self.transition_table[self.encode_v1_2d(x2)][op_idx]
        return self.prototypes_by_visit[2][q2][:]

    def predict_visit(self, visit_num: int, prev_bundle: list[int], op_idx: int) -> list[int]:
        q_prev = self.encode_visit_bundle(visit_num, prev_bundle)
        q_next = self.transition_table[q_prev][op_idx]
        return self.prototypes_by_visit[visit_num][q_next][:]


def fit_shared_artifacts_from_fit_roots(
    fit_models: list[dict[str, Any]],
    spec: st.RegimeSpec,
) -> dict[str, Any]:
    """Fit shared c_v1 (K x 2 ints) and shared P_shared (K x d_bundle ints) from disjoint fit roots.

    Uses strictly unlabeled TRANSPORT_FIT_OPS prefixes: ZERO DEV_OPS, ZERO oracle labels,
    ZERO readout-head queries. K-means for c_v1 is deterministically initialized at the geometric
    v1_causal_iit anchor coords state_xy(q) (canonical ordering matching the group table T).
    """
    K = spec.n_states
    db = spec.persistent_dim
    t_table = spec.canonical_transition_table()

    # 1. Collect unlabeled Visit-1 H_1[3][0:2] across all fit roots
    v1_pts: list[list[int]] = []
    fit_v1_prefixes = st.make_fit_v1_prefixes(spec)
    for mdl in fit_models:
        for s0, nu, op1 in fit_v1_prefixes:
            h1 = st.visit1_state(mdl, s0, nu, op1, spec)
            v1_pts.append([h1[3][0], h1[3][1]])

    # Deterministic Lloyd k-means anchored at state_xy(q)
    centers = [[float(spec.state_xy(q)[0]), float(spec.state_xy(q)[1])] for q in range(K)]
    for _ in range(50):
        clusters: list[list[list[int]]] = [[] for _ in range(K)]
        for pt in v1_pts:
            best_q = min(
                range(K),
                key=lambda q: (pt[0] - centers[q][0]) ** 2 + (pt[1] - centers[q][1]) ** 2,
            )
            clusters[best_q].append(pt)
        new_centers = []
        for q in range(K):
            if clusters[q]:
                nb = float(len(clusters[q]))
                new_centers.append([sum(p[0] for p in clusters[q]) / nb, sum(p[1] for p in clusters[q]) / nb])
            else:
                new_centers.append(centers[q][:])
        if new_centers == centers:
            break
        centers = new_centers
    c_v1_int = [[_round_half_away(c[0]), _round_half_away(c[1])] for c in centers]

    # 2. Fit shared P_shared[K][d_bundle] from Visit-2 unlabeled TRANSPORT_FIT_OPS across fit roots
    cal_p = st.make_cal_prefixes(spec, spec.primary_n_cal)
    st.assert_disjoint_cal_prefixes(spec, cal_p)
    buckets: list[list[list[int]]] = [[] for _ in range(K)]
    for mdl in fit_models:
        for s0, nu, ops in cal_p:
            h1 = st.visit1_state(mdl, s0, nu, ops[0], spec)
            h2 = st.step_visit(mdl, h1, ops[1], spec)
            x2 = [h1[3][0], h1[3][1]]
            q1 = min(range(K), key=lambda q: (x2[0] - c_v1_int[q][0]) ** 2 + (x2[1] - c_v1_int[q][1]) ** 2)
            q2 = t_table[q1][spec.op_index[ops[1]]]
            buckets[q2].append(st.flatten_persistent(h2))

    p_shared: list[list[int]] = []
    for q in range(K):
        nb = float(len(buckets[q]))
        if nb == 0:
            raise RuntimeError(f"empty shared prototype bucket q={q} on fit roots for {spec.regime_id}")
        p_shared.append([_round_half_away(sum(v[c] for v in buckets[q]) / nb) for c in range(db)])

    # Check Visit-1 encoding consistency against anchor state (diagnostic only; not used to fit)
    v1_match = 0
    for mdl in fit_models:
        for s0, nu, op1 in fit_v1_prefixes:
            h1 = st.visit1_state(mdl, s0, nu, op1, spec)
            x2 = [h1[3][0], h1[3][1]]
            q1 = min(range(K), key=lambda q: (x2[0] - c_v1_int[q][0]) ** 2 + (x2[1] - c_v1_int[q][1]) ** 2)
            if q1 == spec.apply_op(s0, op1):
                v1_match += 1

    return {
        "regime_id": spec.regime_id,
        "fit_seeds": list(spec.fit_seeds),
        "n_fit_roots": len(fit_models),
        "centroids_v1_2d_int": c_v1_int,
        "transition_table": t_table,
        "shared_prototypes_int": p_shared,
        "shared_bucket_counts": [len(b) for b in buckets],
        "fit_v1_cluster_align_rate": v1_match / (len(fit_models) * len(fit_v1_prefixes)),
        "oracle_labels_used": False,
        "readout_head_queried": False,
    }


def calibrate_bundle_io(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    centroids_v1_2d: list[list[int]],
    transition_table: list[list[int]],
    fallback_protos: list[list[int]],
    prefixes: tuple[tuple[int, int, tuple[str, ...]], ...],
) -> tuple[CalibratedBundleFSM, dict[str, Any]]:
    """Unlabeled chained per-visit d_bundle-D I/O calibration across Visits 2..D.

    Uses ZERO DEV_OPS, ZERO oracle labels, and ZERO readout-head queries.
    """
    st.assert_disjoint_cal_prefixes(spec, prefixes)
    K = spec.n_states
    db = spec.persistent_dim
    D = spec.depth
    op_idx_map = spec.op_index

    t0 = time.perf_counter_ns()
    buckets: dict[int, list[list[list[int]]]] = {v: [[] for _ in range(K)] for v in range(2, D + 1)}

    for s0, nu, ops in prefixes:
        hs = st.clean_rollout_states(mdl, s0, nu, ops, spec)  # len == D: [H_1, ..., H_D]
        h1 = hs[0]
        x2 = [h1[3][0], h1[3][1]]
        q = 0
        c0 = centroids_v1_2d[0]
        best_d = (x2[0] - c0[0]) ** 2 + (x2[1] - c0[1]) ** 2
        for qi in range(1, K):
            cq = centroids_v1_2d[qi]
            d = (x2[0] - cq[0]) ** 2 + (x2[1] - cq[1]) ** 2
            if d < best_d:
                best_d = d
                q = qi
        for v in range(2, D + 1):
            q = transition_table[q][op_idx_map[ops[v - 1]]]
            buckets[v][q].append(st.flatten_persistent(hs[v - 1]))

    protos: dict[int, list[list[int]]] = {}
    empty_fallback = False
    bucket_counts: dict[str, list[int]] = {}
    for v in range(2, D + 1):
        pv: list[list[int]] = []
        bucket_counts[f"v{v}"] = [len(b) for b in buckets[v]]
        for q in range(K):
            if buckets[v][q]:
                nb = float(len(buckets[v][q]))
                pv.append([_round_half_away(sum(vec[c] for vec in buckets[v][q]) / nb) for c in range(db)])
            else:
                empty_fallback = True
                pv.append(fallback_protos[q][:])
        protos[v] = pv

    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    fsm = CalibratedBundleFSM(
        n_states=K,
        d_bundle=db,
        centroids_v1_2d=centroids_v1_2d,
        transition_table=transition_table,
        prototypes_by_visit=protos,
    )
    meta = {
        "n_cal_prefixes": len(prefixes),
        "n_native_block_calls": D * len(prefixes),
        "calibrated_param_ints": (D - 1) * K * db,
        "bucket_counts": bucket_counts,
        "empty_bucket_fallback": empty_fallback,
        "calibration_us_cpu": round(dt_us, 3),
        "oracle_labels_used": False,
        "readout_head_queried": False,
    }
    return fsm, meta


def make_permuted_bundle_fsms(cal_fsm: CalibratedBundleFSM) -> list[CalibratedBundleFSM]:
    out: list[CalibratedBundleFSM] = []
    for perm in st.state_derangements(cal_fsm.n_states):
        p_perm = {
            v: [mat[perm[q]][:] for q in range(cal_fsm.n_states)]
            for v, mat in cal_fsm.prototypes_by_visit.items()
        }
        # Keep true input centroids so only output state mapping is deranged
        out.append(
            CalibratedBundleFSM(
                n_states=cal_fsm.n_states,
                d_bundle=cal_fsm.d_bundle,
                centroids_v1_2d=cal_fsm.centroids_v1_2d,
                transition_table=cal_fsm.transition_table,
                prototypes_by_visit=p_perm,
                input_centroids_override={
                    v: cal_fsm.prototypes_by_visit[v - 1]
                    for v in cal_fsm.prototypes_by_visit.keys()
                    if v >= 3
                },
            )
        )
    return out


# ---------------------------------------------------------------------------
# Batched GPU Float64 STE Trainer (generalized from BPD-CYBORG-02/03)
# ---------------------------------------------------------------------------
def train_tied_roots_batched_gpu(
    spec: st.RegimeSpec,
    seeds: list[int],
    *,
    steps: int = 2400,
    learning_rate: float = 0.015,
    aux_weight: float = 1.0,
    iit_weight: float = 2.0,
    clean_batch_size: int = 128,
    v1_iit_batch_size: int = 96,
    gradient_clip_norm: float = 2.0,
    reversible_sample_prob: float = 0.85,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train R independent tied D-visit v1_causal_iit roots simultaneously in float64 STE.

    Strictly independent per-root init, per-root RNG stream, per-root gradient clipping,
    and per-root AdamW updates. Verifies 0-mismatch exact-integer parity against pure-Python
    arbitrary-precision scale_tasks.clean_rollout_logits AND max_abs_sum < 2^53.
    """
    dev = torch.device(device)
    R = len(seeds)
    K = spec.n_states
    dm = spec.d_model
    dff = spec.d_ff
    D = spec.depth
    scale = spec.scale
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

    # Strictly independent per-root parameter initialization (std matches LVMI-02: 0.25, mlp_out 0.10)
    def _init_mat(s: int, offset: int, n_out: int, n_in: int, std: float) -> torch.Tensor:
        g = torch.Generator().manual_seed(s * 31337 + offset)
        return torch.randn(n_out, n_in, dtype=torch.float64, generator=g) * std

    params: dict[str, torch.nn.Parameter] = {
        "aw": torch.nn.Parameter(torch.stack([_init_mat(s, 1, dm, dm, 0.25) for s in seeds], dim=0).to(dev)),
        "ab": torch.nn.Parameter(torch.zeros(R, dm, dtype=torch.float64, device=dev)),
        "iw": torch.nn.Parameter(torch.stack([_init_mat(s, 2, dff, dm, 0.25) for s in seeds], dim=0).to(dev)),
        "ib": torch.nn.Parameter(torch.zeros(R, dff, dtype=torch.float64, device=dev)),
        "ow": torch.nn.Parameter(torch.stack([_init_mat(s, 3, dm, dff, 0.10) for s in seeds], dim=0).to(dev)),
        "ob": torch.nn.Parameter(torch.zeros(R, dm, dtype=torch.float64, device=dev)),
        "hw": torch.nn.Parameter(torch.stack([_init_mat(s, 4, K, dm, 0.25) for s in seeds], dim=0).to(dev)),
        "hb": torch.nn.Parameter(torch.zeros(R, K, dtype=torch.float64, device=dev)),
    }
    param_list = list(params.values())

    init_table = torch.tensor(
        [spec.embed_init(s0, nu) for s0 in range(K) for nu in (0, 1)],
        dtype=torch.float64, device=dev,
    )
    op_table = torch.tensor([spec.embed_op(op.name) for op in spec.ops], dtype=torch.float64, device=dev)
    xy_table = torch.tensor(
        [[spec.state_xy(s)[0] / scale_f, spec.state_xy(s)[1] / scale_f] for s in range(K)],
        dtype=torch.float64, device=dev,
    )
    trans_table = torch.tensor(spec.canonical_transition_table(), dtype=torch.long, device=dev)

    n_ops = len(spec.ops)
    rev_flags = [op.kind != "RST" for op in spec.ops]
    n_rev = sum(rev_flags)
    n_rst = n_ops - n_rev
    op_probs_cpu = torch.tensor(
        [reversible_sample_prob / n_rev if rf else (1.0 - reversible_sample_prob) / n_rst for rf in rev_flags],
        dtype=torch.float64,
    )

    gens = [torch.Generator().manual_seed(s * 10007 + 31 + D * 997) for s in seeds]
    optimizer = torch.optim.AdamW(param_list, lr=learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=learning_rate * 0.05)

    def _lin(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        wi = ste_round(w * scale_f)
        bi = ste_round(b * scale_f)
        return ste_floor(torch.bmm(x, wi.transpose(-1, -2)) / scale_f) + bi[:, None, :]

    def _step_tied(state: torch.Tensor, op_emb: torch.Tensor) -> torch.Tensor:
        nxt = torch.stack([state[:, :, 0, :], state[:, :, 1, :], op_emb, state[:, :, 3, :]], dim=2)
        mean = ste_floor(nxt.sum(dim=2) / float(st.N_TOKENS))
        att = _lin(mean, params["aw"], params["ab"])
        res = nxt + att[:, :, None, :]
        B = res.shape[1]
        res_flat = res.reshape(R, B * st.N_TOKENS, dm)
        hid = torch.relu(_lin(res_flat, params["iw"], params["ib"]))
        upd = _lin(hid, params["ow"], params["ob"]).reshape(R, B, st.N_TOKENS, dm)
        return res + upd

    def _readout(state: torch.Tensor) -> torch.Tensor:
        return _lin(state[:, :, 3, :], params["hw"], params["hb"])

    t_start = time.perf_counter()
    chunk_size = 200
    n_inits = 2 * K
    for chunk_start in range(0, steps, chunk_size):
        cs = min(chunk_size, steps - chunk_start)
        c_init = torch.stack([torch.randint(0, n_inits, (cs, clean_batch_size), generator=g) for g in gens], dim=1).to(dev)
        c_ops = [
            torch.stack([torch.multinomial(op_probs_cpu, cs * clean_batch_size, replacement=True, generator=g).reshape(cs, clean_batch_size) for g in gens], dim=1).to(dev)
            for _ in range(D)
        ]
        b_init_c = torch.stack([torch.randint(0, n_inits, (cs, v1_iit_batch_size), generator=g) for g in gens], dim=1).to(dev)
        d_init_c = torch.stack([torch.randint(0, n_inits, (cs, v1_iit_batch_size), generator=g) for g in gens], dim=1).to(dev)
        b_op1_c = torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)
        d_op1_c = torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)
        sops_c = [
            torch.stack([torch.multinomial(op_probs_cpu, cs * v1_iit_batch_size, replacement=True, generator=g).reshape(cs, v1_iit_batch_size) for g in gens], dim=1).to(dev)
            for _ in range(D - 1)
        ]

        for local_t in range(cs):
            optimizer.zero_grad(set_to_none=True)
            init_idx = c_init[local_t]
            s_cur = init_idx // 2
            h = init_table[init_idx]
            h1 = None
            s1 = None
            for v in range(D):
                op_v = c_ops[v][local_t]
                h = _step_tied(h, op_table[op_v])
                s_cur = trans_table[s_cur, op_v]
                if v == 0:
                    h1 = h
                    s1 = s_cur
            clean_logits = _readout(h) / scale_f
            task_losses = F.cross_entropy(clean_logits.reshape(-1, K), s_cur.reshape(-1), reduction="none").reshape(R, clean_batch_size).mean(dim=-1)
            aux_losses = ((h1[:, :, 3, 0:2] / scale_f - xy_table[s1]) ** 2).mean(dim=(-1, -2))

            b_init = b_init_c[local_t]
            d_init = d_init_c[local_t]
            b_op1 = b_op1_c[local_t]
            d_op1 = d_op1_c[local_t]
            h1_b = _step_tied(init_table[b_init], op_table[b_op1])
            h1_d = _step_tied(init_table[d_init], op_table[d_op1])
            s_cf = trans_table[d_init // 2, d_op1]
            patched_t3 = torch.cat([h1_d[:, :, 3, 0:2], h1_b[:, :, 3, 2:]], dim=-1)
            h_patch = torch.stack([h1_b[:, :, 0, :], h1_b[:, :, 1, :], h1_b[:, :, 2, :], patched_t3], dim=2)
            for v in range(D - 1):
                sop_v = sops_c[v][local_t]
                h_patch = _step_tied(h_patch, op_table[sop_v])
                s_cf = trans_table[s_cf, sop_v]
            cf_logits = _readout(h_patch) / scale_f
            iit_losses = F.cross_entropy(cf_logits.reshape(-1, K), s_cf.reshape(-1), reduction="none").reshape(R, v1_iit_batch_size).mean(dim=-1)

            per_root_loss = task_losses + aux_weight * aux_losses + iit_weight * iit_losses
            if not bool(torch.isfinite(per_root_loss).all().item()):
                raise RuntimeError(f"nonfinite loss at step {chunk_start + local_t + 1} for {spec.regime_id}")
            per_root_loss.sum().backward()

            # Strictly independent per-root gradient clipping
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

    elapsed_s = time.perf_counter() - t_start

    exported: list[dict[str, Any]] = []
    with torch.no_grad():
        for r_i in range(R):
            mdl = {
                "schema": st.SCHEMA,
                "regime_id": spec.regime_id,
                "architecture": "tied",
                "depth": D,
                "scale": scale,
                "d_model": dm,
                "d_ff": dff,
                "n_tokens": st.N_TOKENS,
                "n_classes": K,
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
            st.validate_scale_model(mdl, spec)
            exported.append(mdl)

    # Bit-exact parity & numeric bound audit across ALL R roots on eval_prefixes x DEV_OPS
    eval_p = st.make_eval_prefixes(spec)
    max_bound = 0.0
    n_compared = 0
    with torch.no_grad():
        init_p = torch.tensor([spec.embed_init(p[0], p[1]) for p in eval_p], dtype=torch.float64, device=dev).unsqueeze(0).expand(R, -1, -1, -1)
        h_g = init_p
        for v in range(D - 1):
            op_v = torch.stack([op_table[spec.op_index[p[2][v]]] for p in eval_p], dim=0).unsqueeze(0).expand(R, -1, -1)
            h_g = _step_tied(h_g, op_v)
            max_bound = max(max_bound, float(h_g.abs().sum(dim=2).max().item()))
        # Audit weight-activation product bound against 2^53
        for wn, hn in (("aw", dm), ("iw", dff), ("ow", dm), ("hw", K)):
            wi = torch.round(params[wn] * scale_f).abs()
            row_l1 = float(wi.sum(dim=-1).max().item())
            act_max = float(h_g.abs().max().item())
            max_bound = max(max_bound, row_l1 * act_max)

        for op_last in spec.dev_ops:
            op_l = op_table[spec.op_index[op_last]].view(1, 1, -1).expand(R, len(eval_p), -1)
            lg_g = _readout(_step_tied(h_g, op_l)).to(torch.int64).cpu().tolist()
            for r_i, m in enumerate(exported):
                for p_i, (s0, nu, ops) in enumerate(eval_p):
                    lg_py = st.clean_rollout_logits(m, s0, nu, ops + (op_last,), spec)
                    n_compared += 1
                    if lg_g[r_i][p_i] != lg_py:
                        raise RuntimeError(
                            f"GPU/Python exact parity mismatch {spec.regime_id} seed={seeds[r_i]} p={p_i} op={op_last}"
                        )

    if max_bound >= float(2 ** 53):
        raise RuntimeError(f"float64 integer exactness bound exceeded: {max_bound}")

    return exported, {
        "regime_id": spec.regime_id,
        "n_roots": R,
        "steps": steps,
        "learning_rate": learning_rate,
        "device": str(dev),
        "train_elapsed_seconds": round(elapsed_s, 3),
        "parity_n_compared": n_compared,
        "parity_mismatches": 0,
        "max_sum_abs_bound": max_bound,
        "below_2pow53": max_bound < float(2 ** 53),
    }
