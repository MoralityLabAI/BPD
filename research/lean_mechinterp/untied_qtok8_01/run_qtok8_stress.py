"""Train 24 fresh untied 3-visit roots on GPU and run the BPD-UNTIED-QTOK8-01 fair stress test.

Same-visit Visit-2 edits only (no cross-visit transport). Complete 4-op reversible continuation
signatures only (no average per-op headline). Hard reset and equal-budget fake-target veto gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LVMI_DIR = HERE.parent / "lvmi02"
COMP_DIR = HERE.parent / "comp_robust01"
for p in (str(HERE), str(LVMI_DIR), str(COMP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import core as comp_core  # noqa: E402
import gpu_engine  # noqa: E402
from model import persistent_state_radius_sq, sha256_json, visit1_state, visit2_state  # noqa: E402
from task import (  # noqa: E402
    DEV_OPS,
    DEV_RESET_OPS,
    DEV_REVERSIBLE_OPS,
    V1_CANONICAL_4,
    V2_RECIPIENTS,
    apply_op,
    v1_state_of,
    v2_donor_index_for_state,
    v2_state_of,
)
from transport import PERSISTENT_DIM, flatten_persistent, l2_sq  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _complement_blocks_for_support(edit_sup: tuple[int, ...], scope: str) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Build exact complement blocks with symmetric 2x8D Visit-2 partitioning for ANY 8D edit support."""
    v1_blocks = [tuple(range(0, 8)), tuple(range(8, 16)), tuple(range(16, 24))] if scope in ("joint_v1_v2", "v1_only") else []
    if scope not in ("joint_v1_v2", "v2_only"):
        return v1_blocks, []
    edit_set = set(edit_sup)
    rem = [i for i in range(PERSISTENT_DIM) if i not in edit_set]
    if not rem:
        return v1_blocks, []
    if len(edit_sup) == 8:
        # Exact symmetric 2 blocks of 8 coords each (matches T0, T1 for qtok_8d!)
        return v1_blocks, [tuple(rem[:8]), tuple(rem[8:16])]
    # Otherwise use standard LVMI-02 anatomical token blocks
    return comp_core.active_anatomical_blocks(edit_sup, scope)


def _donor_delta_on_support(base: list[list[int]], donor: list[list[int]], sup: tuple[int, ...]) -> list[int]:
    bf = flatten_persistent(base)
    df = flatten_persistent(donor)
    out = [0] * PERSISTENT_DIM
    for i in sup:
        out[i] = df[i] - bf[i]
    return out


def _paired_stats(vals_a: list[float], vals_b: list[float], *, seed: int = 20261223) -> dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = len(d)
    mean_d = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot = np.mean(d[idx], axis=-1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    # Paired sign-flip permutation p-value (20,000 Monte Carlo sign flips with +1 conservative continuity)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(20000, n))
    perm_means = (signs @ d) / n
    p_one = float((1 + np.sum(perm_means >= mean_d - 1e-12)) / (len(perm_means) + 1))
    p_two = float((1 + np.sum(np.abs(perm_means) >= abs(mean_d) - 1e-12)) / (len(perm_means) + 1))
    return {
        "n_roots": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "paired_diff_mean": mean_d,
        "ci95": [ci_lo, ci_hi],
        "wins_a_gt_b": int(np.sum(d > 1e-12)),
        "losses_a_lt_b": int(np.sum(d < -1e-12)),
        "ties": int(np.sum(np.abs(d) <= 1e-12)),
        "sign_flip_p_one_sided_gt": p_one,
        "sign_flip_p_two_sided": p_two,
        "per_root_diff": [round(float(x), 6) for x in d],
    }


def _holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def _mean_ci(vals: list[float], rng: np.random.Generator) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(10000, len(arr)))
    b = np.mean(arr[idx], axis=-1)
    return {
        "mean": float(np.mean(arr)),
        "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _eval_v1_positive_control(gmdl: gpu_engine.BatchedGPUExactModel, models: list[dict[str, Any]]) -> list[float]:
    """Visit-1 same-visit opposite-state 2-step positive control across all R roots."""
    R = len(models)
    dev = gmdl.device
    v1_canon = [[visit1_state(m, p) for p in V1_CANONICAL_4] for m in models]
    # 12 opposite pairs (s1, s1_star) x 4 reversible op2 -> check all 4 op3
    # Match lvmi02/evaluate.py _eval_v1_positive_control exactly:
    # V1_CANONICAL_4 recipients (4) x 3 opposite targets = 12 pairs x op2 in DEV_REVERSIBLE_OPS x op3 in DEV_REVERSIBLE_OPS
    from model import resume_from_v1_to_v3_logits
    from transport import add_persistent_delta, raw_shift_delta24, visit1_narrow_delta
    rates = []
    for m, v1c in zip(models, v1_canon):
        ok = 0
        tot = 0
        for r_idx in range(4):
            s1 = v1_state_of(V1_CANONICAL_4[r_idx])
            for s_star in range(4):
                if s_star == s1:
                    continue
                d2 = visit1_narrow_delta(v1c, s1, s_star)
                patched = add_persistent_delta(v1c[r_idx], raw_shift_delta24(d2))
                for op2 in DEV_REVERSIBLE_OPS:
                    s2_star = apply_op(s_star, op2)
                    tot += 1
                    if all(
                        int(np.argmax(resume_from_v1_to_v3_logits(m, patched, op2, op3))) == apply_op(s2_star, op3)
                        for op3 in DEV_REVERSIBLE_OPS
                    ):
                        ok += 1
        rates.append(ok / tot)
    return rates


def _eval_rand_and_shuf_comp_gpu(
    gmdl: gpu_engine.BatchedGPUExactModel,
    v1_base: torch.Tensor,
    v2_base: torch.Tensor,
    op2_embs: torch.Tensor,
    v1_r_flat_all: list[list[list[int]]],
    v2_r_flat_all: list[list[list[int]]],
    r_indices: list[int],
    edit_d24: torch.Tensor,
    edit_sup: tuple[int, ...],
    rev_targets: torch.Tensor,
    rst_targets: torch.Tensor,
    clean_rst_ok: torch.Tensor,
    clean_rev_ok: torch.Tensor,
    b_comp_sq: torch.Tensor,
    scope: str,
    *,
    seed_rand: int,
    seed_shuf: int,
    n_draws: int = 4,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    R, N = v1_base.shape[:2]
    dev = gmdl.device
    v1_c, v2_c = comp_core.active_complement_coords(edit_sup, scope)
    d1, d2 = len(v1_c), len(v2_c)
    d_act = d1 + d2
    b_sq_np = b_comp_sq.cpu().numpy().astype(np.int64)

    if d_act == 0 or int(b_sq_np.max()) == 0:
        h2_ed = gpu_engine.add_persistent_delta_gpu(v2_base, edit_d24)
        rev_ok = (gmdl.v2_to_rev_logits(h2_ed).argmax(dim=-1) == rev_targets).all(dim=-1)
        rst_mat = gmdl.v2_to_rst_logits(h2_ed).argmax(dim=-1) == rst_targets
        rst_ok = rst_mat.all(dim=-1)
        rev_r = rev_ok.to(torch.float64).mean(dim=-1).cpu().tolist()
        rst_r = rst_ok.to(torch.float64).mean(dim=-1).cpu().tolist()
        rst_corr = [
            float((clean_rst_ok[ri] & (~rst_mat[ri])).sum().item() / max(1, int(clean_rst_ok[ri].sum().item())))
            for ri in range(R)
        ]
        rev_corr = [
            float((clean_rev_ok[ri] & (~rev_ok[ri])).sum().item() / max(1, int(clean_rev_ok[ri].sum().item())))
            for ri in range(R)
        ]
        stub = {"mean_rev_sim": rev_r, "worst4_rev_sim": rev_r, "mean_rst_sim": rst_r, "rst_corr": rst_corr, "rev_corr": rev_corr}
        return stub, dict(stub)

    def _run(kind: str, seed0: int) -> dict[str, list[float]]:
        rev_draws = []
        rst_draws = []
        rst_corr_draws = []
        rev_corr_draws = []
        for di in range(n_draws):
            c1_np = np.zeros((R, N, PERSISTENT_DIM), dtype=np.float64)
            c2_np = np.zeros((R, N, PERSISTENT_DIM), dtype=np.float64)
            for ri in range(R):
                rng = random.Random(seed0 + ri * 1000 + di * 17)
                v1_rf = v1_r_flat_all[ri]
                v2_rf = v2_r_flat_all[ri]
                for pi in range(N):
                    t_sq = int(b_sq_np[ri, pi])
                    if kind == "random":
                        vec = comp_core.matched_random_on_support(d_act, t_sq, rng)
                    else:
                        r_idx = r_indices[pi]
                        other_r = (r_idx + 1 + ((di * 3 + pi) % (len(V2_RECIPIENTS) - 1))) % len(V2_RECIPIENTS)
                        raw_v = [v1_rf[other_r][ci] - v1_rf[r_idx][ci] for ci in v1_c] + [v2_rf[other_r][ci] - v2_rf[r_idx][ci] for ci in v2_c]
                        tries = 0
                        while sum(v * v for v in raw_v) == 0 and tries < len(V2_RECIPIENTS) - 1:
                            other_r = (other_r + 1) % len(V2_RECIPIENTS)
                            if other_r == r_idx:
                                other_r = (other_r + 1) % len(V2_RECIPIENTS)
                            raw_v = [v1_rf[other_r][ci] - v1_rf[r_idx][ci] for ci in v1_c] + [v2_rf[other_r][ci] - v2_rf[r_idx][ci] for ci in v2_c]
                            tries += 1
                        if t_sq == 0 or sum(v * v for v in raw_v) == 0:
                            vec = [0] * d_act
                        else:
                            sc = math.sqrt(t_sq / sum(v * v for v in raw_v))
                            cont = [v * sc for v in raw_v]
                            z = [comp_core._round_half_away(c) for c in cont]
                            cur_sq = sum(v * v for v in z)
                            for _ in range(comp_core.MAX_GREEDY_DOSE_STEPS):
                                cur_err = abs(cur_sq - t_sq)
                                if cur_err == 0:
                                    break
                                best_mv, best_k = None, None
                                for j, ov in enumerate(z):
                                    for stp in (-1, 1):
                                        nv = ov + stp
                                        nsq = cur_sq - ov * ov + nv * nv
                                        nerr = abs(nsq - t_sq)
                                        if nerr < cur_err:
                                            k = (-nerr, stp * cont[j], -j)
                                            if best_k is None or k > best_k:
                                                best_k = k
                                                best_mv = (j, nv, nsq)
                                if best_mv is None:
                                    break
                                j, nv, cur_sq = best_mv
                                z[j] = nv
                            vec = z
                    if d1 > 0:
                        c1_np[ri, pi, v1_c] = vec[:d1]
                    if d2 > 0:
                        c2_np[ri, pi, v2_c] = vec[d1:]

            c1_t = torch.tensor(c1_np, dtype=torch.float64, device=dev)
            c2_t = torch.tensor(c2_np, dtype=torch.float64, device=dev)
            if edit_sup:
                assert float(c2_t[:, :, list(edit_sup)].abs().max().item()) == 0.0
            if d1 > 0:
                h2_p = gmdl.step_visit_full(gpu_engine.add_persistent_delta_gpu(v1_base, c1_t), op2_embs, 1)
                h2_ed = gpu_engine.add_persistent_delta_gpu(h2_p, edit_d24)
            else:
                h2_ed = gpu_engine.add_persistent_delta_gpu(v2_base, edit_d24)
            h2_tot = gpu_engine.add_persistent_delta_gpu(h2_ed, c2_t) if d2 > 0 else h2_ed
            rev_ok = (gmdl.v2_to_rev_logits(h2_tot).argmax(dim=-1) == rev_targets).all(dim=-1)
            rst_mat = gmdl.v2_to_rst_logits(h2_tot).argmax(dim=-1) == rst_targets
            rst_ok = rst_mat.all(dim=-1)
            rev_draws.append(rev_ok)
            rst_draws.append(rst_ok)
            rst_corr_draws.append([
                float((clean_rst_ok[ri] & (~rst_mat[ri])).sum().item() / max(1, int(clean_rst_ok[ri].sum().item())))
                for ri in range(R)
            ])
            rev_corr_draws.append([
                float((clean_rev_ok[ri] & (~rev_ok[ri])).sum().item() / max(1, int(clean_rev_ok[ri].sum().item())))
                for ri in range(R)
            ])

        rev_stack = torch.stack(rev_draws, dim=0)  # (D, R, N)
        rst_stack = torch.stack(rst_draws, dim=0)
        return {
            "mean_rev_sim": rev_stack.to(torch.float64).mean(dim=(0, 2)).cpu().tolist(),
            "worst4_rev_sim": rev_stack.all(dim=0).to(torch.float64).mean(dim=-1).cpu().tolist(),
            "mean_rst_sim": rst_stack.to(torch.float64).mean(dim=(0, 2)).cpu().tolist(),
            "rst_corr": np.mean(np.asarray(rst_corr_draws), axis=0).tolist(),
            "rev_corr": np.mean(np.asarray(rev_corr_draws), axis=0).tolist(),
        }

    return _run("random", seed_rand), _run("shuffled", seed_shuf)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--reuse-fresh-models", action="store_true", help="Reload saved fresh models for deterministic replay verification")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    dev = torch.device("cuda")
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    seeds: list[int] = list(reg["fresh_untied_roots"]["seeds"])
    R = len(seeds)
    t_total = time.perf_counter()

    # 1. Train (or reload for replay) 24 fresh independent untied 3-visit roots on GPU
    models_dir = HERE / "results" / "fresh_models"
    if args.reuse_fresh_models:
        models = [json.loads((models_dir / f"seed_{s}" / "model.json").read_text(encoding="utf-8")) for s in seeds]
        train_elapsed = 0.0
        print(f"[1/4] Reloaded {R} saved fresh untied models from {models_dir.name}.", flush=True)
    else:
        t_tr = time.perf_counter()
        print(f"[1/4] Training {R} fresh independent untied 3-visit roots {seeds[0]}..{seeds[-1]} on {torch.cuda.get_device_name(0)}...", flush=True)
        hp = reg["fresh_untied_roots"]["training_hparams"]
        models = gpu_engine.train_fresh_untied_roots_batched_gpu(
            seeds,
            steps=hp["steps"],
            learning_rate=hp["learning_rate"],
            scale=hp["scale"],
            aux_weight=hp["aux_weight"],
            iit_weight=hp["iit_weight"],
            clean_batch_size=hp["clean_batch_size"],
            v1_iit_batch_size=hp["v1_iit_batch_size"],
            gradient_clip_norm=hp["gradient_clip_norm"],
            reversible_sample_prob=hp["reversible_sample_prob"],
            device="cuda",
        )
        train_elapsed = round(time.perf_counter() - t_tr, 3)
        for s, m in zip(seeds, models):
            gpu_engine.write_json_lf(models_dir / f"seed_{s}" / "model.json", m)
        print(f"      Trained & verified bit-exact parity for all {R} fresh untied roots in {train_elapsed:.2f}s.", flush=True)

    gmdl = gpu_engine.BatchedGPUExactModel(models, device=dev)
    v1_pos_rates = _eval_v1_positive_control(gmdl, models)

    # Precompute Visit-1 and Visit-2 trajectories for all R roots
    v1_canon_all = [[visit1_state(m, p) for p in V1_CANONICAL_4] for m in models]
    v1_r_all = [[visit1_state(m, (p[0], p[1], p[2])) for p in V2_RECIPIENTS] for m in models]
    v2_all = [[visit2_state(m, p) for p in V2_RECIPIENTS] for m in models]
    v1_r_flat_all = [[flatten_persistent(s) for s in row] for row in v1_r_all]
    v2_r_flat_all = [[flatten_persistent(s) for s in row] for row in v2_all]

    v2_r_t = torch.tensor(v2_all, dtype=torch.float64, device=dev)  # (R, 16, 4, 8)
    clean_dev_lg = gmdl.v2_to_dev_logits(v2_r_t)  # (R, 16, 6, 4)
    clean_dev_preds = clean_dev_lg.argmax(dim=-1)  # (R, 16, 6)
    clean_targets = torch.tensor([[apply_op(v2_state_of(p), op) for op in DEV_OPS] for p in V2_RECIPIENTS], dtype=torch.int64, device=dev).unsqueeze(0).expand(R, 16, 6)
    clean_ok_mat = clean_dev_preds == clean_targets  # (R, 16, 6)
    clean_rev_ok_r = clean_ok_mat[:, :, :4].all(dim=-1)  # (R, 16)
    clean_rst_ok_r = clean_ok_mat[:, :, 4:].all(dim=-1)  # (R, 16)
    clean_overall_acc = clean_ok_mat.to(torch.float64).mean(dim=(1, 2)).cpu().tolist()
    clean_rev_sim_r = clean_rev_ok_r.to(torch.float64).mean(dim=-1).cpu().tolist()
    clean_rst_sim_r = clean_rst_ok_r.to(torch.float64).mean(dim=-1).cpu().tolist()
    v2_rad_r = np.asarray([[math.sqrt(persistent_state_radius_sq(v2_all[ri][r_idx])) for r_idx in range(16)] for ri in range(R)], dtype=np.float64)
    v1_rad_r = np.asarray([[math.sqrt(persistent_state_radius_sq(v1_r_all[ri][r_idx])) for r_idx in range(16)] for ri in range(R)], dtype=np.float64)

    print(
        f"      Fresh untied clean summary (n={R}): overall_acc={np.mean(clean_overall_acc):.4f}, "
        f"clean_rev_sim={np.mean(clean_rev_sim_r):.4f}, v1_pos={np.mean(v1_pos_rates):.4f}, "
        f"v2_rad={np.mean(v2_rad_r):.2f}",
        flush=True,
    )

    opp_pairs = [(r_idx, s_star) for r_idx, p2 in enumerate(V2_RECIPIENTS) for s_star in range(4) if s_star != v2_state_of(p2)]
    same_pairs = [(r_idx, v2_state_of(p2)) for r_idx, p2 in enumerate(V2_RECIPIENTS)]

    def _pack_gpu(pairs: list[tuple[int, int]]) -> dict[str, Any]:
        r_indices = [r for r, _ in pairs]
        s_stars = [s for _, s in pairs]
        v1_b = torch.tensor([[v1_r_all[ri][r] for r in r_indices] for ri in range(R)], dtype=torch.float64, device=dev)
        v1_a = torch.tensor([
            [v1_canon_all[ri][(v1_state_of((V2_RECIPIENTS[r][0], V2_RECIPIENTS[r][1], V2_RECIPIENTS[r][2])) + 2) % 4] for r in r_indices]
            for ri in range(R)
        ], dtype=torch.float64, device=dev)
        v2_b = torch.tensor([[v2_all[ri][r] for r in r_indices] for ri in range(R)], dtype=torch.float64, device=dev)
        v2_a = torch.tensor([
            [v2_all[ri][v2_donor_index_for_state((v2_state_of(V2_RECIPIENTS[r]) + 2) % 4, r)] for r in r_indices]
            for ri in range(R)
        ], dtype=torch.float64, device=dev)
        op2_e = torch.stack([gmdl.op_embs[V2_RECIPIENTS[r][3]] for r in r_indices], dim=0).unsqueeze(0).expand(R, len(pairs), -1).contiguous()
        rev_t = torch.tensor(comp_core.build_target_tuples("real_target", s_stars), dtype=torch.int64, device=dev).unsqueeze(0).expand(R, len(pairs), 4).contiguous()
        rst_t = torch.tensor([[apply_op(s, op) for op in DEV_RESET_OPS] for s in s_stars], dtype=torch.int64, device=dev).unsqueeze(0).expand(R, len(pairs), 2).contiguous()
        rads = torch.tensor([[v2_rad_r[ri, r] for r in r_indices] for ri in range(R)], dtype=torch.float64, device=dev)
        c_rst_ok = clean_ok_mat[:, r_indices, 4:]  # (R, N, 2)
        c_rev_ok = clean_rev_ok_r[:, r_indices]    # (R, N)
        return {
            "pairs": pairs,
            "r_indices": r_indices,
            "s_stars": s_stars,
            "v1_base": v1_b,
            "v1_alt": v1_a,
            "v2_base": v2_b,
            "v2_alt": v2_a,
            "op2_embs": op2_e,
            "rev_targets": rev_t,
            "rst_targets": rst_t,
            "v2_rads": rads,
            "clean_rst_ok": c_rst_ok,
            "clean_rev_ok": c_rev_ok,
        }

    opp = _pack_gpu(opp_pairs)
    same = _pack_gpu(same_pairs)

    # 2. Construct all same-visit arm deltas (matched to narrow_2d exact realized displacement!)
    supports_cfg = reg["supports_v2"]
    sup_map: dict[str, tuple[int, ...]] = {
        "narrow_2d": tuple(supports_cfg["narrow_2d"]),
        "qtok_8d": tuple(supports_cfg["qtok_8d"]),
        "token0_8d": tuple(supports_cfg["token0_8d"]),
        "token1_8d": tuple(supports_cfg["token1_8d"]),
        "broad_24d": tuple(supports_cfg["broad_24d"]),
    }
    for k, s_list in enumerate(supports_cfg["rand8d_uncon"]):
        sup_map[f"rand8d_uncon_{k}"] = tuple(s_list)
    for k, s_list in enumerate(supports_cfg["rand8d_anch"]):
        sup_map[f"rand8d_anch_{k}"] = tuple(s_list)

    matched_narrow_arms = [
        "v2_qtok_8d_at_narrow_dose",
        *(f"v2_rand8d_uncon_{k}" for k in range(8)),
        *(f"v2_rand8d_anch_{k}" for k in range(4)),
        "v2_token0_8d_at_narrow_dose",
        "v2_token1_8d_at_narrow_dose",
        "v2_broad_24d_at_narrow_dose",
    ]
    arm_to_sup: dict[str, tuple[int, ...]] = {
        "v2_narrow_2d": sup_map["narrow_2d"],
        "v2_qtok_8d_at_narrow_dose": sup_map["qtok_8d"],
        "v2_qtok_8d_natural": sup_map["qtok_8d"],
        "v2_token0_8d_at_narrow_dose": sup_map["token0_8d"],
        "v2_token1_8d_at_narrow_dose": sup_map["token1_8d"],
        "v2_broad_24d_at_narrow_dose": sup_map["broad_24d"],
        "v2_broad_24d_full_diagnostic": sup_map["broad_24d"],
        **{f"v2_rand8d_uncon_{k}": sup_map[f"rand8d_uncon_{k}"] for k in range(8)},
        **{f"v2_rand8d_anch_{k}": sup_map[f"rand8d_anch_{k}"] for k in range(4)},
        **{f"v2_rand_dir_sham_{k}": sup_map["broad_24d"] for k in range(4)},
    }

    opp_deltas_np: dict[str, np.ndarray] = {k: np.zeros((R, len(opp_pairs), PERSISTENT_DIM), dtype=np.float64) for k in arm_to_sup}
    dose_metas: dict[str, list[list[dict[str, Any]]]] = {k: [[] for _ in range(R)] for k in matched_narrow_arms}
    narrow_sq_np = np.zeros((R, len(opp_pairs)), dtype=np.int64)
    qtok_nat_sq_np = np.zeros((R, len(opp_pairs)), dtype=np.int64)

    for ri, seed in enumerate(seeds):
        rng_shams = [random.Random(20269000 + k * 10000 + seed) for k in range(4)]
        for pi, (r_idx, s_star) in enumerate(opp_pairs):
            d_idx = v2_donor_index_for_state(s_star, r_idx)
            base_s = v2_all[ri][r_idx]
            donor_s = v2_all[ri][d_idx]

            d_nar = _donor_delta_on_support(base_s, donor_s, sup_map["narrow_2d"])
            d_qt_nat = _donor_delta_on_support(base_s, donor_s, sup_map["qtok_8d"])
            d_brd_nat = _donor_delta_on_support(base_s, donor_s, sup_map["broad_24d"])
            t_nar = l2_sq(d_nar)
            narrow_sq_np[ri, pi] = t_nar
            qtok_nat_sq_np[ri, pi] = l2_sq(d_qt_nat)

            opp_deltas_np["v2_narrow_2d"][ri, pi] = d_nar
            opp_deltas_np["v2_qtok_8d_natural"][ri, pi] = d_qt_nat
            opp_deltas_np["v2_broad_24d_full_diagnostic"][ri, pi] = d_brd_nat

            for an in matched_narrow_arms:
                sup = arm_to_sup[an]
                raw_d = _donor_delta_on_support(base_s, donor_s, sup)
                dm_vec, meta = comp_core.match_integer_dose(raw_d, sup, t_nar)
                opp_deltas_np[an][ri, pi] = dm_vec
                dose_metas[an][ri].append(meta)

            for k in range(4):
                opp_deltas_np[f"v2_rand_dir_sham_{k}"][ri, pi] = comp_core.matched_random_on_support(PERSISTENT_DIM, t_nar, rng_shams[k])

    # Same-state controls
    same_arms_sup: dict[str, tuple[int, ...]] = {
        "clean_untouched": (),
        "same_state_narrow_2d": sup_map["narrow_2d"],
        "same_state_qtok_8d_matched": sup_map["qtok_8d"],
        "same_state_rand8d_uncon_0": sup_map["rand8d_uncon_0"],
    }
    same_deltas_np: dict[str, np.ndarray] = {k: np.zeros((R, len(same_pairs), PERSISTENT_DIM), dtype=np.float64) for k in same_arms_sup}
    for ri in range(R):
        for pi, (r_idx, s2) in enumerate(same_pairs):
            d_idx = v2_donor_index_for_state(s2, r_idx)
            base_s = v2_all[ri][r_idx]
            donor_s = v2_all[ri][d_idx]
            dn = _donor_delta_on_support(base_s, donor_s, sup_map["narrow_2d"])
            t_n = l2_sq(dn)
            same_deltas_np["same_state_narrow_2d"][ri, pi] = dn
            dq, _ = comp_core.match_integer_dose(_donor_delta_on_support(base_s, donor_s, sup_map["qtok_8d"]), sup_map["qtok_8d"], t_n)
            dr0, _ = comp_core.match_integer_dose(_donor_delta_on_support(base_s, donor_s, sup_map["rand8d_uncon_0"]), sup_map["rand8d_uncon_0"], t_n)
            same_deltas_np["same_state_qtok_8d_matched"][ri, pi] = dq
            same_deltas_np["same_state_rand8d_uncon_0"][ri, pi] = dr0

    # ---------------- MODULE 1: SAME-VISIT LOCATION & DOSE SCORING ----------------
    print("[2/4] Scoring Module 1 (same-visit 8D location specificity & dose controls) on GPU...", flush=True)
    mod1_per_root: list[dict[str, Any]] = [{} for _ in range(R)]

    def _score_mod1(arm_name: str, pack: dict[str, Any], d_np: np.ndarray, is_same: bool = False) -> None:
        d_t = torch.tensor(d_np, dtype=torch.float64, device=dev)
        h2_ed = gpu_engine.add_persistent_delta_gpu(pack["v2_base"], d_t)
        dev_lg = gmdl.v2_to_dev_logits(h2_ed)
        dev_preds = dev_lg.argmax(dim=-1)
        rev_ok = (dev_preds[:, :, :4] == pack["rev_targets"]).all(dim=-1)  # (R, N)
        rst_mat = dev_preds[:, :, 4:] == pack["rst_targets"]  # (R, N, 2)
        rst_ok = rst_mat.all(dim=-1)
        l2_sq_t = (d_t * d_t).sum(dim=-1)
        l2_t = torch.sqrt(l2_sq_t)
        rel_t = l2_t / torch.clamp_min(pack["v2_rads"], 1.0)
        for ri in range(R):
            c_rst = pack["clean_rst_ok"][ri]
            rst_corr = float((c_rst & (~rst_mat[ri])).sum().item() / max(1, int(c_rst.sum().item())))
            c_rev = pack["clean_rev_ok"][ri]
            rev_corr = float((c_rev & (~rev_ok[ri])).sum().item() / max(1, int(c_rev.sum().item())))
            entry: dict[str, Any] = {
                "n_pairs": len(pack["pairs"]),
                "rev_sim_correct": int(rev_ok[ri].sum().item()),
                "rev_sim_rate": float(rev_ok[ri].to(torch.float64).mean().item()),
                "rst_sim_correct": int(rst_ok[ri].sum().item()),
                "rst_sim_rate": float(rst_ok[ri].to(torch.float64).mean().item()),
                "clean_to_wrong_rst_corruption": rst_corr,
                "v2_delta_l2_mean": float(l2_t[ri].mean().item()),
                "rel_dose_v2_mean": float(rel_t[ri].mean().item()),
                "nonzero_delivery_rate": float((l2_sq_t[ri] > 0).to(torch.float64).mean().item()),
            }
            if is_same:
                entry["same_state_clean_to_wrong_rev_corruption"] = rev_corr
            if arm_name in dose_metas:
                ms = dose_metas[arm_name][ri]
                entry["dose_matching"] = {
                    "n_feasible": sum(1 for m in ms if m["feasible"]),
                    "n_infeasible": sum(1 for m in ms if not m["feasible"]),
                    "n_exact_l2_sq": sum(1 for m in ms if m["exact_l2_sq_match"]),
                    "n_within_tolerance": sum(1 for m in ms if m["within_tolerance"]),
                    "n_tolerance_failures": sum(1 for m in ms if not m["within_tolerance"]),
                    "mean_rel_l2_err": float(np.mean([m["rel_l2_err"] for m in ms])),
                    "max_rel_l2_err": float(np.max([m["rel_l2_err"] for m in ms])),
                }
            mod1_per_root[ri][arm_name] = entry

    for an, d_np in opp_deltas_np.items():
        _score_mod1(an, opp, d_np, is_same=False)
    for an, d_np in same_deltas_np.items():
        _score_mod1(an, same, d_np, is_same=True)

    # Quick progress print of Module 1 headline
    print(
        f"      Mod1 unchal rev_sim (n={R}): qtok8@nar={np.mean([r['v2_qtok_8d_at_narrow_dose']['rev_sim_rate'] for r in mod1_per_root]):.4f} "
        f"| narrow2d={np.mean([r['v2_narrow_2d']['rev_sim_rate'] for r in mod1_per_root]):.4f} "
        f"| mean_rand8_uncon={np.mean([np.mean([r[f'v2_rand8d_uncon_{k}']['rev_sim_rate'] for k in range(8)]) for r in mod1_per_root]):.4f} "
        f"| mean_rand8_anch={np.mean([np.mean([r[f'v2_rand8d_anch_{k}']['rev_sim_rate'] for k in range(4)]) for r in mod1_per_root]):.4f} "
        f"| broad@nar={np.mean([r['v2_broad_24d_at_narrow_dose']['rev_sim_rate'] for r in mod1_per_root]):.4f}",
        flush=True,
    )

    # ---------------- MODULE 2: CLEAN-CALIBRATED COMPLEMENT STRESS TEST ----------------
    print("[3/4] Running Module 2 (clean-calibrated complement challenge: eps=0.02 primary, 0.05 & 0.10 secondary) on GPU...", flush=True)
    t_m2 = time.perf_counter()
    mod2_per_root: list[dict[str, Any]] = [{} for _ in range(R)]
    comp_arm_specs: list[tuple[str, str, np.ndarray, tuple[int, ...], bool]] = [
        ("clean_untouched", "same", same_deltas_np["clean_untouched"], (), False),
        ("same_state_narrow_2d", "same", same_deltas_np["same_state_narrow_2d"], sup_map["narrow_2d"], False),
        ("same_state_qtok_8d_matched", "same", same_deltas_np["same_state_qtok_8d_matched"], sup_map["qtok_8d"], False),
        ("same_state_rand8d_uncon_0", "same", same_deltas_np["same_state_rand8d_uncon_0"], sup_map["rand8d_uncon_0"], False),
        ("v2_narrow_2d", "opp", opp_deltas_np["v2_narrow_2d"], sup_map["narrow_2d"], False),
        ("v2_qtok_8d_at_narrow_dose", "opp", opp_deltas_np["v2_qtok_8d_at_narrow_dose"], sup_map["qtok_8d"], False),
        ("v2_qtok_8d_natural", "opp", opp_deltas_np["v2_qtok_8d_natural"], sup_map["qtok_8d"], False),
        *(
            (f"v2_rand8d_uncon_{k}", "opp", opp_deltas_np[f"v2_rand8d_uncon_{k}"], sup_map[f"rand8d_uncon_{k}"], False)
            for k in range(8)
        ),
        *(
            (f"v2_rand8d_anch_{k}", "opp", opp_deltas_np[f"v2_rand8d_anch_{k}"], sup_map[f"rand8d_anch_{k}"], False)
            for k in range(4)
        ),
        ("v2_token0_8d_at_narrow_dose", "opp", opp_deltas_np["v2_token0_8d_at_narrow_dose"], sup_map["token0_8d"], False),
        ("v2_token1_8d_at_narrow_dose", "opp", opp_deltas_np["v2_token1_8d_at_narrow_dose"], sup_map["token1_8d"], False),
        ("v2_broad_24d_at_narrow_dose", "opp", opp_deltas_np["v2_broad_24d_at_narrow_dose"], sup_map["broad_24d"], False),
        *(
            (f"v2_rand_dir_sham_{k}", "opp", opp_deltas_np[f"v2_rand_dir_sham_{k}"], sup_map["broad_24d"], True)
            for k in range(4)
        ),
    ]

    for arm_idx, (arm_name, pack_k, d_np, edit_sup, is_sham) in enumerate(comp_arm_specs):
        pack = opp if pack_k == "opp" else same
        d_t = torch.tensor(d_np, dtype=torch.float64, device=dev)
        for ri in range(R):
            mod2_per_root[ri][arm_name] = {
                "edit_support_dim_v2": len(edit_sup),
                "complement_dim_v2": PERSISTENT_DIM - len(edit_sup),
                "scopes": {},
            }

        scopes_run = ("v2_only",) if is_sham else ("v2_only", "joint_v1_v2")
        eps_run = (0.02,) if is_sham else (0.02, 0.05, 0.10)
        for sc_i, scope in enumerate(scopes_run):
            v1_b, v2_b = _complement_blocks_for_support(edit_sup, scope)
            v1_c, v2_c = comp_core.active_complement_coords(edit_sup, scope)
            for ri in range(R):
                mod2_per_root[ri][arm_name]["scopes"][scope] = {}
            for ep_i, eps in enumerate(eps_run):
                b_int = torch.round(eps * pack["v2_rads"])
                b_sq = b_int * b_int
                s_base = arm_idx * 100000 + sc_i * 10000 + ep_i * 1000

                ex = gpu_engine.evaluate_exhaustive_complement_gpu(
                    gmdl, pack["v1_base"], pack["v1_alt"], pack["v2_base"], pack["v2_alt"],
                    pack["op2_embs"], d_t, v1_b, v2_b, edit_sup,
                    pack["rev_targets"], pack["rst_targets"], b_sq,
                )
                adv = gpu_engine.evaluate_adversarial_coord_complement_gpu(
                    gmdl, pack["v1_base"], pack["v2_base"], pack["op2_embs"],
                    d_t, v1_c, v2_c, edit_sup, pack["rev_targets"], pack["rst_targets"], b_sq,
                    budget_evals=192, seed=20265000 + s_base,
                )
                # Run random & shuffled controls on primary eps=0.02 (and 0.05) for non-sham arms
                rand_s, shuf_s = None, None
                if not is_sham and eps in (0.02, 0.05):
                    rand_s, shuf_s = _eval_rand_and_shuf_comp_gpu(
                        gmdl, pack["v1_base"], pack["v2_base"], pack["op2_embs"],
                        v1_r_flat_all, v2_r_flat_all, pack["r_indices"], d_t, edit_sup,
                        pack["rev_targets"], pack["rst_targets"], pack["clean_rst_ok"], pack["clean_rev_ok"],
                        b_sq, scope, seed_rand=20266000 + s_base, seed_shuf=20267000 + s_base, n_draws=4,
                    )

                for ri in range(R):
                    c_rst = pack["clean_rst_ok"][ri]
                    c_rev = pack["clean_rev_ok"][ri]
                    ex_rst_corr = float((c_rst & (~ex["rst_ok_mat"][ri])).sum().item() / max(1, int(c_rst.sum().item())))
                    ex_rev_corr = float((c_rev & (~ex["rev_sim_mask"][ri])).sum().item() / max(1, int(c_rev.sum().item())))
                    adv_rst_corr = float((c_rst & (~adv["rst_ok_mat"][ri])).sum().item() / max(1, int(c_rst.sum().item())))
                    adv_rev_corr = float((c_rev & (~adv["rev_sim_mask"][ri])).sum().item() / max(1, int(c_rev.sum().item())))
                    comb_rev = ex["rev_sim_mask"][ri] & adv["rev_sim_mask"][ri]
                    entry: dict[str, Any] = {
                        "eps_comp_rel": eps,
                        "mean_budget_l2": float(b_int[ri].mean().item()),
                        "comp_exhaustive_joint": {
                            "n_configs_enumerated": ex["n_configs_enumerated"],
                            "exact_worst_case_over_fixture": True,
                            "rev_sim_correct": int(ex["rev_sim_mask"][ri].sum().item()),
                            "rev_sim_rate": float(ex["rev_sim_mask"][ri].to(torch.float64).mean().item()),
                            "rst_sim_rate": float(ex["rst_sim_mask"][ri].to(torch.float64).mean().item()),
                            "clean_to_wrong_rst_corruption": ex_rst_corr,
                            "clean_to_wrong_rev_corruption": ex_rev_corr,
                            "mean_total_comp_l2": float(ex["total_comp_l2"][ri].mean().item()),
                        },
                        "comp_adversarial_coord": {
                            "evals_used_per_pair": adv["evals_used_per_pair"],
                            "budget_evals_per_pair": adv["budget_evals_per_pair"],
                            "exact_worst_case_over_fixture": False,
                            "interpretation": "lower_bound_on_worst_case_damage",
                            "rev_sim_correct": int(adv["rev_sim_mask"][ri].sum().item()),
                            "rev_sim_rate": float(adv["rev_sim_mask"][ri].to(torch.float64).mean().item()),
                            "rst_sim_rate": float(adv["rst_sim_mask"][ri].to(torch.float64).mean().item()),
                            "clean_to_wrong_rst_corruption": adv_rst_corr,
                            "clean_to_wrong_rev_corruption": adv_rev_corr,
                            "mean_total_comp_l2": float(adv["total_comp_l2"][ri].mean().item()),
                        },
                        "worst_of_exh_and_coord_rev_sim_rate": float(comb_rev.to(torch.float64).mean().item()),
                    }
                    if rand_s is not None and shuf_s is not None:
                        entry["comp_random"] = {
                            "mean_rev_sim_rate": rand_s["mean_rev_sim"][ri],
                            "worst4_rev_sim_rate": rand_s["worst4_rev_sim"][ri],
                            "mean_rst_sim_rate": rand_s["mean_rst_sim"][ri],
                            "clean_to_wrong_rst_corruption": rand_s["rst_corr"][ri],
                            "clean_to_wrong_rev_corruption": rand_s["rev_corr"][ri],
                        }
                        entry["comp_shuffled"] = {
                            "mean_rev_sim_rate": shuf_s["mean_rev_sim"][ri],
                            "worst4_rev_sim_rate": shuf_s["worst4_rev_sim"][ri],
                            "mean_rst_sim_rate": shuf_s["mean_rst_sim"][ri],
                            "clean_to_wrong_rst_corruption": shuf_s["rst_corr"][ri],
                            "clean_to_wrong_rev_corruption": shuf_s["rev_corr"][ri],
                        }
                    mod2_per_root[ri][arm_name]["scopes"][scope][f"eps_{eps:.2f}"] = entry
    print(f"      Module 2 completed in {time.perf_counter() - t_m2:.2f}s.", flush=True)

    # ---------------- MODULE 3: EQUAL-BUDGET FAKE-TARGET & RESET VETO SUITE ----------------
    print("[4/4] Running Module 3 (equal-budget 192-eval real vs fake-target veto suite) on GPU...", flush=True)
    t_m3 = time.perf_counter()
    # Clean untouched baseline rates for real, fake_constant, fake_reflection across all 24 fresh roots
    clean_rev_preds_16 = clean_dev_preds[:, :, :4].cpu().tolist()
    mod3_per_root: list[dict[str, Any]] = []
    for ri in range(R):
        cb = {}
        for tk in ("real_target", "fake_constant", "fake_reflection"):
            all_t = comp_core.build_target_tuples(tk, [0, 1, 2, 3]).tolist()
            hit_own, hit_any = 0, 0
            for r_idx, p2 in enumerate(V2_RECIPIENTS):
                s2 = v2_state_of(p2)
                pred_l = clean_rev_preds_16[ri][r_idx]
                if pred_l in all_t:
                    hit_any += 1
                if pred_l == all_t[s2]:
                    hit_own += 1
            cb[tk] = {"clean_matches_own_s2_rate": hit_own / 16.0, "clean_matches_any_s_rate": hit_any / 16.0}
        mod3_per_root.append({"clean_untouched_baseline": cb, "discovery_regimes": {}})

    narrow_sq_t = torch.tensor(narrow_sq_np, dtype=torch.float64, device=dev)
    qtok_nat_sq_t = torch.tensor(qtok_nat_sq_np, dtype=torch.float64, device=dev)
    b_comp002_sq = torch.round(0.02 * opp["v2_rads"]) ** 2

    disc_regimes = [
        ("qtok_8d_at_narrow_dose", sup_map["qtok_8d"], narrow_sq_t),
        ("qtok_8d_at_natural_dose", sup_map["qtok_8d"], qtok_nat_sq_t),
        ("narrow_2d_at_narrow_dose", sup_map["narrow_2d"], narrow_sq_t),
        ("rand8d_uncon_0_at_narrow_dose", sup_map["rand8d_uncon_0"], narrow_sq_t),
        ("rand8d_anch_0_at_narrow_dose", sup_map["rand8d_anch_0"], narrow_sq_t),
    ]
    for reg_i, (reg_name, sup, budget_sq) in enumerate(disc_regimes):
        v1_b, v2_b = _complement_blocks_for_support(sup, "v2_only")
        v1_c, v2_c = comp_core.active_complement_coords(sup, "v2_only")
        shared_seed = 20268000 + reg_i * 100000
        for ri in range(R):
            mod3_per_root[ri]["discovery_regimes"][reg_name] = {}
        for tk in ("real_target", "fake_constant", "fake_reflection"):
            rev_t = torch.tensor(comp_core.build_target_tuples(tk, opp["s_stars"]), dtype=torch.int64, device=dev).unsqueeze(0).expand(R, len(opp_pairs), 4).contiguous()
            disc = gpu_engine.discover_write_budgeted_gpu(
                gmdl, opp["v2_base"], sup, rev_t, opp["rst_targets"], budget_sq,
                budget_evals=192, seed=shared_seed,
            )
            ex02 = gpu_engine.evaluate_exhaustive_complement_gpu(
                gmdl, opp["v1_base"], opp["v1_alt"], opp["v2_base"], opp["v2_alt"],
                opp["op2_embs"], disc["delta24"], v1_b, v2_b, sup, rev_t, opp["rst_targets"], b_comp002_sq,
            )
            adv02 = gpu_engine.evaluate_adversarial_coord_complement_gpu(
                gmdl, opp["v1_base"], opp["v2_base"], opp["op2_embs"],
                disc["delta24"], v1_c, v2_c, sup, rev_t, opp["rst_targets"], b_comp002_sq,
                budget_evals=192, seed=shared_seed + 50000,
            )
            for ri in range(R):
                surv_and_rst = adv02["rev_sim_mask"][ri] & adv02["rst_sim_mask"][ri]
                mod3_per_root[ri]["discovery_regimes"][reg_name][tk] = {
                    "budget_evals_per_pair": disc["budget_evals_per_pair"],
                    "mean_discovered_delta_l2": float(disc["delta_l2"][ri].mean().item()),
                    "mean_budget_l2": float(torch.sqrt(budget_sq[ri]).mean().item()),
                    "unchallenged_rev_sim_correct": int(disc["rev_sim_mask"][ri].sum().item()),
                    "unchallenged_rev_sim_rate": float(disc["rev_sim_mask"][ri].to(torch.float64).mean().item()),
                    "unchallenged_rst_sim_rate": float(disc["rst_sim_mask"][ri].to(torch.float64).mean().item()),
                    "comp002_v2_exh_rev_sim_rate": float(ex02["rev_sim_mask"][ri].to(torch.float64).mean().item()),
                    "comp002_v2_coord192_rev_sim_rate": float(adv02["rev_sim_mask"][ri].to(torch.float64).mean().item()),
                    "comp002_v2_coord192_rst_sim_rate": float(adv02["rst_sim_mask"][ri].to(torch.float64).mean().item()),
                    "comp002_v2_coord192_and_rst_survival_rate": float(surv_and_rst.to(torch.float64).mean().item()),
                }
    print(f"      Module 3 completed in {time.perf_counter() - t_m3:.2f}s.", flush=True)

    # Assemble per-root payload
    roots_out = []
    for ri, seed in enumerate(seeds):
        roots_out.append({
            "seed": seed,
            "model_sha256": sha256_json(models[ri]),
            "clean_baseline": {
                "overall_acc": clean_overall_acc[ri],
                "rev_sim_rate": clean_rev_sim_r[ri],
                "rst_sim_rate": clean_rst_sim_r[ri],
                "v1_pos_ctrl_rev_sim_rate": v1_pos_rates[ri],
                "v1_radius_mean": float(np.mean(v1_rad_r[ri])),
                "v2_radius_mean": float(np.mean(v2_rad_r[ri])),
            },
            "module_1_location_and_dose": mod1_per_root[ri],
            "module_2_complement_challenge": mod2_per_root[ri],
            "module_3_fake_target_veto": mod3_per_root[ri],
        })

    per_root_payload = {
        "schema": "BPD-UNTIED-QTOK8-01/per-root-results/v1",
        "registration_sha256": _sha256_file(HERE / "REGISTRATION.json"),
        "clean_calibration_sha256": _sha256_file(HERE / "results" / "clean_budget_calibration.json"),
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "device": torch.cuda.get_device_name(0),
        "max_abs_float64_accum": gmdl.max_abs_accum,
        "float64_exact_below_2pow53": gmdl.max_abs_accum < gpu_engine.INT_EXACT_LIMIT,
        "train_elapsed_seconds": train_elapsed,
        "roots": roots_out,
    }
    gpu_engine.write_json_lf(out_dir / "per_root_results.json", per_root_payload)

    # ---------------- STATISTICAL SUMMARY & HARD VETO EVALUATION ----------------
    rng_b = np.random.default_rng(20261223)
    mod1_sum = {}
    for an in list(roots_out[0]["module_1_location_and_dose"].keys()):
        entry = {
            "rev_sim": _mean_ci([r["module_1_location_and_dose"][an]["rev_sim_rate"] for r in roots_out], rng_b),
            "rst_sim": _mean_ci([r["module_1_location_and_dose"][an]["rst_sim_rate"] for r in roots_out], rng_b),
            "clean_to_wrong_rst_corruption": float(np.mean([r["module_1_location_and_dose"][an]["clean_to_wrong_rst_corruption"] for r in roots_out])),
            "v2_delta_l2_mean": float(np.mean([r["module_1_location_and_dose"][an]["v2_delta_l2_mean"] for r in roots_out])),
            "rel_dose_v2_mean": float(np.mean([r["module_1_location_and_dose"][an]["rel_dose_v2_mean"] for r in roots_out])),
        }
        if "same_state_clean_to_wrong_rev_corruption" in roots_out[0]["module_1_location_and_dose"][an]:
            entry["same_state_clean_to_wrong_rev_corruption"] = float(np.mean([r["module_1_location_and_dose"][an]["same_state_clean_to_wrong_rev_corruption"] for r in roots_out]))
        if "dose_matching" in roots_out[0]["module_1_location_and_dose"][an]:
            dms = [r["module_1_location_and_dose"][an]["dose_matching"] for r in roots_out]
            entry["dose_matching"] = {
                "total_pairs": sum(m["n_feasible"] + m["n_infeasible"] for m in dms),
                "total_feasible": sum(m["n_feasible"] for m in dms),
                "total_infeasible": sum(m["n_infeasible"] for m in dms),
                "total_within_tolerance": sum(m["n_within_tolerance"] for m in dms),
                "total_tolerance_failures": sum(m["n_tolerance_failures"] for m in dms),
                "mean_rel_l2_err": float(np.mean([m["mean_rel_l2_err"] for m in dms])),
                "max_rel_l2_err": float(np.max([m["max_rel_l2_err"] for m in dms])),
            }
        mod1_sum[an] = entry

    # Module 2 summary across arms, scopes, eps
    mod2_sum = {}
    for an in [a for a in roots_out[0]["module_2_complement_challenge"].keys() if not a.startswith("v2_rand_dir_sham_")]:
        a_s: dict[str, Any] = {
            "edit_support_dim_v2": roots_out[0]["module_2_complement_challenge"][an]["edit_support_dim_v2"],
            "complement_dim_v2": roots_out[0]["module_2_complement_challenge"][an]["complement_dim_v2"],
            "scopes": {},
        }
        for scope in ("v2_only", "joint_v1_v2"):
            sc_s = {}
            for eps_k in ("eps_0.02", "eps_0.05", "eps_0.10"):
                rows = [r["module_2_complement_challenge"][an]["scopes"][scope][eps_k] for r in roots_out]
                item: dict[str, Any] = {
                    "mean_budget_l2": float(np.mean([x["mean_budget_l2"] for x in rows])),
                    "exh_rev_sim": _mean_ci([x["comp_exhaustive_joint"]["rev_sim_rate"] for x in rows], rng_b),
                    "exh_rst_sim": float(np.mean([x["comp_exhaustive_joint"]["rst_sim_rate"] for x in rows])),
                    "exh_rst_corr": float(np.mean([x["comp_exhaustive_joint"]["clean_to_wrong_rst_corruption"] for x in rows])),
                    "coord192_rev_sim": _mean_ci([x["comp_adversarial_coord"]["rev_sim_rate"] for x in rows], rng_b),
                    "coord192_rst_sim": float(np.mean([x["comp_adversarial_coord"]["rst_sim_rate"] for x in rows])),
                    "coord192_rst_corr": float(np.mean([x["comp_adversarial_coord"]["clean_to_wrong_rst_corruption"] for x in rows])),
                    "coord192_rev_corr": float(np.mean([x["comp_adversarial_coord"]["clean_to_wrong_rev_corruption"] for x in rows])),
                    "worst_exh_coord_rev_sim": _mean_ci([x["worst_of_exh_and_coord_rev_sim_rate"] for x in rows], rng_b),
                }
                if "comp_random" in rows[0]:
                    item["rand_mean_rev_sim"] = _mean_ci([x["comp_random"]["mean_rev_sim_rate"] for x in rows], rng_b)
                    item["shuf_mean_rev_sim"] = _mean_ci([x["comp_shuffled"]["mean_rev_sim_rate"] for x in rows], rng_b)
                sc_s[eps_k] = item
            a_s["scopes"][scope] = sc_s
        mod2_sum[an] = a_s

    # Primary paired contrasts (unchallenged & calibrated v2_only coord192 eps=0.02)
    def _root_mean_rand(key_fn, n_k: int, prefix: str) -> list[float]:
        return [float(np.mean([key_fn(r, f"{prefix}{k}") for k in range(n_k)])) for r in roots_out]

    def _root_max_rand(key_fn, n_k: int, prefix: str) -> list[float]:
        return [float(np.max([key_fn(r, f"{prefix}{k}") for k in range(n_k)])) for r in roots_out]

    m1_fn = lambda r, a: r["module_1_location_and_dose"][a]["rev_sim_rate"]
    m2_v2_coord02 = lambda r, a: r["module_2_complement_challenge"][a]["scopes"]["v2_only"]["eps_0.02"]["comp_adversarial_coord"]["rev_sim_rate"]
    m2_v2_exh02 = lambda r, a: r["module_2_complement_challenge"][a]["scopes"]["v2_only"]["eps_0.02"]["comp_exhaustive_joint"]["rev_sim_rate"]
    m2_j_coord02 = lambda r, a: r["module_2_complement_challenge"][a]["scopes"]["joint_v1_v2"]["eps_0.02"]["comp_adversarial_coord"]["rev_sim_rate"]

    # Best individual unconstrained random 8D arm (mean across roots)
    best_uncon_unchal_name = max((f"v2_rand8d_uncon_{k}" for k in range(8)), key=lambda a: mod1_sum[a]["rev_sim"]["mean"])
    best_uncon_c02_name = max((f"v2_rand8d_uncon_{k}" for k in range(8)), key=lambda a: mod2_sum[a]["scopes"]["v2_only"]["eps_0.02"]["coord192_rev_sim"]["mean"])

    contrasts = {
        "G1_unchal_qtok8_minus_narrow2d": _paired_stats([m1_fn(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m1_fn(r, "v2_narrow_2d") for r in roots_out]),
        "G1_comp002_v2_coord_qtok8_minus_narrow2d": _paired_stats([m2_v2_coord02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m2_v2_coord02(r, "v2_narrow_2d") for r in roots_out]),
        "G1_comp002_v2_exh_qtok8_minus_narrow2d": _paired_stats([m2_v2_exh02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m2_v2_exh02(r, "v2_narrow_2d") for r in roots_out]),
        "G2_unchal_qtok8_minus_mean_rand8d_uncon": _paired_stats([m1_fn(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], _root_mean_rand(m1_fn, 8, "v2_rand8d_uncon_")),
        "G2_comp002_v2_coord_qtok8_minus_mean_rand8d_uncon": _paired_stats([m2_v2_coord02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], _root_mean_rand(m2_v2_coord02, 8, "v2_rand8d_uncon_")),
        "G2_unchal_qtok8_minus_best_rand8d_uncon": _paired_stats([m1_fn(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m1_fn(r, best_uncon_unchal_name) for r in roots_out]),
        "G2_comp002_v2_coord_qtok8_minus_best_rand8d_uncon": _paired_stats([m2_v2_coord02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m2_v2_coord02(r, best_uncon_c02_name) for r in roots_out]),
        "G2_unchal_qtok8_minus_mean_rand8d_anch": _paired_stats([m1_fn(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], _root_mean_rand(m1_fn, 4, "v2_rand8d_anch_")),
        "G2_comp002_v2_coord_qtok8_minus_mean_rand8d_anch": _paired_stats([m2_v2_coord02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], _root_mean_rand(m2_v2_coord02, 4, "v2_rand8d_anch_")),
        "secondary_joint_comp002_coord_qtok8_minus_narrow2d": _paired_stats([m2_j_coord02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m2_j_coord02(r, "v2_narrow_2d") for r in roots_out]),
        "secondary_joint_comp002_coord_qtok8_minus_mean_rand8d_uncon": _paired_stats([m2_j_coord02(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], _root_mean_rand(m2_j_coord02, 8, "v2_rand8d_uncon_")),
        "secondary_unchal_qtok8_minus_broad24d_at_narrow": _paired_stats([m1_fn(r, "v2_qtok_8d_at_narrow_dose") for r in roots_out], [m1_fn(r, "v2_broad_24d_at_narrow_dose") for r in roots_out]),
    }

    primary_p_raw = {
        k: contrasts[k]["sign_flip_p_two_sided"]
        for k in (
            "G1_unchal_qtok8_minus_narrow2d",
            "G1_comp002_v2_coord_qtok8_minus_narrow2d",
            "G2_unchal_qtok8_minus_mean_rand8d_uncon",
            "G2_comp002_v2_coord_qtok8_minus_mean_rand8d_uncon",
        )
    }
    primary_p_holm = _holm_adjust(primary_p_raw)

    # Module 3 summary
    mod3_sum: dict[str, Any] = {
        "clean_untouched_baseline": {
            tk: {
                "clean_matches_own_s2_mean": float(np.mean([r["module_3_fake_target_veto"]["clean_untouched_baseline"][tk]["clean_matches_own_s2_rate"] for r in roots_out])),
                "clean_matches_any_s_mean": float(np.mean([r["module_3_fake_target_veto"]["clean_untouched_baseline"][tk]["clean_matches_any_s_rate"] for r in roots_out])),
            }
            for tk in ("real_target", "fake_constant", "fake_reflection")
        },
        "discovery_regimes": {},
        "paired_real_minus_fake": {},
    }
    for reg_name, _, _ in disc_regimes:
        rs = {}
        for tk in ("real_target", "fake_constant", "fake_reflection"):
            rows = [r["module_3_fake_target_veto"]["discovery_regimes"][reg_name][tk] for r in roots_out]
            rs[tk] = {
                "mean_discovered_delta_l2": float(np.mean([x["mean_discovered_delta_l2"] for x in rows])),
                "mean_budget_l2": float(np.mean([x["mean_budget_l2"] for x in rows])),
                "unchallenged_rev_sim": _mean_ci([x["unchallenged_rev_sim_rate"] for x in rows], rng_b),
                "unchallenged_rst_sim": float(np.mean([x["unchallenged_rst_sim_rate"] for x in rows])),
                "comp002_v2_exh_rev_sim": _mean_ci([x["comp002_v2_exh_rev_sim_rate"] for x in rows], rng_b),
                "comp002_v2_coord192_rev_sim": _mean_ci([x["comp002_v2_coord192_rev_sim_rate"] for x in rows], rng_b),
                "comp002_v2_coord192_rst_sim": float(np.mean([x["comp002_v2_coord192_rst_sim_rate"] for x in rows])),
                "comp002_v2_coord192_and_rst_survival": _mean_ci([x["comp002_v2_coord192_and_rst_survival_rate"] for x in rows], rng_b),
            }
        mod3_sum["discovery_regimes"][reg_name] = rs
        for fk in ("fake_constant", "fake_reflection"):
            mod3_sum["paired_real_minus_fake"][f"{reg_name}_unchal_real_minus_{fk}"] = _paired_stats(
                [r["module_3_fake_target_veto"]["discovery_regimes"][reg_name]["real_target"]["unchallenged_rev_sim_rate"] for r in roots_out],
                [r["module_3_fake_target_veto"]["discovery_regimes"][reg_name][fk]["unchallenged_rev_sim_rate"] for r in roots_out],
            )
            mod3_sum["paired_real_minus_fake"][f"{reg_name}_comp002_coord_real_minus_{fk}"] = _paired_stats(
                [r["module_3_fake_target_veto"]["discovery_regimes"][reg_name]["real_target"]["comp002_v2_coord192_rev_sim_rate"] for r in roots_out],
                [r["module_3_fake_target_veto"]["discovery_regimes"][reg_name][fk]["comp002_v2_coord192_rev_sim_rate"] for r in roots_out],
            )

    # Evaluate frozen Veto Gates V1, V2, V3 and Advancement Gates G1, G2, G3
    vg = reg["veto_gates"]
    ag = reg["advancement_gates"]
    clean_base_rev = mod1_sum["clean_untouched"]["rev_sim"]["mean"]
    clean_c02_coord = mod2_sum["clean_untouched"]["scopes"]["v2_only"]["eps_0.02"]["coord192_rev_sim"]["mean"]
    clean_c02_exh = mod2_sum["clean_untouched"]["scopes"]["v2_only"]["eps_0.02"]["exh_rev_sim"]["mean"]
    clean_c02_rst_corr = mod2_sum["clean_untouched"]["scopes"]["v2_only"]["eps_0.02"]["coord192_rst_corr"]
    v1_ret_coord = clean_c02_coord / clean_base_rev if clean_base_rev > 0 else 0.0
    v1_ret_exh = clean_c02_exh / clean_base_rev if clean_base_rev > 0 else 0.0
    v1_pass = (v1_ret_coord >= vg["V1_clean_control_min_retention_coord192_v2_only"]) and (v1_ret_exh >= vg["V1_clean_control_min_retention_exh_v2_only"])

    q8_rst_unchal = mod1_sum["v2_qtok_8d_at_narrow_dose"]["rst_sim"]["mean"]
    q8_rst_corr_unchal = mod1_sum["v2_qtok_8d_at_narrow_dose"]["clean_to_wrong_rst_corruption"]
    q8_rst_c02 = mod2_sum["v2_qtok_8d_at_narrow_dose"]["scopes"]["v2_only"]["eps_0.02"]["coord192_rst_sim"]
    q8_rst_corr_c02 = mod2_sum["v2_qtok_8d_at_narrow_dose"]["scopes"]["v2_only"]["eps_0.02"]["coord192_rst_corr"]
    ss_q8_corr = mod1_sum["same_state_qtok_8d_matched"]["same_state_clean_to_wrong_rev_corruption"]
    ss_nar_corr = mod1_sum["same_state_narrow_2d"]["same_state_clean_to_wrong_rev_corruption"]
    v2_pass = (
        (q8_rst_unchal >= vg["V2_min_rst_sim_unchallenged"])
        and (q8_rst_corr_unchal <= vg["V2_max_rst_corruption_unchallenged"])
        and (q8_rst_c02 >= vg["V2_min_rst_sim_comp002_coord192"])
        and ((q8_rst_corr_c02 - clean_c02_rst_corr) <= vg["V2_max_rst_corruption_excess_over_clean_comp002"])
        and (ss_q8_corr <= ss_nar_corr + 1e-9)
    )

    m3_q8 = mod3_sum["discovery_regimes"]["qtok_8d_at_narrow_dose"]
    max_fake_unchal = max(m3_q8["fake_constant"]["unchallenged_rev_sim"]["mean"], m3_q8["fake_reflection"]["unchallenged_rev_sim"]["mean"])
    max_fake_surv_rst = max(m3_q8["fake_constant"]["comp002_v2_coord192_and_rst_survival"]["mean"], m3_q8["fake_reflection"]["comp002_v2_coord192_and_rst_survival"]["mean"])
    real_minus_max_fake = m3_q8["real_target"]["unchallenged_rev_sim"]["mean"] - max_fake_unchal
    v3_pass = (
        (max_fake_unchal < vg["V3_max_fake_unchallenged_discovery_rate"])
        and (max_fake_surv_rst < vg["V3_max_fake_comp002_and_rst_survival_rate"])
        and (real_minus_max_fake >= vg["V3_min_real_minus_max_fake_gap"])
    )

    g1_pass = (
        (contrasts["G1_unchal_qtok8_minus_narrow2d"]["paired_diff_mean"] >= ag["G1_min_qtok8_minus_narrow2d"])
        and (primary_p_holm["G1_unchal_qtok8_minus_narrow2d"] < ag["holm_alpha"])
        and (contrasts["G1_comp002_v2_coord_qtok8_minus_narrow2d"]["paired_diff_mean"] >= ag["G1_min_qtok8_minus_narrow2d"])
        and (primary_p_holm["G1_comp002_v2_coord_qtok8_minus_narrow2d"] < ag["holm_alpha"])
    )
    g2_pass = (
        (contrasts["G2_unchal_qtok8_minus_mean_rand8d_uncon"]["paired_diff_mean"] >= ag["G2_min_qtok8_minus_mean_rand8d_uncon"])
        and (primary_p_holm["G2_unchal_qtok8_minus_mean_rand8d_uncon"] < ag["holm_alpha"])
        and (contrasts["G2_comp002_v2_coord_qtok8_minus_mean_rand8d_uncon"]["paired_diff_mean"] >= ag["G2_min_qtok8_minus_mean_rand8d_uncon"])
        and (primary_p_holm["G2_comp002_v2_coord_qtok8_minus_mean_rand8d_uncon"] < ag["holm_alpha"])
        and (contrasts["G2_unchal_qtok8_minus_best_rand8d_uncon"]["paired_diff_mean"] > 0.0)
        and (contrasts["G2_comp002_v2_coord_qtok8_minus_best_rand8d_uncon"]["paired_diff_mean"] > 0.0)
        and (contrasts["G2_unchal_qtok8_minus_mean_rand8d_anch"]["paired_diff_mean"] > 0.0)
        and (contrasts["G2_comp002_v2_coord_qtok8_minus_mean_rand8d_anch"]["paired_diff_mean"] > 0.0)
    )
    all_gates_pass = bool(v1_pass and v2_pass and v3_pass and g1_pass and g2_pass)

    gates_summary = {
        "V1_clean_control_intact": {
            "passed": bool(v1_pass),
            "clean_base_rev_sim": clean_base_rev,
            "clean_comp002_v2_coord192_rev_sim": clean_c02_coord,
            "retention_coord192": v1_ret_coord,
            "retention_exh": v1_ret_exh,
        },
        "V2_reset_preservation_veto": {
            "passed": bool(v2_pass),
            "qtok8_unchal_rst_sim": q8_rst_unchal,
            "qtok8_unchal_rst_corr": q8_rst_corr_unchal,
            "qtok8_comp002_coord192_rst_sim": q8_rst_c02,
            "qtok8_comp002_coord192_rst_corr": q8_rst_corr_c02,
            "clean_comp002_coord192_rst_corr": clean_c02_rst_corr,
            "same_state_qtok8_rev_corr": ss_q8_corr,
            "same_state_narrow2d_rev_corr": ss_nar_corr,
        },
        "V3_equal_budget_fake_target_veto": {
            "passed": bool(v3_pass),
            "qtok8_nar_real_unchal": m3_q8["real_target"]["unchallenged_rev_sim"]["mean"],
            "qtok8_nar_fake_constant_unchal": m3_q8["fake_constant"]["unchallenged_rev_sim"]["mean"],
            "qtok8_nar_fake_reflection_unchal": m3_q8["fake_reflection"]["unchallenged_rev_sim"]["mean"],
            "max_fake_unchal": max_fake_unchal,
            "max_fake_comp002_and_rst_survival": max_fake_surv_rst,
            "real_minus_max_fake_unchal": real_minus_max_fake,
        },
        "G1_beats_narrow2d_matched_dose": {"passed": bool(g1_pass)},
        "G2_beats_random_8d_locations_matched_dose": {
            "passed": bool(g2_pass),
            "best_uncon_unchal_arm": best_uncon_unchal_name,
            "best_uncon_comp002_arm": best_uncon_c02_name,
        },
        "ALL_GATES_AND_VETOES_CLEARED": all_gates_pass,
        "decision": "ADVANCE_TO_CROSS_VISIT_TEST" if all_gates_pass else "RETIRE_UNTIED_QTOK8_DO_NOT_SPEND_CROSS_VISIT_COMPUTE",
    }

    analysis = {
        "schema": "BPD-UNTIED-QTOK8-01/analysis/v1",
        "registration_sha256": per_root_payload["registration_sha256"],
        "per_root_results_sha256": _sha256_file(out_dir / "per_root_results.json"),
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "n_fresh_roots": R,
        "device": torch.cuda.get_device_name(0),
        "clean_baseline": {
            "overall_acc": _mean_ci(clean_overall_acc, rng_b),
            "rev_sim": _mean_ci(clean_rev_sim_r, rng_b),
            "rst_sim": _mean_ci(clean_rst_sim_r, rng_b),
            "v1_pos_ctrl_rev_sim": _mean_ci(v1_pos_rates, rng_b),
            "v1_radius_mean": float(np.mean(v1_rad_r)),
            "v2_radius_mean": float(np.mean(v2_rad_r)),
        },
        "module_1_location_and_dose": mod1_sum,
        "module_2_complement_challenge": mod2_sum,
        "module_3_fake_target_veto": mod3_sum,
        "paired_contrasts": contrasts,
        "primary_family_p_two_sided_raw": primary_p_raw,
        "primary_family_p_two_sided_holm": primary_p_holm,
        "gates": gates_summary,
        "elapsed_seconds": round(time.perf_counter() - t_total, 3),
    }
    gpu_engine.write_json_lf(out_dir / "ANALYSIS.json", analysis)
    print(f"\n=== GATES & DECISION ({analysis['elapsed_seconds']}s) ===")
    print(json.dumps(gates_summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
