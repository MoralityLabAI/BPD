"""THETA-05 dual pilot on the 11 cached converged THETA-03 roots (zero base-model retraining).

Tests BOTH post-THETA-04 paths side by side:
  Part A — Support-size & clean-weight scaling (strictly disjoint from base_train, clean_query, repair_query):
    - `n_adapt = 64`   (original 20 `adapt_support` boards)
    - `n_adapt = 256`  (same 20 `adapt_support` boards, 4x masking diversity)
    - `n_adapt = 512`  (68 boards: 20 `adapt_support` + 48 `donor_fit`, zero overlap w/ base_train or query!)
    - `n_adapt = 1024` (same 68 boards, 2x more unique puzzles)
    - Sites: `inj_proj`, `attn_projs`, `all_core`
    - Doses: `0.03`, `0.10`, `0.20` (relative Frobenius ball projection, `lr=0.015`, 40 steps, bs=64)
    - Clean-weight check (`clean_weight=4.0`) at `n_adapt in {512, 1024}, dose=0.10`
    - Extra-step check (`n_steps=80`) at `n_adapt=1024, dose=0.10` for `attn_projs`, `all_core`
    - Also includes an isolated **rank-4 / `all_core` regularizer check**? No: keep dense clean first!
  Part B — Zero-edit test-time recurrence depth & label-free adaptive halting:
    - Fixed depth curve `r in {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32}` (exact repair/clean, CE, contraction)
    - Exact 4x4 Sudoku-validity + clue-consistency halting (100% label-free, zero parameters!) for `r_max in {8, 16, 24, 32}`
    - Probability-margin confidence halting (`min_cell_prob >= tau`, `tau in {0.90, 0.99}`) for `r_max=16`
  Part C — Composition check: do `n_adapt=1024` weight edits add cleanly with `r=8` / exact-validity halting (`r_max=16`)?
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import exact_verifier, paired_recovery_corruption
from research.bpd_foundations.theta02_functional.models import forward_with_override
from research.bpd_foundations.theta03_circuit_local.data_splits import (
    _all_4x4_sudoku_boards,
    _sample_unique_puzzles_from_boards,
)
from research.bpd_foundations.theta03_circuit_local.gpu_tournament import reconstruct_model_from_payload
from research.bpd_foundations.theta03_circuit_local.resource_supervisor import (
    DEFAULT_VRAMORAMA,
    ResourceSupervisor,
    atomic_write_json,
    configure_gpu_consumer_determinism,
    enforce_vram_budget,
    verify_and_load_torch,
    verify_vramorama_lease,
)

DEPTH_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32)
HALTING_CHECKPOINTS: tuple[int, ...] = (4, 6, 8, 12, 16, 24, 32)
SITES: tuple[str, ...] = ("inj_proj", "attn_projs", "all_core")
DOSES: tuple[float, ...] = (0.03, 0.10, 0.20)
ADAPT_SIZES: tuple[int, ...] = (64, 256, 512, 1024)


def _ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def _site_keys(model: torch.nn.Module) -> dict[str, list[str]]:
    return {
        "inj_proj": ["core.inj_proj.weight"],
        "attn_projs": ["core.qkv_proj.weight", "core.o_proj.weight"],
        "all_core": list(model.component_keys()["core"]),
    }


def _keys_of(x: torch.Tensor, y: torch.Tensor) -> set[bytes]:
    xn = x.detach().cpu().numpy().astype(np.int64)
    yn = y.detach().cpu().numpy().astype(np.int64)
    return {xn[i].tobytes() + yn[i].tobytes() for i in range(xn.shape[0])}


def _is_valid_sudoku4_and_clue_consistent(preds: torch.Tensor, x_clues: torch.Tensor) -> torch.Tensor:
    """Exact label-free 4x4 Sudoku constraint checker. `preds`: (B, 16) in 0..3; `x_clues`: (B, 16) 0=blank, 1..4=clue."""
    b = preds.shape[0]
    grid = preds.view(b, 4, 4)
    # Clue consistency: wherever x_clues > 0, pred == x_clues - 1
    given = x_clues > 0
    clue_ok = torch.all((~given) | (preds == (x_clues - 1)), dim=1)
    # Rows, cols, 2x2 boxes must contain all digits {0,1,2,3} (equivalently sorted == [0,1,2,3])
    target = torch.arange(4, device=preds.device).view(1, 1, 4)
    row_ok = torch.all(torch.sort(grid, dim=2).values == target, dim=(1, 2))
    col_ok = torch.all(torch.sort(grid, dim=1).values == target.view(1, 4, 1), dim=(1, 2))
    boxes = torch.stack([
        grid[:, 0:2, 0:2].reshape(b, 4),
        grid[:, 0:2, 2:4].reshape(b, 4),
        grid[:, 2:4, 0:2].reshape(b, 4),
        grid[:, 2:4, 2:4].reshape(b, 4),
    ], dim=1)
    box_ok = torch.all(torch.sort(boxes, dim=2).values == target, dim=(1, 2))
    return clue_ok & row_ok & col_ok & box_ok


def _build_expanded_support_pools(payload: dict[str, Any]) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]]:
    """Build strictly leak-free expanded pools using ONLY `adapt_support` (20) and `donor_fit` (48) boards."""
    all_boards = _all_4x4_sudoku_boards()
    bp = payload["board_partition"]
    b_train = set(bp["base_train"])
    b_donor = np.array(bp["donor_fit"], dtype=np.int64)
    b_adapt = np.array(bp["adapt_support"], dtype=np.int64)
    b_qcln = set(bp["clean_query"])
    b_qrep = set(bp["repair_query"])

    # Strict board-level disjointness check
    b68 = np.sort(np.concatenate([b_adapt, b_donor]))
    assert len(set(b68.tolist())) == 68
    assert set(b68.tolist()).isdisjoint(b_train)
    assert set(b68.tolist()).isdisjoint(b_qcln)
    assert set(b68.tolist()).isdisjoint(b_qrep)

    # Forbid ANY exact puzzle collision with query or base adapt
    x_ar0, y_ar0 = payload["x_adapt_rep"], payload["y_adapt_rep"]
    x_ac0, y_ac0 = payload["x_adapt_cln"], payload["y_adapt_cln"]
    forbidden = _keys_of(payload["x_query_rep"], payload["y_query_rep"]) | _keys_of(payload["x_query_cln"], payload["y_query_cln"])
    forbidden |= _keys_of(x_ar0, y_ar0) | _keys_of(x_ac0, y_ac0)

    rng = np.random.default_rng(int(payload["seed"]) + 50501)

    # 256: same 20 adapt_support boards (64 original + 192 new unique views)
    xr_192, yr_192, kr_192 = _sample_unique_puzzles_from_boards(all_boards, b_adapt, 192, 8, rng, forbidden)
    forbidden |= kr_192
    xc_192, yc_192, kc_192 = _sample_unique_puzzles_from_boards(all_boards, b_adapt, 192, 5, rng, forbidden)
    forbidden |= kc_192

    x_ar_256 = torch.cat([x_ar0, xr_192], dim=0)
    y_ar_256 = torch.cat([y_ar0, yr_192], dim=0)
    x_ac_256 = torch.cat([x_ac0, xc_192], dim=0)
    y_ac_256 = torch.cat([y_ac0, yc_192], dim=0)

    # 512: 68 boards (20 adapt_support + 48 donor_fit) — keep all 256 from adapt_support + 256 from donor_fit!
    xr_d256, yr_d256, kr_d256 = _sample_unique_puzzles_from_boards(all_boards, b_donor, 256, 8, rng, forbidden)
    forbidden |= kr_d256
    xc_d256, yc_d256, kc_d256 = _sample_unique_puzzles_from_boards(all_boards, b_donor, 256, 5, rng, forbidden)
    forbidden |= kc_d256

    x_ar_512 = torch.cat([x_ar_256, xr_d256], dim=0)
    y_ar_512 = torch.cat([y_ar_256, yr_d256], dim=0)
    x_ac_512 = torch.cat([x_ac_256, xc_d256], dim=0)
    y_ac_512 = torch.cat([y_ac_256, yc_d256], dim=0)

    # 1024: same 68 boards — +512 new unique puzzles drawn across b68
    xr_512b, yr_512b, kr_512b = _sample_unique_puzzles_from_boards(all_boards, b68, 512, 8, rng, forbidden)
    forbidden |= kr_512b
    xc_512b, yc_512b, kc_512b = _sample_unique_puzzles_from_boards(all_boards, b68, 512, 5, rng, forbidden)
    forbidden |= kc_512b

    x_ar_1024 = torch.cat([x_ar_512, xr_512b], dim=0)
    y_ar_1024 = torch.cat([y_ar_512, yr_512b], dim=0)
    x_ac_1024 = torch.cat([x_ac_512, xc_512b], dim=0)
    y_ac_1024 = torch.cat([y_ac_512, yc_512b], dim=0)

    # Double-check zero puzzle overlap with queries
    q_keys = _keys_of(payload["x_query_rep"], payload["y_query_rep"]) | _keys_of(payload["x_query_cln"], payload["y_query_cln"])
    assert (_keys_of(x_ar_1024, y_ar_1024) | _keys_of(x_ac_1024, y_ac_1024)).isdisjoint(q_keys)

    return {
        64: (x_ar0, y_ar0, x_ac0, y_ac0, {"n_boards": 20, "source": "adapt_support_orig"}),
        256: (x_ar_256, y_ar_256, x_ac_256, y_ac_256, {"n_boards": 20, "source": "adapt_support_4x_views"}),
        512: (x_ar_512, y_ar_512, x_ac_512, y_ac_512, {"n_boards": 68, "source": "adapt20_plus_donor48"}),
        1024: (x_ar_1024, y_ar_1024, x_ac_1024, y_ac_1024, {"n_boards": 68, "source": "adapt20_plus_donor48_2x"}),
    }


def _eval_depth_and_halting(
    model: torch.nn.Module,
    override: dict[str, torch.Tensor] | None,
    x_qr: torch.Tensor,
    y_qr: torch.Tensor,
    x_qc: torch.Tensor,
    y_qc: torch.Tensor,
    base_qr_ok4: torch.Tensor,
    base_qc_ok4: torch.Tensor,
    max_r: int = 32,
) -> dict[str, Any]:
    ov = override or {}
    with torch.no_grad():
        _, st_r, lgs_r = forward_with_override(model, ov, x_qr, steps=max_r, return_trajectory=True)
        _, st_c, lgs_c = forward_with_override(model, ov, x_qc, steps=max_r, return_trajectory=True)

        first_dr = float((st_r[1] - st_r[0]).norm().clamp_min(1e-12).item())
        depth_curve: dict[str, dict[str, float]] = {}
        for r in DEPTH_GRID:
            if r > max_r:
                continue
            lg_r, lg_c = lgs_r[r - 1], lgs_c[r - 1]
            ok_r = exact_verifier(lg_r, y_qr, "all_cells")
            ok_c = exact_verifier(lg_c, y_qc, "all_cells")
            pr = paired_recovery_corruption(base_qr_ok4, ok_r)
            pc = paired_recovery_corruption(base_qc_ok4, ok_c)
            step_dr = float((st_r[r] - st_r[r - 1]).norm().item())
            depth_curve[str(r)] = {
                "rep_exact": round(pr["after_acc"], 6),
                "rep_delta_pp": round(100.0 * pr["delta_acc"], 4),
                "rep_ce": round(float(_ce(lg_r, y_qr).item()), 6),
                "cln_exact": round(pc["after_acc"], 6),
                "cln_gross_corr_pp": round(100.0 * pc["corruption_rate"], 4),
                "cln_ce": round(float(_ce(lg_c, y_qc).item()), 6),
                "contraction_ratio": round(step_dr / first_dr, 6),
            }

        def _run_halting(lgs: list[torch.Tensor], x_in: torch.Tensor, y_in: torch.Tensor, base_ok: torch.Tensor,
                         r_max: int, mode: str, tau: float = 0.0) -> dict[str, Any]:
            cps = [r for r in HALTING_CHECKPOINTS if r <= r_max]
            if r_max not in cps:
                cps.append(r_max)
            b = x_in.shape[0]
            halted = torch.zeros(b, dtype=torch.bool, device=x_in.device)
            chosen_step = torch.full((b,), r_max, dtype=torch.long, device=x_in.device)
            final_lg = lgs[r_max - 1].clone()
            for r in cps:
                lg = lgs[r - 1]
                if mode == "sudoku_valid":
                    stop_now = _is_valid_sudoku4_and_clue_consistent(lg.argmax(dim=-1), x_in)
                else:
                    min_p = torch.softmax(lg, dim=-1).max(dim=-1).values.min(dim=-1).values
                    stop_now = min_p >= tau
                newly = (~halted) & (stop_now | (r == r_max))
                if newly.any():
                    final_lg[newly] = lg[newly]
                    chosen_step[newly] = r
                    halted |= newly
            ok = exact_verifier(final_lg, y_in, "all_cells")
            p = paired_recovery_corruption(base_ok, ok)
            return {
                "mean_steps": round(float(chosen_step.float().mean().item()), 3),
                "frac_halted_valid_or_conf": round(float((chosen_step < r_max).float().mean().item()), 4),
                "exact": round(p["after_acc"], 6),
                "delta_pp": round(100.0 * p["delta_acc"], 4),
                "gross_corr_pp": round(100.0 * p["corruption_rate"], 4),
                "ce": round(float(_ce(final_lg, y_in).item()), 6),
            }

        halting: dict[str, Any] = {}
        for rm in (8, 16, 24, 32):
            if rm > max_r:
                continue
            hr = _run_halting(lgs_r, x_qr, y_qr, base_qr_ok4, rm, "sudoku_valid")
            hc = _run_halting(lgs_c, x_qc, y_qc, base_qc_ok4, rm, "sudoku_valid")
            halting[f"sudoku_valid_rmax{rm}"] = {"repair": hr, "clean": hc}
        for tau in (0.90, 0.99):
            hr = _run_halting(lgs_r, x_qr, y_qr, base_qr_ok4, 16, "prob_conf", tau=tau)
            hc = _run_halting(lgs_c, x_qc, y_qc, base_qc_ok4, 16, "prob_conf", tau=tau)
            halting[f"prob_tau{int(tau*100)}_rmax16"] = {"repair": hr, "clean": hc}

    return {"depth_curve": depth_curve, "halting": halting}


def _adapt_minibatch(
    model: torch.nn.Module,
    keys: list[str],
    x_ar: torch.Tensor,
    y_ar: torch.Tensor,
    x_ac: torch.Tensor,
    y_ac: torch.Tensor,
    rel_dose: float,
    n_steps: int,
    lr: float,
    clean_weight: float,
    seed: int,
    batch_size: int = 64,
) -> tuple[dict[str, torch.Tensor], float]:
    w0 = {k: model.state_dict()[k].detach().float().clone() for k in keys}
    g_norm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in w0.values()))
    max_abs = rel_dose * g_norm
    dws = {k: torch.zeros_like(w0[k], requires_grad=True) for k in keys}
    opt = torch.optim.AdamW(list(dws.values()), lr=lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_r, n_c = x_ar.shape[0], x_ac.shape[0]

    for _ in range(n_steps):
        if n_r == batch_size:
            ir = torch.arange(n_r, device=x_ar.device)
        else:
            ir = torch.randint(0, n_r, (batch_size,), generator=gen).to(x_ar.device)
        if n_c == batch_size:
            ic = torch.arange(n_c, device=x_ac.device)
        else:
            ic = torch.randint(0, n_c, (batch_size,), generator=gen).to(x_ac.device)
        opt.zero_grad(set_to_none=True)
        ov = {k: w0[k] + dws[k] for k in keys}
        loss = _ce(forward_with_override(model, ov, x_ar[ir], steps=4), y_ar[ir]) + clean_weight * _ce(
            forward_with_override(model, ov, x_ac[ic], steps=4), y_ac[ic]
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            norm = math.sqrt(sum(float(v.detach().pow(2).sum().item()) for v in dws.values()))
            if norm > max_abs and norm > 1e-12:
                sc = max_abs / norm
                for v in dws.values():
                    v.mul_(sc)

    with torch.no_grad():
        ov_final = {k: w0[k] + dws[k].detach() for k in keys}
        actual_rel = math.sqrt(sum(float((ov_final[k] - w0[k]).pow(2).sum().item()) for k in keys)) / max(g_norm, 1e-12)
    return ov_final, actual_rel


def _discover_cached_roots(staging_dir: Path) -> list[tuple[str, Path, str]]:
    found: list[tuple[str, Path, str]] = []
    for cohort_dir, label in ((staging_dir / "frontier_stage", "frontier"), (staging_dir / "dev_stage", "dev")):
        if not cohort_dir.is_dir():
            continue
        for mp in sorted(cohort_dir.glob("*.manifest.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            p = Path(m["payload_path"])
            if p.is_file():
                found.append((label, p, str(m["payload_sha256"])))
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--lr", type=float, default=0.015)
    args = p.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_gpu_consumer_determinism(cpu_threads=2)

    supervisor = ResourceSupervisor(
        log_path=args.out_dir / "theta05_telemetry.jsonl",
        soft_temp_c=79.0,
        resume_temp_c=74.0,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
    )
    supervisor.check_gpu("theta05_start", allow_cooldown=False)

    lease_info = None
    if args.device == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        enforce_vram_budget(max_vram_gib=3.2)
    device = torch.device(args.device)

    cached = _discover_cached_roots(args.staging_dir)
    if not cached:
        raise RuntimeError(f"No cached roots under {args.staging_dir}")

    partial_path = args.out_dir / "theta05_partial.json"
    if partial_path.is_file():
        pd = json.loads(partial_path.read_text(encoding="utf-8"))
        support_rows = list(pd["support_rows"])
        depth_rows = list(pd["depth_rows"])
        combo_rows = list(pd["combo_rows"])
        root_meta = list(pd["root_meta"])
    else:
        support_rows, depth_rows, combo_rows, root_meta = [], [], [], []
    done_ids = {r["root_id"] for r in root_meta}

    for cohort, pt_path, expected_sha in cached:
        payload = verify_and_load_torch(pt_path, expected_sha)
        rid = str(payload["root_id"])
        if rid in done_ids:
            del payload
            continue
        seed = int(payload["seed"])
        supervisor.check_gpu(f"theta05_{cohort}_{rid[-4:]}_start", duty_sleep_s=0.3)

        model = reconstruct_model_from_payload(payload, device)
        sites = _site_keys(model)
        x_qr, y_qr = payload["x_query_rep"].to(device), payload["y_query_rep"].to(device)
        x_qc, y_qc = payload["x_query_cln"].to(device), payload["y_query_cln"].to(device)

        with torch.no_grad():
            base_qr_ok4 = exact_verifier(model(x_qr, steps=4), y_qr, "all_cells")
            base_qc_ok4 = exact_verifier(model(x_qc, steps=4), y_qc, "all_cells")

        # Part B: Zero-edit depth curve & label-free exact-validity halting
        dh = _eval_depth_and_halting(model, None, x_qr, y_qr, x_qc, y_qc, base_qr_ok4, base_qc_ok4, max_r=32)
        depth_rows.append({"root_id": rid, "cohort": cohort, **dh})

        # Part A: Build strictly leak-free expanded support pools (20 adapt_support + 48 donor_fit boards ONLY)
        pools = _build_expanded_support_pools(payload)
        pools_dev = {
            sz: (xr.to(device), yr.to(device), xc.to(device), yc.to(device), meta)
            for sz, (xr, yr, xc, yc, meta) in pools.items()
        }

        r_sup: list[dict[str, Any]] = []
        r_com: list[dict[str, Any]] = []
        for site in SITES:
            keys = sites[site]
            for sz in ADAPT_SIZES:
                x_ar, y_ar, x_ac, y_ac, pmeta = pools_dev[sz]
                for dose in DOSES:
                    ov, rel = _adapt_minibatch(
                        model, keys, x_ar, y_ar, x_ac, y_ac, dose, n_steps=40, lr=args.lr, clean_weight=1.0, seed=seed + sz
                    )
                    with torch.no_grad():
                        qr_lg = forward_with_override(model, ov, x_qr, steps=4)
                        qc_lg = forward_with_override(model, ov, x_qc, steps=4)
                        ar_lg = forward_with_override(model, ov, x_ar[:128], steps=4)
                        base_ar = exact_verifier(model(x_ar[:128], steps=4), y_ar[:128], "all_cells")
                        fp = paired_recovery_corruption(base_ar, exact_verifier(ar_lg, y_ar[:128], "all_cells"))
                        qp = paired_recovery_corruption(base_qr_ok4, exact_verifier(qr_lg, y_qr, "all_cells"))
                        cp = paired_recovery_corruption(base_qc_ok4, exact_verifier(qc_lg, y_qc, "all_cells"))
                    r_sup.append({
                        "root_id": rid, "cohort": cohort, "site": site, "n_adapt": sz,
                        "n_boards": pmeta["n_boards"], "dose": dose, "n_steps": 40, "clean_weight": 1.0,
                        "actual_rel_dose": round(rel, 5),
                        "fit_rep_delta_pp": round(100.0 * fp["delta_acc"], 4),
                        "query_rep_exact": round(qp["after_acc"], 6),
                        "query_rep_delta_pp": round(100.0 * qp["delta_acc"], 4),
                        "query_cln_gross_corr_pp": round(100.0 * cp["corruption_rate"], 4),
                        "query_cln_delta_pp": round(100.0 * cp["delta_acc"], 4),
                        "clean_safe_5pp": bool(100.0 * cp["corruption_rate"] <= 5.0),
                    })
                    # Part C: composition check on n_adapt=1024, dose=0.10, attn_projs & all_core
                    if sz == 1024 and dose == 0.10 and site in ("attn_projs", "all_core"):
                        dh_c = _eval_depth_and_halting(model, ov, x_qr, y_qr, x_qc, y_qc, base_qr_ok4, base_qc_ok4, max_r=16)
                        r_com.append({"root_id": rid, "cohort": cohort, "site": site, "n_adapt": 1024, "dose": 0.10, **dh_c})

                # Clean-weight=4.0 control at 512, 1024 (dose=0.10) + 80-step check at 1024 (dose=0.10)
                if sz in (512, 1024):
                    ov4, rel4 = _adapt_minibatch(
                        model, keys, x_ar, y_ar, x_ac, y_ac, 0.10, n_steps=40, lr=args.lr, clean_weight=4.0, seed=seed + sz
                    )
                    with torch.no_grad():
                        qr_lg = forward_with_override(model, ov4, x_qr, steps=4)
                        qc_lg = forward_with_override(model, ov4, x_qc, steps=4)
                        qp = paired_recovery_corruption(base_qr_ok4, exact_verifier(qr_lg, y_qr, "all_cells"))
                        cp = paired_recovery_corruption(base_qc_ok4, exact_verifier(qc_lg, y_qc, "all_cells"))
                    r_sup.append({
                        "root_id": rid, "cohort": cohort, "site": site, "n_adapt": sz,
                        "n_boards": pmeta["n_boards"], "dose": 0.10, "n_steps": 40, "clean_weight": 4.0,
                        "actual_rel_dose": round(rel4, 5), "fit_rep_delta_pp": None,
                        "query_rep_exact": round(qp["after_acc"], 6),
                        "query_rep_delta_pp": round(100.0 * qp["delta_acc"], 4),
                        "query_cln_gross_corr_pp": round(100.0 * cp["corruption_rate"], 4),
                        "query_cln_delta_pp": round(100.0 * cp["delta_acc"], 4),
                        "clean_safe_5pp": bool(100.0 * cp["corruption_rate"] <= 5.0),
                    })
                if sz == 1024 and site in ("attn_projs", "all_core"):
                    ov80, rel80 = _adapt_minibatch(
                        model, keys, x_ar, y_ar, x_ac, y_ac, 0.10, n_steps=80, lr=args.lr, clean_weight=1.0, seed=seed + sz
                    )
                    with torch.no_grad():
                        qr_lg = forward_with_override(model, ov80, x_qr, steps=4)
                        qc_lg = forward_with_override(model, ov80, x_qc, steps=4)
                        qp = paired_recovery_corruption(base_qr_ok4, exact_verifier(qr_lg, y_qr, "all_cells"))
                        cp = paired_recovery_corruption(base_qc_ok4, exact_verifier(qc_lg, y_qc, "all_cells"))
                    r_sup.append({
                        "root_id": rid, "cohort": cohort, "site": site, "n_adapt": sz,
                        "n_boards": pmeta["n_boards"], "dose": 0.10, "n_steps": 80, "clean_weight": 1.0,
                        "actual_rel_dose": round(rel80, 5), "fit_rep_delta_pp": None,
                        "query_rep_exact": round(qp["after_acc"], 6),
                        "query_rep_delta_pp": round(100.0 * qp["delta_acc"], 4),
                        "query_cln_gross_corr_pp": round(100.0 * cp["corruption_rate"], 4),
                        "query_cln_delta_pp": round(100.0 * cp["delta_acc"], 4),
                        "clean_safe_5pp": bool(100.0 * cp["corruption_rate"] <= 5.0),
                    })
            supervisor.check_gpu(f"theta05_{cohort}_{rid[-4:]}_{site}", duty_sleep_s=0.2)

        support_rows.extend(r_sup)
        combo_rows.extend(r_com)
        root_meta.append({
            "root_id": rid, "cohort": cohort,
            "base_query_rep_exact": round(float(base_qr_ok4.float().mean().item()), 6),
            "base_query_cln_exact": round(float(base_qc_ok4.float().mean().item()), 6),
        })
        done_ids.add(rid)
        atomic_write_json(partial_path, {
            "root_meta": root_meta, "support_rows": support_rows, "depth_rows": depth_rows, "combo_rows": combo_rows,
        })
        print(f"COMPLETED {len(done_ids)}/{len(cached)} {cohort}:{rid[-4:]} base_rep={root_meta[-1]['base_query_rep_exact']:.4f} temp={supervisor.samples[-1].get('temp_c')}", flush=True)
        del payload, model, pools, pools_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate Part A
    keys_a = sorted({(r["site"], r["n_adapt"], r["dose"], r["n_steps"], r["clean_weight"]) for r in support_rows})
    summary_a = []
    for site, sz, dose, ns, cw in keys_a:
        sub = [r for r in support_rows if (r["site"], r["n_adapt"], r["dose"], r["n_steps"], r["clean_weight"]) == (site, sz, dose, ns, cw)]
        fit_vals = [r["fit_rep_delta_pp"] for r in sub if r["fit_rep_delta_pp"] is not None]
        summary_a.append({
            "site": site, "n_adapt": sz, "n_boards": sub[0]["n_boards"], "dose": dose, "n_steps": ns, "clean_weight": cw,
            "n_roots": len(sub),
            "mean_fit_rep_delta_pp": round(float(np.mean(fit_vals)), 3) if fit_vals else None,
            "mean_query_rep_delta_pp": round(float(np.mean([r["query_rep_delta_pp"] for r in sub])), 3),
            "median_query_rep_delta_pp": round(float(np.median([r["query_rep_delta_pp"] for r in sub])), 3),
            "mean_query_cln_gross_corr_pp": round(float(np.mean([r["query_cln_gross_corr_pp"] for r in sub])), 3),
            "mean_query_cln_delta_pp": round(float(np.mean([r["query_cln_delta_pp"] for r in sub])), 3),
            "n_safe_5pp": sum(1 for r in sub if r["clean_safe_5pp"]),
            "n_ge10_safe": sum(1 for r in sub if r["clean_safe_5pp"] and r["query_rep_delta_pp"] >= 10.0),
        })

    # Aggregate Part B
    depth_summary = {
        str(r): {
            k: round(float(np.mean([row["depth_curve"][str(r)][k] for row in depth_rows])), 5)
            for k in depth_rows[0]["depth_curve"][str(r)].keys()
        }
        for r in DEPTH_GRID
    }
    halting_summary = {
        hk: {
            side: {
                m: round(float(np.mean([row["halting"][hk][side][m] for row in depth_rows])), 4)
                for m in depth_rows[0]["halting"][hk][side].keys()
            }
            for side in ("repair", "clean")
        }
        for hk in depth_rows[0]["halting"].keys()
    }

    # Aggregate Part C
    combo_summary = {}
    for site in ("attn_projs", "all_core"):
        sub = [r for r in combo_rows if r["site"] == site]
        combo_summary[site] = {
            "r4": {m: round(float(np.mean([r["depth_curve"]["4"][m] for r in sub])), 4) for m in ("rep_delta_pp", "cln_gross_corr_pp", "rep_exact")},
            "r8": {m: round(float(np.mean([r["depth_curve"]["8"][m] for r in sub])), 4) for m in ("rep_delta_pp", "cln_gross_corr_pp", "rep_exact")},
            "r16": {m: round(float(np.mean([r["depth_curve"]["16"][m] for r in sub])), 4) for m in ("rep_delta_pp", "cln_gross_corr_pp", "rep_exact")},
            "sudoku_valid_rmax16": {
                side: {m: round(float(np.mean([r["halting"]["sudoku_valid_rmax16"][side][m] for r in sub])), 4) for m in ("mean_steps", "delta_pp", "gross_corr_pp", "exact")}
                for side in ("repair", "clean")
            },
        }

    safe_a = [x for x in summary_a if x["mean_query_cln_gross_corr_pp"] <= 5.0]
    best_a = max(safe_a, key=lambda x: x["mean_query_rep_delta_pp"]) if safe_a else None

    receipt = {
        "schema": "BPD-THETA-05/support-scaling-and-depth-pilot/v1",
        "diagnostic_only": True,
        "sealed_cohorts_touched": False,
        "confirmation_authorized": False,
        "parent_theta04_commit": "daffc1702d96bf11e88f56115c411ec56e1b6744",
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "n_roots": len(root_meta),
        "best_clean_safe_part_a": best_a,
        "part_a_clears_10pp_clean_safe": bool(best_a and best_a["mean_query_rep_delta_pp"] >= 10.0),
        "part_a_support_scaling_summary": summary_a,
        "part_b_depth_curve_summary": depth_summary,
        "part_b_adaptive_halting_summary": halting_summary,
        "part_c_composition_summary": combo_summary,
        "root_meta": root_meta,
        "telemetry_summary": supervisor.summary(),
        "support_rows": support_rows,
        "depth_rows": depth_rows,
        "combo_rows": combo_rows,
    }
    out_path = args.out_dir / "theta05_pilot_receipt.json"
    sha = atomic_write_json(out_path, receipt)
    print(json.dumps({
        "status": "OK",
        "receipt": str(out_path),
        "sha256": sha,
        "elapsed_s": receipt["elapsed_seconds"],
        "best_clean_safe_part_a": best_a,
        "part_a_clears_10pp_clean_safe": receipt["part_a_clears_10pp_clean_safe"],
        "part_b_depth_highlights": {k: depth_summary[k] for k in ("4", "6", "8", "12", "16", "32")},
        "part_b_halting_highlights": {k: halting_summary[k] for k in ("sudoku_valid_rmax8", "sudoku_valid_rmax16", "sudoku_valid_rmax32", "prob_tau90_rmax16", "prob_tau99_rmax16")},
        "part_c_composition_summary": combo_summary,
        "telemetry": supervisor.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
