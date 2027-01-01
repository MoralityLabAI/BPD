#!/usr/bin/env python3
"""BD-EXIT-01 Multi-Visit LSA-Typed Trajectory & Matched Local JVP Extractor.

Extracts exact per-decision-point features, hidden states (for strictly train-only tuned-lens
margin baseline), live LSA-typed early-exit predictions/margins (preserving P4->A4->B4->M4->C8!),
and matched local JVP transport residuals + Astra 04-07 transverse/readout flux probes on frozen
trained checkpoints `30m_q1_ord` and `30m_q2_ord`.

LSA-Typed Online-Causal Decision Ladders (all decision points sit directly on the single 44v trunk!):
  - `30m_q1_ord` (6 depths, 5 sequential loop-break decisions):
      d=0 (v=7,  A4_1): exit -> B4 M4 C8 (24v, saves 20v)
      d=1 (v=11, A4_2): exit -> B4 M4 C8 (28v, saves 16v)
      d=2 (v=15, A4_3): exit -> B4 M4 C8 (32v, saves 12v)
      d=3 (v=23, B4_1): exit -> M4 C8    (36v, saves 8v)
      d=4 (v=31, M4_1): exit -> C8       (40v, saves 4v)
      d=5 (v=35, M4_2): full -> C8       (44v, saves 0v)
  - `30m_q2_ord` (4 depths, 3 sequential loop-break decisions):
      d=0 (v=7,  A4_1_c1): exit -> B4 M4 C8 (24v, saves 20v)
      d=1 (v=19, M4_1_c1): exit -> C8       (28v, saves 16v)
      d=2 (v=23, A4_1_c2): exit -> B4 M4 C8 (40v, saves 4v)
      d=3 (v=35, M4_2_c2): full -> C8       (44v, saves 0v)

Supports `--splits train,cal,dev` separately from `--splits confirm` so `confirm` is NEVER
extracted before `PREREGISTRATION.json` is locked!
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DELI_DIR = REPO_ROOT / "research" / "deli-overlay-01"
for _p in (HERE, DELI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deli_overlay.resources import enforce_zero_gpu_env  # noqa: E402
from runner import CODA_PHYS, STAGE_LABEL_BY_PHYS, TOTAL_VISITS, TrainedGimmeBF16Runner  # noqa: E402
from tasks import generate_bd_exit_cohorts  # noqa: E402

B4_PHYS = (8, 9, 10, 11)
M4_PHYS = (12, 13, 14, 15)

# Exact mapping from arm -> list of (decision_visit, tail_phys_tuple, total_visits, stage_tag)
ARM_LADDERS: dict[str, list[dict[str, Any]]] = {
    "30m_q1_ord": [
        {"step": 0, "name": "D0_24v", "visit": 7,  "tail": B4_PHYS + M4_PHYS + CODA_PHYS, "total_visits": 24, "gross_saved": 20, "stage_tag": "A4_1"},
        {"step": 1, "name": "D1_28v", "visit": 11, "tail": B4_PHYS + M4_PHYS + CODA_PHYS, "total_visits": 28, "gross_saved": 16, "stage_tag": "A4_2"},
        {"step": 2, "name": "D2_32v", "visit": 15, "tail": B4_PHYS + M4_PHYS + CODA_PHYS, "total_visits": 32, "gross_saved": 12, "stage_tag": "A4_3"},
        {"step": 3, "name": "D3_36v", "visit": 23, "tail": M4_PHYS + CODA_PHYS,           "total_visits": 36, "gross_saved": 8,  "stage_tag": "B4_1"},
        {"step": 4, "name": "D4_40v", "visit": 31, "tail": CODA_PHYS,                     "total_visits": 40, "gross_saved": 4,  "stage_tag": "M4_1"},
        {"step": 5, "name": "D5_44v", "visit": 35, "tail": CODA_PHYS,                     "total_visits": 44, "gross_saved": 0,  "stage_tag": "M4_2"},
    ],
    "30m_q2_ord": [
        {"step": 0, "name": "D0_24v", "visit": 7,  "tail": B4_PHYS + M4_PHYS + CODA_PHYS, "total_visits": 24, "gross_saved": 20, "stage_tag": "A4_1_c1"},
        {"step": 1, "name": "D1_28v", "visit": 19, "tail": CODA_PHYS,                     "total_visits": 28, "gross_saved": 16, "stage_tag": "M4_1_c1"},
        {"step": 2, "name": "D2_40v", "visit": 23, "tail": B4_PHYS + M4_PHYS + CODA_PHYS, "total_visits": 40, "gross_saved": 4,  "stage_tag": "A4_1_c2"},
        {"step": 3, "name": "D3_44v", "visit": 35, "tail": CODA_PHYS,                     "total_visits": 44, "gross_saved": 0,  "stage_tag": "M4_2_c2"},
    ],
}

FEATURE_NAMES: tuple[str, ...] = (
    # Exit geometry / loop schedule (2)
    "step_idx",
    "stage_is_same_phys_repeat",
    # State displacement across preceding 4-layer stage (5)
    "disp_abs",
    "disp_rel",
    "disp_cos",
    "disp_accel",
    "disp_same_stage_rel",
    # Cheap pre-Coda raw logit-lens margins (5)
    "abs_margin_lens",
    "entropy_lens",
    "margin_delta_lens",
    "margin_sign_flip_lens",
    "margin_sign_streak_lens",
    # Trajectory energy (4)
    "energy_state",
    "energy_kinetic",
    "energy_cum_tortuosity",
    "energy_log_flux",
    # Matched local JVP transport residual & Astra 04-07 fixed-flux probes (6)
    "jvp_transport_resid",
    "jvp_tangent_gain",
    "jvp_tangent_cos",
    "jvp_ortho_flux",
    "jvp_ortho_gain",
    "jvp_readout_flux",
)


def _binary_entropy_from_margin(m: float) -> float:
    x = max(-40.0, min(40.0, float(m)))
    p = 1.0 / (1.0 + math.exp(-x))
    p = max(1e-12, min(1.0 - 1e-12, p))
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def _make_ortho_unit(base_vec: torch.Tensor, *avoid: torch.Tensor) -> torch.Tensor:
    v = base_vec.float().clone()
    for av in avoid:
        n2 = float(torch.dot(av, av).item())
        if n2 > 1e-12:
            v = v - (torch.dot(v, av) / n2) * av
    for av in avoid:
        n2 = float(torch.dot(av, av).item())
        if n2 > 1e-12:
            v = v - (torch.dot(v, av) / n2) * av
    nv = float(v.norm().item())
    if nv < 1e-12:
        v = torch.zeros_like(base_vec, dtype=torch.float32)
        v[0] = 1.0
        return v
    return v / nv


def extract_for_arm(
    arm_name: str,
    model_dir: Path,
    tok_dir: Path,
    splits: list[str],
    cache_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    if device == "cpu":
        enforce_zero_gpu_env()
        torch.set_num_threads(1)

    if "confirm" in splits:
        prereg_p = HERE / "PREREGISTRATION.json"
        if not prereg_p.is_file():
            raise RuntimeError("REFUSING to extract `confirm` before PREREGISTRATION.json is locked!")

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    act_ids = tok.encode(" ACTIVE", add_special_tokens=False)
    void_ids = tok.encode(" VOID", add_special_tokens=False)
    assert len(act_ids) == 1 and len(void_ids) == 1
    cand = (int(act_ids[0]), int(void_ids[0]))

    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    runner = TrainedGimmeBF16Runner(arm_name, model_dir, device=device)
    contrast_dir = runner.candidate_contrast_dir(cand)
    H = runner.hidden_size
    ladder = ARM_LADDERS[arm_name]
    n_steps = len(ladder)
    decision_visit_to_step = {d["visit"]: d["step"] for d in ladder}

    # Fixed deterministic stage-seeded transverse probe vectors (zero prompt/label dependence!)
    stage_ortho_seeds: list[torch.Tensor] = []
    for k in range(8):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(2027809000 + k * 97)
        stage_ortho_seeds.append(torch.randn(H, generator=gen, dtype=torch.float32).to(runner.device))

    cohorts = generate_bd_exit_cohorts()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_summary: dict[str, Any] = {
        "schema": "bd-exit-01-extraction-receipt-v2",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm_name,
        "weights_sha256_before": runner.weights_sha256,
        "device": device,
        "feature_names": list(FEATURE_NAMES),
        "ladder": [
            {"step": d["step"], "name": d["name"], "visit": d["visit"], "total_visits": d["total_visits"], "gross_saved": d["gross_saved"], "stage_tag": d["stage_tag"]}
            for d in ladder
        ],
        "total_visits": TOTAL_VISITS,
        "token_ids": {"ACTIVE": cand[0], "VOID": cand[1]},
        "splits": {},
    }

    max_cache_parity_err = 0.0
    max_full_identity_err = 0.0

    for sp_name in splits:
        t_sp = time.perf_counter()
        roots = cohorts["splits"][sp_name]
        n_plays = len(roots) * 2
        n_feat = len(FEATURE_NAMES)

        feats = np.zeros((n_plays, n_steps, n_feat), dtype=np.float32)
        h_last_dec = np.zeros((n_plays, n_steps, H), dtype=np.float32)
        margin_exit = np.zeros((n_plays, n_steps), dtype=np.float32)
        margin_lens = np.zeros((n_plays, n_steps), dtype=np.float32)
        pred_exit = np.zeros((n_plays, n_steps), dtype=np.int8)
        pred_lens = np.zeros((n_plays, n_steps), dtype=np.int8)
        gt_label = np.zeros((n_plays,), dtype=np.int8)
        seq_len_arr = np.zeros((n_plays,), dtype=np.int32)
        play_meta: list[dict[str, Any]] = []

        p_idx = 0
        for r_i, root in enumerate(roots):
            for pk in ("orig", "cf"):
                play = root["plays"][pk]
                gt = int(play["gt_label"])
                ids = tok(play["prompt"], return_tensors="pt", add_special_tokens=True)["input_ids"].to(runner.device)
                S = int(ids.shape[1])
                cos, sin = runner.rope(S)

                with torch.inference_mode():
                    h_emb = runner.embed(ids)
                    h_emb_last = h_emb[0, -1].clone()
                    h = h_emb
                    for v_idx in range(4):
                        h, _ = runner.run_physical_block(h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=False)

                    h_prelude_last = h[0, -1].clone()
                    prev_delta = h_prelude_last - h_emb_last
                    prev_disp_rel = float(prev_delta.norm().item() / (float(h_emb_last.norm().item()) + 1e-8))
                    cum_path_len = 0.0
                    prev_stage_label: str | None = None
                    last_state_by_stage: dict[str, torch.Tensor] = {}
                    prev_ml = 0.0
                    prev_sign = 0
                    sign_streak = 0

                    # Walk all 8 core 4-layer stages (k = 0..7, ending at v_end = 7 + 4k)
                    for k in range(8):
                        v_end = 7 + 4 * k
                        is_dec = v_end in decision_visit_to_step
                        h_in_last_1d = h[0, -1].clone()
                        h_in_last_3d = h[:, -1:, :].clone()
                        stage_caches = []
                        stage_phys_first = runner.physical_order[4 + 4 * k]
                        stage_label = STAGE_LABEL_BY_PHYS[stage_phys_first]

                        for offset in range(4):
                            v_idx = 4 + 4 * k + offset
                            h, c = runner.run_physical_block(
                                h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=is_dec
                            )
                            if is_dec and c is not None:
                                stage_caches.append(c)

                        h_out_last_1d = h[0, -1].clone()
                        delta_k = h_out_last_1d - h_in_last_1d
                        h_in_norm = float(h_in_last_1d.norm().item())
                        h_out_norm = float(h_out_last_1d.norm().item())
                        disp_abs = float(delta_k.norm().item())
                        disp_rel = disp_abs / (h_in_norm + 1e-8)
                        disp_cos = _cos_sim(h_out_last_1d, h_in_last_1d)
                        disp_accel = 1.0 if k == 0 else (disp_rel / (prev_disp_rel + 1e-6))

                        if stage_label in last_state_by_stage:
                            hs = last_state_by_stage[stage_label]
                            disp_same_stage_rel = float((h_out_last_1d - hs).norm().item() / (float(hs.norm().item()) + 1e-8))
                        else:
                            disp_same_stage_rel = disp_rel

                        cum_path_len += disp_abs
                        chord_from_prelude = float((h_out_last_1d - h_prelude_last).norm().item())
                        energy_state = 0.5 * (h_out_norm ** 2) / H
                        energy_kinetic = 0.5 * (disp_abs ** 2) / H
                        energy_cum_tort = cum_path_len / (chord_from_prelude + 1e-8)
                        energy_log_flux = math.log((h_out_norm + 1e-8) / (h_in_norm + 1e-8))

                        ml, _, _ = runner.readout_candidate_margins(h_out_last_1d, cand)
                        cur_sign = 1 if ml > 0.0 else -1
                        if k == 0:
                            margin_delta = abs(ml)
                            margin_sign_flip = 0.0
                            sign_streak = 1
                        else:
                            margin_delta = abs(ml - prev_ml)
                            margin_sign_flip = 1.0 if (cur_sign != prev_sign) else 0.0
                            sign_streak = 1 if (cur_sign != prev_sign) else (sign_streak + 1)

                        if is_dec:
                            step_i = decision_visit_to_step[v_end]
                            d_cfg = ladder[step_i]

                            # Verify prefix-cache parity on first play of each split
                            if p_idx == 0:
                                h_chk = runner.run_stage_last_token_cached(h_in_last_3d, stage_caches)
                                err = float((h_chk[0, 0] - h_out_last_1d).abs().max().item())
                                max_cache_parity_err = max(max_cache_parity_err, err)

                            # Execute REAL live LSA-typed tail for this exit step!
                            h_tail = h
                            for phys in d_cfg["tail"]:
                                h_tail, _ = runner.run_physical_block(h_tail, phys, cos, sin, return_prefix_cache=False)
                            m_ex, _, _ = runner.readout_candidate_margins(h_tail[0, -1], cand)

                            # Matched local JVP transport residual & Astra 04-07 fixed-flux probes
                            prev_d_norm = float(prev_delta.norm().item())
                            if prev_d_norm > 1e-12:
                                u_k = prev_delta / prev_d_norm
                            else:
                                u_k = _make_ortho_unit(stage_ortho_seeds[k], h_in_last_1d)
                            w_ortho_k = _make_ortho_unit(stage_ortho_seeds[k], h_in_last_1d, u_k)
                            w_read_k = _make_ortho_unit(contrast_dir, h_in_last_1d)

                            eps = 1e-3 * max(h_in_norm, 1.0)
                            pert_batch = torch.stack(
                                [
                                    h_in_last_1d + eps * u_k,
                                    h_in_last_1d - eps * u_k,
                                    h_in_last_1d + eps * w_ortho_k,
                                    h_in_last_1d - eps * w_ortho_k,
                                    h_in_last_1d + eps * w_read_k,
                                    h_in_last_1d - eps * w_read_k,
                                ],
                                dim=0,
                            ).unsqueeze(1)
                            y_pert = runner.run_stage_last_token_cached(pert_batch, stage_caches)[:, 0, :]
                            jvp_u = (y_pert[0] - y_pert[1]) / (2.0 * eps)
                            jvp_o = (y_pert[2] - y_pert[3]) / (2.0 * eps)
                            jvp_r = (y_pert[4] - y_pert[5]) / (2.0 * eps)

                            jvp_pred_disp = jvp_u * prev_d_norm
                            jvp_transport_resid = float(
                                (delta_k - jvp_pred_disp).norm().item()
                                / (disp_abs + float(jvp_pred_disp.norm().item()) + 1e-8)
                            )
                            jvp_tangent_gain = float(jvp_u.norm().item())
                            jvp_tangent_cos = _cos_sim(delta_k, jvp_u)
                            jvp_ortho_flux = float((jvp_o - w_ortho_k).norm().item())
                            jvp_ortho_gain = float(jvp_o.norm().item())
                            jvp_readout_flux = float((jvp_r - w_read_k).norm().item())

                            feats[p_idx, step_i] = np.array(
                                [
                                    float(step_i),
                                    1.0 if (prev_stage_label == stage_label) else 0.0,
                                    disp_abs,
                                    disp_rel,
                                    disp_cos,
                                    disp_accel,
                                    disp_same_stage_rel,
                                    abs(ml),
                                    _binary_entropy_from_margin(ml),
                                    margin_delta,
                                    margin_sign_flip,
                                    float(sign_streak),
                                    energy_state,
                                    energy_kinetic,
                                    energy_cum_tort,
                                    energy_log_flux,
                                    jvp_transport_resid,
                                    jvp_tangent_gain,
                                    jvp_tangent_cos,
                                    jvp_ortho_flux,
                                    jvp_ortho_gain,
                                    jvp_readout_flux,
                                ],
                                dtype=np.float32,
                            )
                            h_last_dec[p_idx, step_i] = h_out_last_1d.detach().cpu().numpy()
                            margin_exit[p_idx, step_i] = float(m_ex)
                            margin_lens[p_idx, step_i] = float(ml)
                            pred_exit[p_idx, step_i] = 1 if m_ex > 0.0 else 0
                            pred_lens[p_idx, step_i] = 1 if ml > 0.0 else 0

                        prev_delta = delta_k
                        prev_disp_rel = disp_rel
                        prev_stage_label = stage_label
                        last_state_by_stage[stage_label] = h_out_last_1d
                        prev_ml = ml
                        prev_sign = cur_sign

                    # Check unhooked full-depth identity on first play of each split
                    if p_idx == 0:
                        h_ref = runner.embed(ids)
                        for phys in runner.physical_order:
                            h_ref, _ = runner.run_physical_block(h_ref, phys, cos, sin, return_prefix_cache=False)
                        m_ref, _, _ = runner.readout_candidate_margins(h_ref[0, -1], cand)
                        max_full_identity_err = max(max_full_identity_err, abs(float(margin_exit[p_idx, -1]) - m_ref))

                gt_label[p_idx] = gt
                seq_len_arr[p_idx] = S
                play_meta.append(
                    {
                        "play_idx": p_idx,
                        "root_id": root["root_id"],
                        "seed": root["seed"],
                        "family": root["family"],
                        "is_false_convergence_family": bool(root["is_false_convergence_family"]),
                        "play_kind": pk,
                        "gt_label": gt,
                        "seq_len": S,
                        "prompt_sha256": play["prompt_sha256"],
                    }
                )
                p_idx += 1

            if (r_i + 1) % 25 == 0 or (r_i + 1) == len(roots):
                print(
                    f"  [{arm_name} | {sp_name}] {r_i + 1}/{len(roots)} roots ({time.perf_counter() - t_sp:.1f}s)",
                    flush=True,
                )

        npz_path = cache_dir / f"{arm_name}_{sp_name}.npz"
        meta_path = cache_dir / f"{arm_name}_{sp_name}_meta.json"
        np.savez_compressed(
            npz_path,
            feats=feats,
            h_last_dec=h_last_dec,
            margin_exit=margin_exit,
            margin_lens=margin_lens,
            pred_exit=pred_exit,
            pred_lens=pred_lens,
            gt_label=gt_label,
            seq_len=seq_len_arr,
        )
        meta_blob = json.dumps(
            {
                "arm_name": arm_name,
                "split": sp_name,
                "feature_names": list(FEATURE_NAMES),
                "ladder": out_summary["ladder"],
                "plays": play_meta,
            },
            indent=2,
            sort_keys=True,
        ) + "\n"
        meta_path.write_text(meta_blob, encoding="utf-8", newline="\n")

        npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        meta_sha = hashlib.sha256(meta_path.read_bytes()).hexdigest()

        full_acc = float(np.mean(pred_exit[:, -1] == gt_label))
        exit_acc_curve = [round(float(np.mean(pred_exit[:, s] == gt_label)), 4) for s in range(n_steps)]
        fc_counts = [
            int(np.sum((pred_exit[:, -1] == gt_label) & (pred_exit[:, s] != gt_label)))
            for s in range(n_steps - 1)
        ]

        out_summary["splits"][sp_name] = {
            "n_roots": len(roots),
            "n_plays": n_plays,
            "mean_seq_len": round(float(np.mean(seq_len_arr)), 2),
            "elapsed_s": round(time.perf_counter() - t_sp, 2),
            "npz_bytes": npz_path.stat().st_size,
            "npz_sha256": npz_sha,
            "meta_sha256": meta_sha,
            "full_depth_acc": round(full_acc, 4),
            "exit_acc_by_step": exit_acc_curve,
            "early_wrong_full_right_counts": fc_counts,
        }
        print(
            f"  [{arm_name} | {sp_name}] DONE full={full_acc*100:.1f}% | "
            f"exits={[round(x*100,1) for x in exit_acc_curve]} | fc={fc_counts} | "
            f"mean_S={float(np.mean(seq_len_arr)):.1f}",
            flush=True,
        )

    sha_after = runner.verify_weights_unchanged()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if (torch.cuda.is_available() and device.startswith("cuda"))
        else 0.0
    )
    out_summary["weights_sha256_after"] = sha_after
    out_summary["base_weight_updates"] = 0
    out_summary["prefix_cache_max_abs_err"] = float(f"{max_cache_parity_err:.3e}")
    out_summary["full_depth_identity_max_abs_err"] = float(f"{max_full_identity_err:.3e}")
    out_summary["peak_vram_mb"] = peak_vram_mb
    out_summary["total_elapsed_s"] = round(time.perf_counter() - t0, 2)

    rec_dir = HERE / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(splits)
    rec_path = rec_dir / f"extraction_{arm_name}_{tag}.json"
    rec_path.write_text(json.dumps(out_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[Extract {arm_name}] Wrote receipt {rec_path.name} "
        f"(peak_vram={peak_vram_mb} MiB, parity={max_cache_parity_err:.2e}, full_id={max_full_identity_err:.2e})",
        flush=True,
    )
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default=None, choices=["30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--q1-dir", type=Path, default=None)
    ap.add_argument("--q2-dir", type=Path, default=None)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--splits", type=str, required=True, help="Comma-separated splits, e.g. train,cal,dev or confirm")
    ap.add_argument("--cache-dir", type=Path, default=Path(r"D:\bd_exit_01_cache"))
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--resume", action="store_true", help="Skip arm if its extraction receipt already exists")
    args = ap.parse_args()
    sp_list = [s.strip() for s in args.splits.split(",") if s.strip()]
    tag = "_".join(sp_list)

    targets: list[tuple[str, Path]] = []
    if args.arm is not None:
        assert args.model_dir is not None
        targets.append((args.arm, args.model_dir))
    else:
        if args.q1_dir is not None:
            targets.append(("30m_q1_ord", args.q1_dir))
        if args.q2_dir is not None:
            targets.append(("30m_q2_ord", args.q2_dir))
    if not targets:
        raise ValueError("Specify either --arm + --model-dir, or --q1-dir / --q2-dir")

    for arm_name, mdir in targets:
        rec_path = HERE / "receipts" / f"extraction_{arm_name}_{tag}.json"
        if args.resume and rec_path.is_file():
            all_present = all((args.cache_dir / f"{arm_name}_{sp}.npz").is_file() for sp in sp_list)
            if all_present:
                print(f"[Extract {arm_name}] Resuming: already completed {rec_path.name}, skipping.", flush=True)
                continue
        extract_for_arm(arm_name, mdir, args.tok_dir, sp_list, args.cache_dir, device=args.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
