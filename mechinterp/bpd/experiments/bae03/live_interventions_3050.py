#!/usr/bin/env python3
"""BAE-03 WP3: LIVE RTX 3050 Interventional Verification (The Fair Causal Test for SAEs vs Looped BAEs).

Loads each exact SHA-256-verified frozen checkpoint read-only (`pre == post` SHA-256,
`base_weight_updates = 0`) and runs TWO real downstream forward-pass interventions on
held-out `bae02_obs_dev` (`B1-B3` counterfactual pairs, ZERO sealed holdout reads):

  Test 3A — Live Hidden-State Reconstruction Splice (`h_v <- h_hat_v` at probe `v = 1` & `v = 2`):
    Tests residual-stream fidelity ("dark matter" / error-node sensitivity):
    measures `|Δlogit|`, `flip_rate`, `acc_retained`, `KL(p_clean || p_spliced)`,
    and `|Δlogit| / ||h_hat_v - h_v||`, vs `CTRL_mean_ablation` and `CTRL_random_error_matched_norm`.

  Test 3B — Live Counterfactual Sparse-Feature / Latent Top-k Swap Patching (`orig_sat <-> orig_unsat`):
    For `k in {1, 2, 4, 8}`, swaps ONLY the top-k changed coordinates' decoder contributions:
      - Label-free: `|Δa_i| * ||W_dec[:, i]||_2` (zero test-time VJP!)
      - Random-k matched-method baseline
      - Exact full-state swap upper bound (`h_v <- h'_v`)
    Measures normalized logit recovery `(logit_patched - logit_orig) / (logit_cf - logit_orig)`
    and `flip_to_cf_rate` across SAEs (`under193`, `topk193`, `sm2048`, `topk4096`) and
    BAEs (`flat`, `looped`, `looped_bidir`, `positron_flat`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bae03_observers import (  # noqa: E402
    FlatLinearAE,
    FlatPositronAE,
    LoopedBidirBAE,
    LoopedGatedBAE,
    ScalingMonosemanticitySAE,
    TopKSAE,
)
from checkpoint_gate import PINNED_CHECKPOINTS, require_exclusive_gpu_lease, sha256_file  # noqa: E402
from recurrent_extract_3050 import _build_masks_and_rope, _run_segment_checkpointed, load_frozen_recurrent_qwen35  # noqa: E402


def _kl_div(p_clean: np.ndarray, p_mod: np.ndarray) -> float:
    pc = np.clip(p_clean, 1e-12, 1.0)
    pm = np.clip(p_mod, 1e-12, 1.0)
    return float(np.sum(pc * np.log(pc / pm)))


def _softmax3(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def _forward_with_last_tok_patch(
    backbone: Any,
    sched: dict[str, Any],
    input_ids: torch.Tensor,
    probe_visits: tuple[int, ...],
    w_ans: torch.Tensor,
    *,
    patch_visit_idx: int | None = None,
    patch_vec: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], np.ndarray]:
    """Run exact frozen forward pass; optionally replace last-token residual at probe `patch_visit_idx`."""
    physical_order = sched["physical_order"]
    layer_types = list(backbone.config.layer_types)
    num_visits = len(physical_order)
    norm_mod = backbone.model.norm
    with torch.no_grad():
        embeds = backbone.model.embed_tokens(input_ids)
        masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)
        h_bounds = []
        cur = embeds
        v_prev = 0
        for vi, pv in enumerate(probe_visits):
            cur = _run_segment_checkpointed(backbone, physical_order, layer_types, v_prev, pv, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
            h_bounds.append(cur[0, -1, :].detach().clone())
            if patch_visit_idx is not None and vi == patch_visit_idx and patch_vec is not None:
                cur = cur.clone()
                cur[0, -1, :] = patch_vec.to(dtype=cur.dtype, device=cur.device)
            v_prev = pv + 1
        h_end = _run_segment_checkpointed(backbone, physical_order, layer_types, v_prev, num_visits - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        hf = norm_mod(h_end[:, -1:, :])[0, 0, :].float()
        logits = torch.matmul(hf, w_ans.float().T).cpu().numpy().astype(np.float64)
    return h_bounds, logits


def _load_saved_observers(obs_dir: Path, device: str) -> dict[str, dict[str, Any]]:
    meta = json.loads((obs_dir / "meta.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    D = 1024
    V = 4
    DV = D * V
    for p in sorted(obs_dir.glob("*.pt")):
        name = p.stem
        ck = torch.load(p, map_location=device, weights_only=True)
        kind = ck["kind"]
        if kind == "sm":
            m: nn.Module = ScalingMonosemanticitySAE(D, ck["n_atoms"]).to(device)
        elif kind == "topk":
            m = TopKSAE(D, ck["n_atoms"], ck["k_act"]).to(device)
        elif kind == "flat_ae":
            m = FlatLinearAE(DV, ck["k"]).to(device)
        elif kind == "looped_bae":
            m = LoopedGatedBAE(D, ck["k"]).to(device)
        elif kind == "looped_bidir":
            m = LoopedBidirBAE(D, ck["k"]).to(device)
        elif kind == "flat_positron":
            m = FlatPositronAE(DV, ck["k"]).to(device)
        else:
            continue
        m.load_state_dict(ck["state_dict"])
        m.eval()
        out[name] = {"mod": m, "kind": kind, "rms": ck.get("rms", 1.0), "meta": meta}
    return out


def _decode_observer_pair(entry: dict[str, Any], H_np: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (H_hat [V, D], codes [V, K] or [K], dec_col_norms [K] for visit-2 swap patching!)."""
    m = entry["mod"]
    kind = entry["kind"]
    V, D = H_np.shape
    with torch.no_grad():
        if kind in ("sm", "topk"):
            rms = float(entry["rms"])
            xt = torch.tensor(H_np, dtype=torch.float32, device=device) / rms
            f, xh = m(xt)
            wdec = m.W_dec.detach().cpu().numpy() * rms  # [D, M]
            return (xh * rms).cpu().numpy(), f.cpu().numpy(), wdec
        if kind in ("looped_bae", "looped_bidir"):
            sc = np.maximum(np.linalg.norm(H_np, axis=-1, keepdims=True), 1e-6)
            xt = torch.tensor(H_np / sc, dtype=torch.float32, device=device).unsqueeze(0)
            if kind == "looped_bae":
                zt, xht, _ = m(xt)
                wdec = m.dec.weight.detach().cpu().numpy()  # [D, k]
            else:
                zt, xht, _, _ = m(xt)
                wdec = m.dec_h.weight.detach().cpu().numpy()  # [D, k]
            return (xht[0].cpu().numpy() * sc), zt[0].cpu().numpy(), wdec
        # flat_ae / flat_positron
        raw = np.empty_like(H_np)
        raw[0] = H_np[0]
        raw[1:] = H_np[1:] - H_np[:-1]
        sc = np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-6)
        xt = torch.tensor((raw / sc).reshape(1, V * D), dtype=torch.float32, device=device)
        if kind == "flat_ae":
            zt, xht = m(xt)
            wdec = m.dec.weight.detach().cpu().numpy()  # [VD, k]
        else:
            zt, xht, _ = m(xt)
            wdec = m.dec_h.weight.detach().cpu().numpy()  # [VD, k]
        xh_np = xht[0].cpu().numpy().reshape(V, D) * sc
        hh = np.empty_like(xh_np)
        hh[0] = xh_np[0]
        for t in range(1, V):
            hh[t] = hh[t - 1] + xh_np[t]
        return hh, zt[0].cpu().numpy(), wdec


def _swap_delta_vec(entry: dict[str, Any], H_orig: np.ndarray, H_cf: np.ndarray, v_idx: int,
                    c_orig: np.ndarray, c_cf: np.ndarray, wdec: np.ndarray, k: int,
                    rng: np.random.Generator, *, random_k: bool = False) -> np.ndarray:
    kind = entry["kind"]
    if kind in ("sm", "topk"):
        da = c_cf[v_idx] - c_orig[v_idx]  # [M]
        W = wdec  # [D, M] (already multiplied by rms!)
    elif kind in ("looped_bae", "looped_bidir"):
        sc_o = float(np.maximum(np.linalg.norm(H_orig[v_idx]), 1e-6))
        da = c_cf[v_idx] - c_orig[v_idx]  # [k]
        W = wdec * sc_o  # [D, k]
    else:
        # Flat trajectory AE: cumulative sum up to v_idx!
        V, D = H_orig.shape
        raw_o = np.empty_like(H_orig); raw_o[0] = H_orig[0]; raw_o[1:] = H_orig[1:] - H_orig[:-1]
        sc_o = np.maximum(np.linalg.norm(raw_o, axis=-1), 1e-6)
        W_blocks = wdec.reshape(V, D, -1)  # [V, D, k]
        W = sum(W_blocks[t] * sc_o[t] for t in range(v_idx + 1))  # [D, k]
        da = c_cf - c_orig  # [k]
    m = len(da)
    kk = min(k, m)
    if random_k:
        idx = rng.choice(m, size=kk, replace=False)
    else:
        scores = np.abs(da) * np.linalg.norm(W, axis=0)
        idx = np.argsort(-scores, kind="mergesort")[:kk]
    return W[:, idx] @ da[idx]


def _run_arm_interventions(
    arm_key: str,
    model: Any,
    tok: Any,
    sched: dict[str, Any],
    dev_quads_b13: list[dict[str, Any]],
    probe_visits: tuple[int, ...],
    observers: dict[str, dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    id_a = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_v = tok.encode(" VOID", add_special_tokens=False)[0]
    id_u = tok.encode(" UNKNOWN", add_special_tokens=False)[0]
    w_ans = model.lm_head.weight.detach()[[id_a, id_v, id_u]].clone()

    # Collect clean states + logits for 12 balanced B1-B3 dev counterfactual pairs (4 per regime!).
    by_reg: dict[str, list[dict[str, Any]]] = {}
    for q in dev_quads_b13:
        by_reg.setdefault(q["regime"], []).append(q)
    pairs = []
    for rname in sorted(by_reg.keys()):
        pairs.extend(by_reg[rname][:4])
    assert len(pairs) == 12

    clean_data = []
    for q in pairs:
        row_pair = {}
        for pk, gt_i in (("orig_sat", 1), ("orig_unsat", 0)):
            ids = tok(q["plays"][pk]["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            hb, lg = _forward_with_last_tok_patch(model, sched, ids, probe_visits, w_ans)
            row_pair[pk] = {
                "ids": ids,
                "H": np.stack([h.float().cpu().numpy() for h in hb], axis=0).astype(np.float64),
                "logits": lg,
                "margin": float(lg[0] - lg[1]),
                "prob": _softmax3(lg),
                "gt": gt_i,
                "clean_ok": int(np.argmax(lg[:2]) == gt_i),
            }
        clean_data.append({"quad_id": q["quad_id"], "regime": q["regime"], **row_pair})

    # Mean hidden states for CTRL_mean_ablation
    all_H = np.stack([clean_data[i][pk]["H"] for i in range(len(clean_data)) for pk in ("orig_sat", "orig_unsat")], axis=0)
    mean_H = all_H.mean(axis=0)  # [V, D]
    rng = np.random.default_rng(20261226)

    # Pre-decode all observers on the 24 plays.
    decoded: dict[str, list[dict[str, Any]]] = {nm: [] for nm in observers}
    for cd in clean_data:
        for pk in ("orig_sat", "orig_unsat"):
            for nm, ent in observers.items():
                hh, code, wdec = _decode_observer_pair(ent, cd[pk]["H"], device)
                decoded[nm].append({"hh": hh, "code": code, "wdec": wdec})

    # Test 3A: Live residual-stream reconstruction splice at v=1 and v=2.
    splice_res: dict[str, Any] = {}
    for v_idx in (1, 2):
        vk = f"probe_{v_idx}_v{probe_visits[v_idx]}"
        splice_res[vk] = {}
        for nm in sorted(observers.keys()):
            d_logits, flips, accs, kls, errs, sens = [], [], [], [], [], []
            rnd_d_logits, rnd_flips = [], []
            p_i = 0
            for cd in clean_data:
                for pk in ("orig_sat", "orig_unsat"):
                    item = cd[pk]
                    hh = decoded[nm][p_i]["hh"][v_idx]
                    p_i += 1
                    enorm = float(np.linalg.norm(hh - item["H"][v_idx]))
                    _, lg_sp = _forward_with_last_tok_patch(
                        model, sched, item["ids"], probe_visits, w_ans,
                        patch_visit_idx=v_idx, patch_vec=torch.tensor(hh, dtype=torch.float32, device=device),
                    )
                    dl = abs(float((lg_sp[0] - lg_sp[1]) - item["margin"]))
                    d_logits.append(dl)
                    flips.append(int(np.argmax(lg_sp[:2]) != np.argmax(item["logits"][:2])))
                    accs.append(int(np.argmax(lg_sp[:2]) == item["gt"]))
                    kls.append(_kl_div(item["prob"], _softmax3(lg_sp)))
                    errs.append(enorm)
                    sens.append(dl / (enorm + 1e-6))
                    # Matched-norm random error control (on same vector norm!)
                    rdir = rng.normal(0.0, 1.0, size=hh.shape)
                    rdir = rdir / (np.linalg.norm(rdir) + 1e-12) * enorm
                    _, lg_rn = _forward_with_last_tok_patch(
                        model, sched, item["ids"], probe_visits, w_ans,
                        patch_visit_idx=v_idx, patch_vec=torch.tensor(item["H"][v_idx] + rdir, dtype=torch.float32, device=device),
                    )
                    rnd_d_logits.append(abs(float((lg_rn[0] - lg_rn[1]) - item["margin"])))
                    rnd_flips.append(int(np.argmax(lg_rn[:2]) != np.argmax(item["logits"][:2])))
            clean_acc = float(np.mean([cd[pk]["clean_ok"] for cd in clean_data for pk in ("orig_sat", "orig_unsat")]))
            splice_res[vk][nm] = {
                "clean_forced_av_acc": round(clean_acc, 5),
                "spliced_forced_av_acc": round(float(np.mean(accs)), 5),
                "acc_retained_ratio": round(float(np.mean(accs) / max(clean_acc, 1e-6)), 5),
                "mean_abs_delta_logit": round(float(np.mean(d_logits)), 5),
                "flip_rate": round(float(np.mean(flips)), 5),
                "mean_kl": round(float(np.mean(kls)), 5),
                "mean_err_norm": round(float(np.mean(errs)), 5),
                "error_sensitivity_dlogit_per_unit": round(float(np.mean(sens)), 5),
                "matched_norm_rand_abs_dlogit": round(float(np.mean(rnd_d_logits)), 5),
                "matched_norm_rand_flip_rate": round(float(np.mean(rnd_flips)), 5),
            }
        # Mean ablation control at v_idx.
        ma_d, ma_f, ma_acc = [], [], []
        for cd in clean_data:
            for pk in ("orig_sat", "orig_unsat"):
                item = cd[pk]
                _, lg_ma = _forward_with_last_tok_patch(
                    model, sched, item["ids"], probe_visits, w_ans,
                    patch_visit_idx=v_idx, patch_vec=torch.tensor(mean_H[v_idx], dtype=torch.float32, device=device),
                )
                ma_d.append(abs(float((lg_ma[0] - lg_ma[1]) - item["margin"])))
                ma_f.append(int(np.argmax(lg_ma[:2]) != np.argmax(item["logits"][:2])))
                ma_acc.append(int(np.argmax(lg_ma[:2]) == item["gt"]))
        splice_res[vk]["CTRL_mean_ablation"] = {
            "spliced_forced_av_acc": round(float(np.mean(ma_acc)), 5),
            "mean_abs_delta_logit": round(float(np.mean(ma_d)), 5),
            "flip_rate": round(float(np.mean(ma_f)), 5),
        }

    # Test 3B: Live counterfactual top-k swap patching at probe v=2 (24 directed swaps!).
    v_sw = 2
    swap_res: dict[str, Any] = {"probe_idx": v_sw, "probe_visit": int(probe_visits[v_sw]), "full_state_swap_upper_bound": {}, "methods": {}}
    # Only include pairs where clean model actually separates sat vs unsat (|m_cf - m_orig| >= 0.5) for meaningful recovery ratio!
    valid_dirs = []
    for pi, cd in enumerate(clean_data):
        for orig_pk, cf_pk in (("orig_sat", "orig_unsat"), ("orig_unsat", "orig_sat")):
            o, c = cd[orig_pk], cd[cf_pk]
            if abs(c["margin"] - o["margin"]) >= 0.5:
                valid_dirs.append((pi, orig_pk, cf_pk))
    swap_res["n_valid_directions"] = len(valid_dirs)

    if valid_dirs:
        fs_rec, fs_flip = [], []
        for pi, orig_pk, cf_pk in valid_dirs:
            o, c = clean_data[pi][orig_pk], clean_data[pi][cf_pk]
            _, lg_fs = _forward_with_last_tok_patch(
                model, sched, o["ids"], probe_visits, w_ans,
                patch_visit_idx=v_sw, patch_vec=torch.tensor(c["H"][v_sw], dtype=torch.float32, device=device),
            )
            m_new = float(lg_fs[0] - lg_fs[1])
            fs_rec.append(float(np.clip((m_new - o["margin"]) / (c["margin"] - o["margin"]), -1.0, 2.0)))
            fs_flip.append(int(np.argmax(lg_fs[:2]) == c["gt"]))
        swap_res["full_state_swap_upper_bound"] = {"mean_norm_recovery": round(float(np.mean(fs_rec)), 5), "flip_to_cf_rate": round(float(np.mean(fs_flip)), 5)}

        for nm in sorted(observers.keys()):
            ent = observers[nm]
            per_k: dict[str, Any] = {}
            for k in (1, 2, 4, 8):
                recs, flips, r_recs, r_flips = [], [], [], []
                for pi, orig_pk, cf_pk in valid_dirs:
                    idx_o = pi * 2 + (0 if orig_pk == "orig_sat" else 1)
                    idx_c = pi * 2 + (0 if cf_pk == "orig_sat" else 1)
                    o, c = clean_data[pi][orig_pk], clean_data[pi][cf_pk]
                    do, dc = decoded[nm][idx_o], decoded[nm][idx_c]
                    dv = _swap_delta_vec(ent, o["H"], c["H"], v_sw, do["code"], dc["code"], do["wdec"], k, rng, random_k=False)
                    dr = _swap_delta_vec(ent, o["H"], c["H"], v_sw, do["code"], dc["code"], do["wdec"], k, rng, random_k=True)
                    _, lg_k = _forward_with_last_tok_patch(model, sched, o["ids"], probe_visits, w_ans, patch_visit_idx=v_sw, patch_vec=torch.tensor(o["H"][v_sw] + dv, dtype=torch.float32, device=device))
                    _, lg_r = _forward_with_last_tok_patch(model, sched, o["ids"], probe_visits, w_ans, patch_visit_idx=v_sw, patch_vec=torch.tensor(o["H"][v_sw] + dr, dtype=torch.float32, device=device))
                    denom = c["margin"] - o["margin"]
                    recs.append(float(np.clip(((lg_k[0] - lg_k[1]) - o["margin"]) / denom, -1.0, 2.0)))
                    flips.append(int(np.argmax(lg_k[:2]) == c["gt"]))
                    r_recs.append(float(np.clip(((lg_r[0] - lg_r[1]) - o["margin"]) / denom, -1.0, 2.0)))
                    r_flips.append(int(np.argmax(lg_r[:2]) == c["gt"]))
                per_k[f"k={k}"] = {
                    "mean_norm_recovery": round(float(np.mean(recs)), 5),
                    "flip_to_cf_rate": round(float(np.mean(flips)), 5),
                    "random_k_recovery": round(float(np.mean(r_recs)), 5),
                    "random_k_flip_rate": round(float(np.mean(r_flips)), 5),
                    "selectivity_gap": round(float(np.mean(recs) - np.mean(r_recs)), 5),
                }
            swap_res["methods"][nm] = per_k

    return {"splice_test_3a": splice_res, "swap_patch_test_3b": swap_res}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--stock-weights", type=Path, required=True)
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--dev-json", type=Path, required=True)
    ap.add_argument("--observers-dir", type=Path, required=True)
    ap.add_argument("--lease-approved", type=str, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "bae03_wp3_live_interventions.json")
    args = ap.parse_args()

    lease = require_exclusive_gpu_lease(args.lease_approved)
    assert lease["authorized"]
    dev_d = json.loads(args.dev_json.read_text(encoding="utf-8"))
    dev_b13 = [q for q in dev_d["quads"] if q["regime"] != "B4_unobservable_redacted"]

    cfgs = [
        ("stock_qwen08b", args.stock_dir, args.stock_weights, (12, 13, 14, 15)),
        ("30m_q1_ord", args.q1_dir, args.q1_dir / "model.safetensors", (19, 27, 31, 35)),
        ("30m_q2_ord", args.q2_dir, args.q2_dir / "model.safetensors", (11, 15, 19, 35)),
    ]
    res: dict[str, Any] = {
        "schema": "bae03-wp3-live-interventions-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lease_id": lease["lease_id"],
        "base_weight_updates": 0, "sealed_cohorts_opened": False,
        "arms": {},
    }
    t0 = time.perf_counter()
    for arm_key, mdir, wpath, pv in cfgs:
        sha_b = sha256_file(wpath)
        assert sha_b == PINNED_CHECKPOINTS[arm_key].weights_sha256
        print(f"=== [WP3 Live] {arm_key} (sha={sha_b[:16]}) ===", flush=True)
        model, tok, sched = load_frozen_recurrent_qwen35(arm_key, mdir, wpath, tokenizer_dir=args.stock_dir, dtype=torch.bfloat16, device="cuda")
        obs = _load_saved_observers(args.observers_dir / arm_key, "cuda")
        arm_out = _run_arm_interventions(arm_key, model, tok, sched, dev_b13, pv, obs, "cuda")
        del model, tok, obs
        gc.collect()
        torch.cuda.empty_cache()
        sha_a = sha256_file(wpath)
        assert sha_a == sha_b
        arm_out["weights_sha256_before"] = sha_b
        arm_out["weights_sha256_after"] = sha_a
        arm_out["base_weight_updates"] = 0
        res["arms"][arm_key] = arm_out
    res["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[WP3 Live] Complete in {res['runtime_seconds']}s -> {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
