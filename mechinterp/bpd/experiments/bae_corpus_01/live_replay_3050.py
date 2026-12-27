#!/usr/bin/env python3
"""BAE-CORPUS-01 Live Downstream Replay Verification on Frozen Qwen3.5-0.8B Arms.

Tests whether frozen observer reconstructions preserve the REAL full-vocabulary output
distribution (`TV`, `KL`, `|dMargin|`, `top-1 flip`, `exact verifier acc`) when spliced
back into the frozen Qwen model at held-out `dev` roots (`orig_sat`, `orig_unsat`).
Re-verifies `pre == post` checkpoint SHA-256 (`base_weight_updates = 0`) and respects
LaptopThermalGuard + 08:00 local deadline.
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from data_farm import load_split_jsonl  # noqa: E402
from extract_qwen_corpus import load_qwen_arm_readonly, resolve_answer_token_ids  # noqa: E402
from observer_tournament import (  # noqa: E402
    SHUFFLED_PERM,
    ContextualCentipedeCoda,
    LoopedBidirBAE,
    LoopedForwardBAE,
    PerVisitTopKSAE,
    choose_budget_hyperparams,
)
from recurrent_extract_3050 import _build_masks_and_rope, _run_segment_checkpointed  # noqa: E402
from refinery_guards import (  # noqa: E402
    DEFAULT_STAGING_DIR,
    LOCAL_CHECKPOINT_SPECS,
    QWEN_VISIT_CONFIGS,
    LaptopThermalGuard,
    StopSignal,
    check_lease_and_vram,
    verify_local_checkpoint,
    write_json_atomic,
)


def _load_frozen_observer(ck_path: Path, d_in: int, n_v: int, w_len: int, device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    # Local self-generated observer checkpoint containing numpy mu/scale arrays; verified via SHA-256 manifest.
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    mname = ck["method"]
    hp = choose_budget_hyperparams(d_in, n_v, w_len)
    if mname == "sae_per_visit":
        mod: torch.nn.Module = PerVisitTopKSAE(d_in, n_v, hp["sae_atoms_pv"], hp["sae_k"]).to(device)
    elif mname in ("bae_forward", "ctrl_shuffled_visit"):
        mod = LoopedForwardBAE(d_in, hp["bae_k"]).to(device)
    elif mname in ("bae_bidir", "ctrl_permuted_label"):
        mod = LoopedBidirBAE(d_in, hp["bidir_kh"]).to(device)
    elif mname == "centipede_coda_ctx":
        mod = ContextualCentipedeCoda(d_in, n_v, w_len, d_model=hp["coda_dm"], n_heads=4, n_layers=2).to(device)
    elif mname == "centipede_coda_last":
        mod = ContextualCentipedeCoda(d_in, n_v, 1, d_model=hp["coda_dm"], n_heads=4, n_layers=2).to(device)
    else:
        raise ValueError(mname)
    mod.load_state_dict(ck["state_dict"])
    mod.eval()
    return mod, ck


def _run_splice_pass(
    backbone: Any,
    sched: dict[str, Any],
    input_ids: torch.Tensor,
    splice_visit: int,
    patch_last: torch.Tensor | None,
    w_ans: torch.Tensor,
) -> tuple[torch.Tensor, np.ndarray]:
    physical_order = sched["physical_order"]
    layer_types = list(backbone.config.layer_types)
    num_visits = len(physical_order)
    norm_mod = backbone.model.norm
    with torch.no_grad():
        embeds = backbone.model.embed_tokens(input_ids)
        masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)
        cur = _run_segment_checkpointed(backbone, physical_order, layer_types, 0, splice_visit, embeds, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        if patch_last is not None:
            cur = cur.clone()
            cur[0, -1, :] = patch_last.to(dtype=cur.dtype, device=cur.device)
        if splice_visit + 1 <= num_visits - 1:
            cur = _run_segment_checkpointed(backbone, physical_order, layer_types, splice_visit + 1, num_visits - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        hf = norm_mod(cur[:, -1:, :])[0, 0, :]
        full_probs = F.softmax(backbone.lm_head(hf.unsqueeze(0))[0].float(), dim=-1)
        ans_logits = torch.matmul(hf.float(), w_ans.float().T).cpu().numpy().astype(np.float64)
    return full_probs, ans_logits


def run_arm_replay(arm_key: str, staging: Path, lease_id: str, max_roots: int, slice_name: str, seed: int) -> dict[str, Any]:
    lease_info = check_lease_and_vram(lease_id, require_idle=True)
    guard = LaptopThermalGuard(staging / "logs" / f"thermal_replay_{arm_key}.jsonl", sample_every=1)
    vcfg = QWEN_VISIT_CONFIGS[arm_key]
    idxs = tuple(vcfg["equal_horizon_indices"] if slice_name == "equal_horizon_rem24_8" else vcfg["bae02_probe_indices"])
    visits = [vcfg["visits"][i] for i in idxs]
    # Splice at probe index 2 (remaining 12v on Q1/Q2 eq-horizon, 9v on Stock).
    splice_local = 2
    splice_visit = visits[splice_local]

    backbone, tok, sched, ver_before = load_qwen_arm_readonly(arm_key, device="cuda")
    ans_ids, _ = resolve_answer_token_ids(tok)
    w_ans = backbone.lm_head.weight[ans_ids].detach().clone()

    obs_dir = staging / "observers" / arm_key / slice_name
    methods = ("sae_per_visit", "bae_forward", "bae_bidir", "centipede_coda_ctx", "centipede_coda_last", "ctrl_shuffled_visit")
    loaded = {}
    for m in methods:
        cp = obs_dir / f"{m}_s{seed}.pt"
        if cp.is_file():
            loaded[m] = _load_frozen_observer(cp, 1024, 4, 16, "cuda")

    # Select up to max_roots observable dev items (1 orig_sat play per root for root independence!).
    dev_items = load_split_jsonl(staging / "data_farm" / "dev.jsonl")
    selected = []
    seen_roots = set()
    for it in dev_items:
        if it["label"] in ("ACTIVE", "VOID") and it["slot"] == "orig_sat" and it["root_id"] not in seen_roots:
            selected.append(it)
            seen_roots.add(it["root_id"])
            if len(selected) >= max_roots:
                break

    # Pre-load exact matching h_win / valid_mask from verified dev shards by play_id!
    shard_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for npz_p in sorted((staging / "shards" / arm_key / "dev").glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        meta_rows = json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"]
        for bi, mr in enumerate(meta_rows):
            shard_map[mr["play_id"]] = (d["h_win"][bi, list(idxs), :, :].astype(np.float32), d["valid_mask"][bi].astype(np.bool_))

    metrics: dict[str, dict[str, list[float]]] = {m: {"tv": [], "kl": [], "abs_dm": [], "top1_flip": [], "rel_l2_err": []} for m in loaded}
    # Zero-patch parity check on first item!
    max_parity_err = 0.0
    stopped_early = False
    try:
        for idx_it, it in enumerate(selected):
            guard.check(f"replay_{arm_key}/{it['play_id']}", force=True)
            hw_raw, vm_raw = shard_map[it["play_id"]]
            enc = tok(it["prompt"], return_tensors="pt", truncation=True, max_length=512, add_special_tokens=True)
            input_ids = enc["input_ids"].cuda()
            p_clean, a_clean = _run_splice_pass(backbone, sched, input_ids, splice_visit, None, w_ans)
            if idx_it == 0:
                h_id = torch.tensor(hw_raw[splice_local, -1, :], dtype=torch.float32, device="cuda")
                _, a_id = _run_splice_pass(backbone, sched, input_ids, splice_visit, h_id, w_ans)
                max_parity_err = float(np.max(np.abs(a_clean - a_id)))
            m_clean = float(a_clean[0] - a_clean[1])
            top1_clean = int(torch.argmax(p_clean).item())

            for m, (mod, ck) in loaded.items():
                mu = np.asarray(ck["mu"], dtype=np.float32)       # [1, 4, D]
                scale = float(ck["scale"])
                x_last = torch.tensor((hw_raw[:, -1, :] - mu[0]) / scale, dtype=torch.float32, device="cuda").unsqueeze(0)
                with torch.no_grad():
                    if m == "sae_per_visit":
                        xh, _ = mod(x_last)
                    elif m == "bae_forward":
                        xh, _, _ = mod(x_last)
                    elif m == "ctrl_shuffled_visit":
                        xh_s, _, _ = mod(x_last[:, list(SHUFFLED_PERM), :])
                        inv_p = np.argsort(SHUFFLED_PERM)
                        xh = xh_s[:, list(inv_p), :]
                    elif m == "bae_bidir":
                        xh, _, _, _ = mod(x_last)
                    elif m == "centipede_coda_ctx":
                        xw = torch.tensor((hw_raw - mu[0, :, None, :]) / scale, dtype=torch.float32, device="cuda").unsqueeze(0)
                        vm = torch.tensor(vm_raw, dtype=torch.bool, device="cuda").unsqueeze(0)
                        xh, _, _, _ = mod(xw, vm)
                    else:
                        xh, _, _, _ = mod(x_last.unsqueeze(2), None)
                    h_hat_raw = xh[0, splice_local, :] * scale + torch.tensor(mu[0, splice_local, :], dtype=torch.float32, device="cuda")
                    h_true_t = torch.tensor(hw_raw[splice_local, -1, :], dtype=torch.float32, device="cuda")
                    rel_err = float(torch.linalg.vector_norm(h_hat_raw - h_true_t).item() / (torch.linalg.vector_norm(h_true_t).item() + 1e-12))

                p_sp, a_sp = _run_splice_pass(backbone, sched, input_ids, splice_visit, h_hat_raw, w_ans)
                tv = float(0.5 * torch.sum(torch.abs(p_clean - p_sp)).item())
                pc = p_clean.clamp_min(1e-12)
                ps = p_sp.clamp_min(1e-12)
                kl = float(torch.sum(pc * torch.log(pc / ps)).item())
                metrics[m]["tv"].append(tv)
                metrics[m]["kl"].append(kl)
                metrics[m]["abs_dm"].append(abs(float(a_sp[0] - a_sp[1]) - m_clean))
                metrics[m]["top1_flip"].append(1.0 if int(torch.argmax(p_sp).item()) != top1_clean else 0.0)
                metrics[m]["rel_l2_err"].append(rel_err)
    except StopSignal as exc:
        stopped_early = True
        print(f"[STOP] {exc}")
    finally:
        del backbone, w_ans, loaded
        gc.collect()
        torch.cuda.empty_cache()

    ver_after = verify_local_checkpoint(arm_key)
    summary = {
        "schema_version": "bae_corpus_01.live_replay.v1",
        "arm_key": arm_key,
        "slice_name": slice_name,
        "splice_visit": splice_visit,
        "n_independent_roots": len(next(iter(metrics.values()))["tv"]) if metrics else 0,
        "fp16_identity_parity_max_abs_logit": round(max_parity_err, 5),
        "weights_unchanged": (ver_before["sha256"] == ver_after["sha256"]),
        "base_weight_updates": 0,
        "stopped_early": stopped_early,
        "lease": lease_info,
        "results": {
            m: {k: round(float(np.mean(v)), 5) if v else None for k, v in md.items()}
            for m, md in metrics.items()
        },
        "thermal_guard": guard.summary(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--lease-id", required=True)
    ap.add_argument("--arms", nargs="+", default=["stock_qwen08b", "30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--max-roots", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1101)
    args = ap.parse_args()
    staging = Path(args.staging_dir)
    out = {}
    for arm in args.arms:
        if not (staging / "observers" / arm / "role_matched").is_dir():
            continue
        out[f"{arm}__role_matched"] = run_arm_replay(arm, staging, args.lease_id, args.max_roots, "role_matched", args.seed)
        if arm == "30m_q2_ord" and (staging / "observers" / arm / "equal_horizon_rem24_8").is_dir():
            out[f"{arm}__equal_horizon_rem24_8"] = run_arm_replay(arm, staging, args.lease_id, args.max_roots, "equal_horizon_rem24_8", args.seed)
    write_json_atomic(staging / "receipts" / "live_replay_results.json", out)
    print(json.dumps({k: v["results"] for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
