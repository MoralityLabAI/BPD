#!/usr/bin/env python3
"""Phase 1: Online-Causal Boundary Feature & Counterfactual Tail Extractor (`train`, `cal`, `dev` ONLY!).

STRICT SEAL DISCIPLINE:
  - By default extracts ONLY `train` (100 roots / 200 plays), `cal` (60 / 120), `dev` (40 / 80).
  - Sealed `confirm` (120 roots / 240 plays) is ONLY extracted in Phase 3 via `--split confirm`
    STRICTLY AFTER `receipts/frozen_caterpillar_gates.json` is written and locked!

For EVERY play, in a single exact forward pass + 4 lightweight `C8` tail probes (`8/44` cost each):
  - Captures exact 44v full-execution logits, margins, and predictions
  - Captures per-layer cross-occurrence residual physics (`cos`, `alpha_opt`) across all 20 repeatable visits
  - Captures online-causal BPD boundary observables + fixed 64d sketch `[h_k, Delta_k]` (`128d`) for BAE
    at all 4 online boundaries `k in {0 (v19), 1 (v23), 2 (v27), 3 (v31)}` (ZERO future leakage!)
  - Evaluates LIVE exact downstream Coda `C8` (`v36..v43`) logits for ALL THREE tail execution modes
    at every boundary `k in {0, 1, 2, 3}`:
      * `REUSE_1`   : per-layer cached residual update `h += 1.0 * cached_delta[phys]` over tail -> `C8`
      * `REUSE_a`   : per-layer train-calibrated `h += alpha_v * cached_delta[phys]` over tail -> `C8`
      * `SKIP_zero` : fixed-depth / zero-update skip `h += 0` over tail -> `C8`
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.cohorts import FAMILIES, generate_cf5_cohorts
from caterpillar_cache_01.features_and_gates import (
    BOUNDARY_VISITS,
    _binary_entropy_from_margin,
    make_fixed_sketch,
)
from caterpillar_cache_01.qwen_caterpillar_runner import (
    EXPECTED_QWEN_SHAS,
    Q2_PHYSICAL_ORDER,
    QwenQ2CaterpillarRunner,
)

CKPT_ROOT = Path(r"D:\deli_overlay_02_ckpts")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_01_banks"

# Tail visit slices executed via REUSE/SKIP when exiting/reusing at boundary k in {0,1,2,3}
TAIL_VISITS_BY_K: tuple[tuple[int, ...], ...] = (
    tuple(range(20, 36)),  # k=0 (v19): 16v saved (A4_2, A4_3, B4_1, M4_1)
    tuple(range(24, 36)),  # k=1 (v23): 12v saved (A4_3, B4_1, M4_1)
    tuple(range(28, 36)),  # k=2 (v27):  8v saved (B4_1, M4_1)
    tuple(range(32, 36)),  # k=3 (v31):  4v saved (M4_1)
)
STAGE_RANGE_BEFORE_K: tuple[tuple[int, int], ...] = (
    (16, 20),  # M4_occ0 before v19
    (20, 24),  # A4_occ2 before v23
    (24, 28),  # A4_occ3 before v27
    (28, 32),  # B4_occ1 before v31
)
PREV_SAME_STAGE_VISIT_FOR_K: tuple[int, ...] = (
    11,  # before v19 (end of M4_0): compare to v11 (end of A4_1) for Cycle-1 drift
    11,  # before v23 (end of A4_2): compare to v11 (end of A4_1, same physical stage A4!)
    23,  # before v27 (end of A4_3): compare to v23 (end of A4_2, same physical stage A4!)
    15,  # before v31 (end of B4_1): compare to v15 (end of B4_0, same physical stage B4!)
)


def _left_pad(id_lists: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    mlen = max(len(x) for x in id_lists)
    ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mlen), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, mlen - n :] = torch.tensor(seq, dtype=torch.long)
        mask[i, mlen - n :] = 1
    return ids, mask


@torch.no_grad()
def _extract_svd32_bases(runner: QwenQ2CaterpillarRunner) -> np.ndarray:
    """Top-32 left singular subspace U [24, H, 32] of physical `mlp.down_proj` (GPU low-rank SVD, <0.2s)."""
    U = np.zeros((24, runner.hidden_size, 32), dtype=np.float32)
    for phys in range(24):
        w = runner.backbone.model.layers[phys].mlp.down_proj.weight.detach().float()
        u, _, _ = torch.svd_lowrank(w, q=32, niter=4)
        U[phys] = u[:, :32].cpu().numpy()
    return U


@torch.no_grad()
def _run_coda_c8_and_readout(
    runner: QwenQ2CaterpillarRunner,
    h_entry: torch.Tensor,
    masks: dict[str, Any],
    pos_emb: Any,
    text_pos: torch.Tensor,
    cand_ids: torch.Tensor,
) -> np.ndarray:
    """Execute exact Coda `C8` (`v36..v43`, phys `16..23`) and return 2-way signed margin `[B]` (ACTIVE - VOID)."""
    h = h_entry
    for v_idx in range(36, 44):
        phys = Q2_PHYSICAL_ORDER[v_idx]
        h = runner._run_layer(phys, h, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
    hf = runner.backbone.model.norm(h)[:, -1, :].float()
    w_c = runner.lm_head_w[cand_ids].float()  # [B, 2, H]
    lg = torch.einsum("bh,bch->bc", hf, w_c)
    return (lg[:, 0] - lg[:, 1]).cpu().numpy().astype(np.float32)


@torch.no_grad()
def extract_splits_for_checkpoint(
    ckpt_name: str,
    splits_to_extract: list[str],
    *,
    train_alphas_override: dict[int, float] | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cf5 = generate_cf5_cohorts()
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    id_act = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_void = tok.encode(" VOID", add_special_tokens=False)[0]
    cand_pair = (int(id_act), int(id_void))

    runner = QwenQ2CaterpillarRunner(
        CKPT_ROOT / ckpt_name, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS[ckpt_name]
    )
    H = runner.hidden_size
    U_svd32 = _extract_svd32_bases(runner)  # [24, H, 32]
    U_svd32_t = torch.from_numpy(U_svd32).to(runner.device)  # [24, H, 32]
    sketch_R = torch.from_numpy(make_fixed_sketch(H, 64, seed=2027901)).to(runner.device)  # [H, 64]

    # Verify 0.00e+00 parity on first play of first split
    first_pl = cf5["splits"][splits_to_extract[0]][0]["plays"]["orig"]
    first_chat = f"<|im_start|>user\n{first_pl['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    p0_ids = torch.tensor([tok.encode(first_chat, add_special_tokens=False)], dtype=torch.long)
    parity = runner.verify_zero_drift_parity(p0_ids)
    assert parity == 0.0, f"Hook parity drift: {parity}"
    print(f"[{ckpt_name}] Verified SHA-256 & 0.00e+00 hook parity.", flush=True)

    # Step 1: If `train_alphas_override` not given, measure exact per-layer optimal alpha strictly on `train`!
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    alpha_path = CACHE_DIR / f"train_layer_alphas_{ckpt_name}.json"
    if train_alphas_override is not None:
        layer_alphas = {int(k): float(v) for k, v in train_alphas_override.items()}
    else:
        assert "train" in splits_to_extract, "Must fit per-layer alphas on train first!"
        print(f"[{ckpt_name}] Fitting per-layer optimal scalar alphas strictly on `train`...", flush=True)
        tr_plays = []
        for r in cf5["splits"]["train"]:
            for pk in ("orig", "cf"):
                ch = f"<|im_start|>user\n{r['plays'][pk]['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                tr_plays.append(tok.encode(ch, add_special_tokens=False))
        # Accumulate exact numerator/denominator of alpha* = <Delta_m, Delta_{m-1}> / ||Delta_{m-1}||^2 over train!
        num = {v: 0.0 for v in range(44)}
        den = {v: 0.0 for v in range(44)}
        for s0 in range(0, len(tr_plays), batch_size):
            b_ids, b_mask = _left_pad(tr_plays[s0 : s0 + batch_size], pad_id)
            inp = b_ids.to(runner.device)
            msk = b_mask.to(runner.device)
            h = runner.backbone.model.embed_tokens(inp)
            masks, pos_emb, text_pos = runner._build_masks_and_rope(h, msk, None, None)
            w = msk.float().unsqueeze(-1)
            prev_d: dict[int, torch.Tensor] = {}
            for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                h_in = h
                h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
                delta = h - h_in
                if phys in prev_d:
                    cf, pf = delta.float(), prev_d[phys].float()
                    num[v_idx] += float((cf * pf * w).sum().item())
                    den[v_idx] += float((pf.pow(2) * w).sum().item())
                if 4 <= phys <= 15:
                    prev_d[phys] = delta
        layer_alphas = {v: round(num[v] / max(den[v], 1e-8), 6) for v in range(44) if den[v] > 0.0}
        alpha_path.write_text(json.dumps(layer_alphas, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"  Fitted {len(layer_alphas)} per-layer alphas on train: v24..35={[round(layer_alphas[v], 3) for v in range(24, 36)]}", flush=True)

    # Step 2: Extract each requested split cleanly!
    summary: dict[str, Any] = {
        "schema": "caterpillar_cache_01.extraction_receipt.v1",
        "ckpt_name": ckpt_name,
        "weights_sha256": runner.weights_sha256,
        "hook_zero_drift_parity": parity,
        "extracted_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_layer_alphas": {str(k): v for k, v in sorted(layer_alphas.items())},
        "splits": {},
    }

    K = len(BOUNDARY_VISITS)
    for sp_name in splits_to_extract:
        t_sp = time.perf_counter()
        roots = cf5["splits"][sp_name]
        play_meta: list[dict[str, Any]] = []
        id_lists: list[list[int]] = []
        for r in roots:
            for pk in ("orig", "cf"):
                pl = r["plays"][pk]
                ch = f"<|im_start|>user\n{pl['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ids = tok.encode(ch, add_special_tokens=False)
                id_lists.append(ids)
                play_meta.append({
                    "root_id": r["root_id"],
                    "play_kind": pk,
                    "family": r["family"],
                    "is_false_convergence": bool(r["is_false_convergence_family"]),
                    "gt_label": int(pl["gt_label"]),
                    "seq_len": len(ids),
                })

        N = len(id_lists)
        full_margin = np.zeros(N, dtype=np.float32)
        reuse1_margin = np.zeros((N, K), dtype=np.float32)
        reusea_margin = np.zeros((N, K), dtype=np.float32)
        skip_margin = np.zeros((N, K), dtype=np.float32)
        lens_margin = np.zeros((N, K), dtype=np.float32)
        bpd_raw = np.zeros((N, K, 15), dtype=np.float32)  # first 15 online-causal features (5 probe features appended in Phase 2!)
        bae_sketch = np.zeros((N, K, 128), dtype=np.float32)  # [h_k @ R (64), Delta_stage @ R (64)]
        h_last_all = np.zeros((N, K, H), dtype=np.float16)

        for s0 in range(0, N, batch_size):
            idxs = list(range(s0, min(N, s0 + batch_size)))
            bs = len(idxs)
            b_ids, b_mask = _left_pad([id_lists[i] for i in idxs], pad_id)
            inp = b_ids.to(runner.device)
            msk = b_mask.to(runner.device)
            cands = torch.tensor([list(cand_pair)] * bs, dtype=torch.long, device=runner.device)

            h = runner.backbone.model.embed_tokens(inp)
            masks, pos_emb, text_pos = runner._build_masks_and_rope(h, msk, None, None)

            prev_layer_delta: dict[int, torch.Tensor] = {}
            prev_layer_svd: dict[int, torch.Tensor] = {}
            saved_h_last: dict[int, torch.Tensor] = {}
            cum_path_len = torch.zeros(bs, device=runner.device, dtype=torch.float32)
            h_p4_last: torch.Tensor | None = None

            # Track per-layer cos & err of the stage just executed before each boundary!
            layer_cos_buf: dict[int, torch.Tensor] = {}
            layer_err_buf: dict[int, torch.Tensor] = {}

            for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                h_in = h
                h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
                delta = h - h_in

                if v_idx == 3:
                    h_p4_last = h[:, -1, :].float().clone()
                if v_idx >= 4:
                    cum_path_len = cum_path_len + delta[:, -1, :].float().norm(dim=-1)

                # Per-layer cross-occurrence stats (online-causal: uses ONLY current and prior executed visits!)
                dl_last = delta[:, -1, :].float()
                u_phys = U_svd32_t[phys]  # [H, 32]
                svd_cur = dl_last @ u_phys  # [B, 32]
                prev_svd_before = prev_layer_svd.get(phys)
                if phys in prev_layer_delta:
                    pl_last = prev_layer_delta[phys][:, -1, :].float()
                    nd = dl_last.norm(dim=-1).clamp_min(1e-8)
                    np_ = pl_last.norm(dim=-1).clamp_min(1e-8)
                    layer_cos_buf[v_idx] = (dl_last * pl_last).sum(dim=-1) / (nd * np_)
                    layer_err_buf[v_idx] = (dl_last - pl_last).norm(dim=-1) / nd

                if 4 <= phys <= 15:
                    prev_layer_delta[phys] = delta
                    prev_layer_svd[phys] = svd_cur
                if v_idx in (3, 7, 11, 15, 19, 23, 27, 31):
                    saved_h_last[v_idx] = h[:, -1, :].float().clone()

                # Check if v_idx is one of our 4 online-causal decision boundaries!
                if v_idx in BOUNDARY_VISITS:
                    k = BOUNDARY_VISITS.index(v_idx)
                    h_k_last = h[:, -1, :].float()
                    st_v0, st_v1 = STAGE_RANGE_BEFORE_K[k]
                    h_stage_in_last = saved_h_last[st_v0 - 1]
                    d_stage = h_k_last - h_stage_in_last

                    hk_norm = h_k_last.norm(dim=-1).clamp_min(1e-8)
                    ds_norm = d_stage.norm(dim=-1).clamp_min(1e-8)
                    hp4_norm = h_p4_last.norm(dim=-1).clamp_min(1e-8)
                    disp_from_p4 = (h_k_last - h_p4_last).norm(dim=-1).clamp_min(1e-8)

                    # Feature 0..4: displacement, norm growth, angle, tortuosity
                    f0 = ds_norm / hk_norm
                    f1 = torch.log1p(ds_norm)
                    f2 = hk_norm / hp4_norm
                    f3 = (h_k_last * d_stage).sum(dim=-1) / (hk_norm * ds_norm)
                    f4 = cum_path_len / disp_from_p4

                    # Feature 5..6: input drift & cosine vs prior occurrence of same stage
                    h_prev_occ = saved_h_last[PREV_SAME_STAGE_VISIT_FOR_K[k]]
                    hp_occ_norm = h_prev_occ.norm(dim=-1).clamp_min(1e-8)
                    f5 = (h_k_last - h_prev_occ).norm(dim=-1) / hk_norm
                    f6 = (h_k_last * h_prev_occ).sum(dim=-1) / (hk_norm * hp_occ_norm)

                    # Feature 7..8: mean per-layer cos & err of just-completed stage (or A4_occ1 at k=0)
                    ref_vs = [v for v in range(st_v0, st_v1) if v in layer_cos_buf]
                    if not ref_vs:
                        ref_vs = [8, 9, 10, 11]
                    f7 = torch.stack([layer_cos_buf[v] for v in ref_vs], dim=0).mean(dim=0)
                    f8 = torch.stack([layer_err_buf[v] for v in ref_vs], dim=0).mean(dim=0)

                    # Feature 9..10: SVD-32 physical subspace energy & cross-occ alignment of boundary exit layer
                    f9 = svd_cur.pow(2).sum(dim=-1) / dl_last.pow(2).sum(dim=-1).clamp_min(1e-8)
                    if prev_svd_before is not None:
                        f10 = (svd_cur * prev_svd_before).sum(dim=-1) / (
                            svd_cur.norm(dim=-1).clamp_min(1e-8) * prev_svd_before.norm(dim=-1).clamp_min(1e-8)
                        )
                    else:
                        # At k=0 (v19 = M4_occ0, first occ of phys 15), compare against A4_occ1 exit phys 7
                        f10 = f7.clone()

                    # Feature 11..14: zero-cost boundary logit-lens margin, entropy, delta, flip
                    _, l_m = runner.logit_lens_pair(h[:, -1, :], cands)
                    l_m_np = l_m.cpu().numpy().astype(np.float32)
                    lens_margin[idxs, k] = l_m_np
                    f11 = np.abs(l_m_np)
                    f12 = _binary_entropy_from_margin(l_m_np)
                    if k > 0:
                        prev_lm = lens_margin[idxs, k - 1]
                        f13 = l_m_np - prev_lm
                        f14 = ((l_m_np >= 0) != (prev_lm >= 0)).astype(np.float32)
                    else:
                        f13 = np.zeros(bs, dtype=np.float32)
                        f14 = np.zeros(bs, dtype=np.float32)

                    feats_b = np.stack([
                        f0.cpu().numpy(), f1.cpu().numpy(), f2.cpu().numpy(), f3.cpu().numpy(), f4.cpu().numpy(),
                        f5.cpu().numpy(), f6.cpu().numpy(), f7.cpu().numpy(), f8.cpu().numpy(), f9.cpu().numpy(),
                        f10.cpu().numpy(), f11, f12, f13, f14,
                    ], axis=-1).astype(np.float32)
                    bpd_raw[idxs, k, :] = feats_b

                    # BAE 128d sketch `[h_k @ R, d_stage @ R]`
                    sk_h = (h_k_last @ sketch_R).cpu().numpy()
                    sk_d = (d_stage @ sketch_R).cpu().numpy()
                    bae_sketch[idxs, k, :64] = sk_h
                    bae_sketch[idxs, k, 64:] = sk_d
                    h_last_all[idxs, k, :] = h_k_last.cpu().numpy().astype(np.float16)

                    # LIVE counterfactual tail evaluations at boundary k -> exact Coda `C8`!
                    tail_vs = TAIL_VISITS_BY_K[k]
                    # 1. SKIP_zero: h_entry = h unchanged -> C8
                    skip_margin[idxs, k] = _run_coda_c8_and_readout(runner, h, masks, pos_emb, text_pos, cands)
                    # 2. REUSE_1: add 1.0 * cached_delta[phys] for every visit in tail_vs -> C8
                    h_r1 = h.clone()
                    for tv in tail_vs:
                        h_r1 = h_r1 + prev_layer_delta[Q2_PHYSICAL_ORDER[tv]]
                    reuse1_margin[idxs, k] = _run_coda_c8_and_readout(runner, h_r1, masks, pos_emb, text_pos, cands)
                    # 3. REUSE_a: add train_alpha[tv] * cached_delta[phys] for every visit in tail_vs -> C8
                    h_ra = h.clone()
                    for tv in tail_vs:
                        h_ra = h_ra + (layer_alphas[tv] * prev_layer_delta[Q2_PHYSICAL_ORDER[tv]]).to(h.dtype)
                    reusea_margin[idxs, k] = _run_coda_c8_and_readout(runner, h_ra, masks, pos_emb, text_pos, cands)

            # Final exact 44v readout
            hf_full = runner.backbone.model.norm(h)[:, -1, :].float()
            w_c = runner.lm_head_w[cands].float()
            lg_full = torch.einsum("bh,bch->bc", hf_full, w_c)
            full_margin[idxs] = (lg_full[:, 0] - lg_full[:, 1]).cpu().numpy().astype(np.float32)

        # Save split bank to scratch cache
        bank_path = CACHE_DIR / f"bank_{ckpt_name}_{sp_name}.npz"
        np.savez_compressed(
            bank_path,
            full_margin=full_margin,
            reuse1_margin=reuse1_margin,
            reusea_margin=reusea_margin,
            skip_margin=skip_margin,
            lens_margin=lens_margin,
            bpd_raw=bpd_raw,
            bae_sketch=bae_sketch,
            h_last_all=h_last_all,
        )
        (CACHE_DIR / f"meta_{ckpt_name}_{sp_name}.json").write_text(
            json.dumps(play_meta, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        # Quick summary stats
        gt = np.array([m["gt_label"] for m in play_meta])
        full_p = (full_margin >= 0).astype(int)
        full_acc = float(np.mean(full_p == gt))
        sp_stat: dict[str, Any] = {
            "n_roots": len(roots),
            "n_plays": N,
            "full_44v_acc": round(full_acc, 4),
            "by_family_full_acc": {
                f: round(float(np.mean([int(full_p[i] == gt[i]) for i in range(N) if play_meta[i]["family"] == f])), 4)
                for f in FAMILIES
            },
            "boundary_static_summary": {},
            "elapsed_s": round(time.perf_counter() - t_sp, 2),
        }
        for k, bv in enumerate(BOUNDARY_VISITS):
            sv = 44 - (bv + 1 + 8)
            sp_stat["boundary_static_summary"][f"k{k}_v{bv}_save{sv}v"] = {
                "SKIP_acc": round(float(np.mean((skip_margin[:, k] >= 0) == gt)), 4),
                "SKIP_agr": round(float(np.mean((skip_margin[:, k] >= 0) == full_p)), 4),
                "REUSE1_acc": round(float(np.mean((reuse1_margin[:, k] >= 0) == gt)), 4),
                "REUSE1_agr": round(float(np.mean((reuse1_margin[:, k] >= 0) == full_p)), 4),
                "REUSEa_acc": round(float(np.mean((reusea_margin[:, k] >= 0) == gt)), 4),
                "REUSEa_agr": round(float(np.mean((reusea_margin[:, k] >= 0) == full_p)), 4),
            }
        summary["splits"][sp_name] = sp_stat
        print(f"  [{ckpt_name}:{sp_name}] FULL={full_acc:.4f} ({sp_stat['elapsed_s']:.1f}s) | k1(-12v) SKIP={sp_stat['boundary_static_summary']['k1_v23_save12v']['SKIP_acc']:.3f} REUSE1={sp_stat['boundary_static_summary']['k1_v23_save12v']['REUSE1_acc']:.3f} REUSEa={sp_stat['boundary_static_summary']['k1_v23_save12v']['REUSEa_acc']:.3f}", flush=True)

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(splits_to_extract)
    (rec_dir / f"extraction_{ckpt_name}_{tag}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"=== [{ckpt_name}] Extraction ({tag}) DONE in {time.perf_counter() - t0:.1f}s ===", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["100M_Q2_ord", "30M_Q2_ord"])
    ap.add_argument("--splits", nargs="+", default=["train", "cal", "dev"])
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    # Enforce strict seal: refuse `confirm` unless frozen_caterpillar_gates.json ALREADY exists!
    if "confirm" in args.splits:
        gate_file = SCRIPT_DIR / "receipts" / "frozen_caterpillar_gates.json"
        if not gate_file.is_file():
            raise RuntimeError("SEAL VIOLATION BLOCKED: cannot extract `confirm` before `frozen_caterpillar_gates.json` is locked!")

    for ck in args.ckpts:
        alpha_file = CACHE_DIR / f"train_layer_alphas_{ck}.json"
        override = json.loads(alpha_file.read_text(encoding="utf-8")) if ("train" not in args.splits and alpha_file.is_file()) else None
        extract_splits_for_checkpoint(ck, args.splits, train_alphas_override=override, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
