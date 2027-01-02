#!/usr/bin/env python3
"""BD-EXIT-04 Phase 1: Extract Train/Cal Reuse Physics, Counterfactual Tails & Multi-Token Cal (`0` test access!).

Strictly extracts ONLY `train` (`96` roots / `192` plays), `cal` (`72` roots / `144` plays), and
`mt_cal` (`36` cal roots / `72` unforced multi-token JSON plays) for `30m_q1_ord` and `30m_q2_ord`.
Saves compact `.npz` banks outside git (`--cache-dir`). NEVER touches `fresh04_st_test` or `fresh04_mt_test`!
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_04.caterpillar_runner import (  # noqa: E402
    QwenLoopedCaterpillarRunner,
    VisitIndexedHybridCache,
)
from bd_exit_04.cohorts import (  # noqa: E402
    ALL_MT_FAMILIES,
    build_train_cal_cohorts,
    score_multitoken_json,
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


@torch.inference_mode()
def _fit_train_layer_alphas(
    runner: QwenLoopedCaterpillarRunner,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int = 8,
) -> dict[int, float]:
    """Fit exact per-layer optimal scalar `alpha_v = <Delta_v, Delta_prev> / ||Delta_prev||^2` strictly on `train`."""
    num = {v: 0.0 for v in range(44)}
    den = {v: 0.0 for v in range(44)}
    for s0 in range(0, len(id_lists), batch_size):
        b_ids, b_mask = _left_pad(id_lists[s0 : s0 + batch_size], pad_id)
        inp = b_ids.to(runner.device)
        msk = b_mask.to(runner.device)
        h = runner.backbone.model.embed_tokens(inp)
        masks, pos_emb, text_pos = runner.build_masks_and_rope(h, msk, None, None)
        w = msk.float().unsqueeze(-1)
        prev_d: dict[int, torch.Tensor] = {}
        for v_idx, phys in enumerate(runner.order):
            h_in = h
            h = runner.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
            delta = h - h_in
            if phys in prev_d:
                cf, pf = delta.float(), prev_d[phys].float()
                num[v_idx] += float((cf * pf * w).sum().item())
                den[v_idx] += float((pf.pow(2) * w).sum().item())
            if 4 <= phys <= 15:
                prev_d[phys] = delta
    return {v: round(num[v] / max(den[v], 1e-8), 6) for v in range(44) if den[v] > 0.0}


@torch.inference_mode()
def _extract_single_token_split(
    runner: QwenLoopedCaterpillarRunner,
    plays: list[dict[str, Any]],
    tok: Any,
    layer_alphas: dict[int, float],
    cache_dir: Path,
    sp_name: str,
) -> dict[str, Any]:
    """Extract exact boundary hidden states, BPD reuse scalars, and counterfactual tail outcomes (`skip`, `reuse_1`, `reuse_a`)."""
    t0 = time.perf_counter()
    ladder = runner.ladder
    K = len(ladder) - 1
    dec_by_visit = {int(d["decision_visit"]): d for d in ladder[:K]}
    N = len(plays)
    H = runner.hidden_size

    h_last_dec = np.zeros((N, K, H), dtype=np.float32)
    bpd_scalars = np.zeros((N, K, 2), dtype=np.float32)  # [cos_prev_layer_stage, in_drift_rel]
    pred_full = np.zeros(N, dtype=np.int8)
    correct_full = np.zeros(N, dtype=np.int8)
    pred_skip = np.zeros((N, K), dtype=np.int8)
    correct_skip = np.zeros((N, K), dtype=np.int8)
    pred_reuse1 = np.zeros((N, K), dtype=np.int8)
    correct_reuse1 = np.zeros((N, K), dtype=np.int8)
    pred_reusea = np.zeros((N, K), dtype=np.int8)
    correct_reusea = np.zeros((N, K), dtype=np.int8)
    gt_idx_arr = np.zeros(N, dtype=np.int8)
    n_cands_arr = np.zeros(N, dtype=np.int8)
    seq_len_arr = np.zeros(N, dtype=np.int32)
    meta_plays: list[dict[str, Any]] = []

    for i, p in enumerate(plays):
        ids = tok.encode(p["prompt"], add_special_tokens=bool(p["add_special_tokens"]))
        cands = []
        for cs in p["cand_strs"]:
            ci = tok.encode(cs, add_special_tokens=False)
            assert len(ci) == 1
            cands.append(int(ci[0]))
        gt = int(p["gold_cand_idx"])
        gt_idx_arr[i] = gt
        n_cands_arr[i] = len(cands)
        seq_len_arr[i] = len(ids)

        inp = torch.tensor([ids], dtype=torch.long, device=runner.device)
        h = runner.backbone.model.embed_tokens(inp)
        masks, pos_emb, text_pos = runner.build_masks_and_rope(h, None, None, None)

        cached_delta: dict[int, torch.Tensor] = {}
        cached_h_in_last: dict[int, torch.Tensor] = {}
        stage_cos_accum: list[float] = []
        stage_drift_accum: list[float] = []

        for v_idx, phys in enumerate(runner.order):
            h_in = h
            h = runner.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
            delta = h - h_in
            if 4 <= phys <= 15:
                if phys in cached_delta:
                    dl = delta[0, -1].float()
                    pl = cached_delta[phys][0, -1].float()
                    cs = float((torch.dot(dl, pl) / (dl.norm().clamp_min(1e-8) * pl.norm().clamp_min(1e-8))).item())
                    hi_l = h_in[0, -1].float()
                    hp_l = cached_h_in_last[phys]
                    dr = float(((hi_l - hp_l).norm() / hi_l.norm().clamp_min(1e-8)).item())
                    stage_cos_accum.append(cs)
                    stage_drift_accum.append(dr)
                cached_delta[phys] = delta
                cached_h_in_last[phys] = h_in[0, -1].float()

            dec = dec_by_visit.get(v_idx)
            if dec is not None:
                s = int(dec["step"])
                h_last_dec[i, s] = h[0, -1].float().cpu().numpy()
                bpd_scalars[i, s, 0] = float(np.mean(stage_cos_accum)) if stage_cos_accum else 0.0
                bpd_scalars[i, s, 1] = float(np.mean(stage_drift_accum)) if stage_drift_accum else 1.0
                stage_cos_accum.clear()
                stage_drift_accum.clear()

                bset = set(dec["bypass_visits"])
                for mode, p_arr, c_arr in (
                    ("skip", pred_skip, correct_skip),
                    ("reuse_1", pred_reuse1, correct_reuse1),
                    ("reuse_a", pred_reusea, correct_reusea),
                ):
                    h_t, _ = runner.run_tail_from_boundary(
                        h, v_idx + 1, bset, cached_delta, mode, layer_alphas, masks, pos_emb, text_pos, cache=None
                    )
                    lg_t = runner.readout_cands(h_t[0, -1], cands)
                    pr = int(torch.argmax(lg_t).item())
                    p_arr[i, s] = pr
                    c_arr[i, s] = int(pr == gt)

        lg_f = runner.readout_cands(h[0, -1], cands)
        pf = int(torch.argmax(lg_f).item())
        pred_full[i] = pf
        correct_full[i] = int(pf == gt)
        meta_plays.append({
            "play_id": p["play_id"],
            "root_id": p["root_id"],
            "family": p["family"],
            "style": p["style"],
            "n_cands": len(cands),
            "seq_len": len(ids),
            "gt_idx": gt,
        })

    np.savez_compressed(
        cache_dir / f"{runner.arm_name}_st_{sp_name}.npz",
        h_last_dec=h_last_dec,
        bpd_scalars=bpd_scalars,
        pred_full=pred_full,
        correct_full=correct_full,
        pred_skip=pred_skip,
        correct_skip=correct_skip,
        pred_reuse1=pred_reuse1,
        correct_reuse1=correct_reuse1,
        pred_reusea=pred_reusea,
        correct_reusea=correct_reusea,
        gt_idx=gt_idx_arr,
        n_cands=n_cands_arr,
        seq_len=seq_len_arr,
    )
    (cache_dir / f"{runner.arm_name}_st_{sp_name}_meta.json").write_text(
        json.dumps({"plays": meta_plays}, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    summary = {
        "n_plays": N,
        "full_acc": round(float(correct_full.mean()), 5),
        "skip_acc_by_k": [round(float(correct_skip[:, s].mean()), 4) for s in range(K)],
        "reuse1_acc_by_k": [round(float(correct_reuse1[:, s].mean()), 4) for s in range(K)],
        "reusea_acc_by_k": [round(float(correct_reusea[:, s].mean()), 4) for s in range(K)],
        "reuse1_agr_by_k": [round(float((pred_reuse1[:, s] == pred_full).mean()), 4) for s in range(K)],
        "reusea_agr_by_k": [round(float((pred_reusea[:, s] == pred_full).mean()), 4) for s in range(K)],
        "skip_agr_by_k": [round(float((pred_skip[:, s] == pred_full).mean()), 4) for s in range(K)],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  [{runner.arm_name} st/{sp_name}] full={summary['full_acc']*100:.1f}% | reuse1_acc={summary['reuse1_acc_by_k']} | reusea_acc={summary['reusea_acc_by_k']} | skip_acc={summary['skip_acc_by_k']} ({summary['elapsed_s']}s)", flush=True)
    return summary


@torch.inference_mode()
def _batched_greedy_decode_plan(
    runner: QwenLoopedCaterpillarRunner,
    id_lists: list[list[int]],
    pad_id: int,
    eos_ids: set[int],
    bypass_set: set[int],
    tail_mode: str,
    layer_alphas: dict[int, float],
    max_new_tokens: int = 40,
    batch_size: int = 8,
    capture_prefill_boundaries: bool = False,
) -> tuple[list[list[int]], np.ndarray | None, np.ndarray | None]:
    """Batched exact autoregressive greedy decode with VisitIndexedHybridCache using `mt_ladder` (`M4_1`-protected)."""
    ladder = runner.mt_ladder
    K = len(ladder) - 1
    dec_by_visit = {int(d["decision_visit"]): d for d in ladder[:K]}
    N = len(id_lists)
    H = runner.hidden_size
    h_dec_all = np.zeros((N, K, H), dtype=np.float32) if capture_prefill_boundaries else None
    bpd_all = np.zeros((N, K, 2), dtype=np.float32) if capture_prefill_boundaries else None
    out_tokens: list[list[int]] = []

    for s0 in range(0, N, batch_size):
        chunk = id_lists[s0 : s0 + batch_size]
        bs = len(chunk)
        b_ids, b_mask = _left_pad(chunk, pad_id)
        inp = b_ids.to(runner.device)
        msk = b_mask.to(runner.device)
        cache = VisitIndexedHybridCache(runner.order, runner.layer_types)

        cur_ids = inp
        cur_mask = msk
        finished = torch.zeros(bs, dtype=torch.bool, device=runner.device)
        gen_cols: list[torch.Tensor] = []

        for step in range(max_new_tokens):
            h = runner.backbone.model.embed_tokens(cur_ids)
            masks, pos_emb, text_pos = runner.build_masks_and_rope(h, cur_mask, None, cache)
            cd: dict[int, torch.Tensor] = {}
            ch_in: dict[int, torch.Tensor] = {}
            cos_acc: list[np.ndarray] = []
            dr_acc: list[np.ndarray] = []

            for v_idx, phys in enumerate(runner.order):
                if v_idx in bypass_set:
                    if tail_mode == "reuse_1":
                        h = h + cd[phys]
                    elif tail_mode == "reuse_a":
                        a = layer_alphas.get(v_idx, 1.0)
                        h = h + (a * cd[phys]).to(h.dtype)
                    elif tail_mode == "skip":
                        pass
                    else:
                        raise ValueError(tail_mode)
                else:
                    h_in = h
                    h = runner.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=cache, v_idx=v_idx)
                    if 4 <= phys <= 15:
                        delta = h - h_in
                        if step == 0 and capture_prefill_boundaries and phys in cd:
                            dl = delta[:, -1, :].float()
                            pl = cd[phys][:, -1, :].float()
                            cs = (dl * pl).sum(-1) / (dl.norm(dim=-1).clamp_min(1e-8) * pl.norm(dim=-1).clamp_min(1e-8))
                            hi_l = h_in[:, -1, :].float()
                            hp_l = ch_in[phys]
                            dr = (hi_l - hp_l).norm(dim=-1) / hi_l.norm(dim=-1).clamp_min(1e-8)
                            cos_acc.append(cs.cpu().numpy())
                            dr_acc.append(dr.cpu().numpy())
                        cd[phys] = delta
                        if step == 0 and capture_prefill_boundaries:
                            ch_in[phys] = h_in[:, -1, :].float()

                if step == 0 and capture_prefill_boundaries and v_idx in dec_by_visit:
                    sk = int(dec_by_visit[v_idx]["step"])
                    assert h_dec_all is not None and bpd_all is not None
                    h_dec_all[s0 : s0 + bs, sk] = h[:, -1, :].float().cpu().numpy()
                    bpd_all[s0 : s0 + bs, sk, 0] = np.mean(cos_acc, axis=0) if cos_acc else 0.0
                    bpd_all[s0 : s0 + bs, sk, 1] = np.mean(dr_acc, axis=0) if dr_acc else 1.0
                    cos_acc.clear()
                    dr_acc.clear()

            lg = runner.backbone.lm_head(runner.backbone.model.norm(h)[:, -1, :]).float()
            nxt = torch.argmax(lg, dim=-1)
            gen_cols.append(nxt)
            is_eos = torch.zeros_like(finished)
            for eid in eos_ids:
                is_eos |= (nxt == eid)
            finished |= is_eos
            if bool(finished.all().item()):
                break
            cur_ids = nxt.unsqueeze(1)
            cur_mask = torch.cat([cur_mask, torch.ones((bs, 1), dtype=cur_mask.dtype, device=runner.device)], dim=1)

        mat = torch.stack(gen_cols, dim=1).cpu().tolist()
        for row in mat:
            cut = next((idx for idx, t in enumerate(row) if t in eos_ids), len(row))
            out_tokens.append(row[:cut])

    return out_tokens, h_dec_all, bpd_all


@torch.inference_mode()
def _extract_mt_split(
    runner: QwenLoopedCaterpillarRunner,
    mt_plays: list[dict[str, Any]],
    tok: Any,
    layer_alphas: dict[int, float],
    cache_dir: Path,
    sp_name: str,
) -> dict[str, Any]:
    """Extract unforced multi-token JSON generation outcomes across full_44v and all K `mt_ladder` boundaries."""
    t0 = time.perf_counter()
    ladder = runner.mt_ladder
    K = len(ladder) - 1
    N = len(mt_plays)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    for special in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(special)
        if tid is not None and tid >= 0:
            eos_ids.add(int(tid))

    id_lists = [tok.encode(p["prompt"], add_special_tokens=False) for p in mt_plays]

    # 1. Full 44v exact + capture prefill boundary states!
    full_toks, h_dec, bpd_sc = _batched_greedy_decode_plan(
        runner, id_lists, pad_id, eos_ids, set(), "skip", layer_alphas,
        max_new_tokens=40, batch_size=8, capture_prefill_boundaries=True,
    )
    full_txts = [tok.decode(t, skip_special_tokens=True) for t in full_toks]
    full_scores = [score_multitoken_json(tx, p) for tx, p in zip(full_txts, mt_plays)]
    exact_full = np.array([s["exact_match"] for s in full_scores], dtype=np.int8)
    valid_full = np.array([s["json_valid"] for s in full_scores], dtype=np.int8)

    exact_skip = np.zeros((N, K), dtype=np.int8)
    exact_reuse1 = np.zeros((N, K), dtype=np.int8)
    exact_reusea = np.zeros((N, K), dtype=np.int8)
    agr_skip = np.zeros((N, K), dtype=np.int8)
    agr_reuse1 = np.zeros((N, K), dtype=np.int8)
    agr_reusea = np.zeros((N, K), dtype=np.int8)

    for s in range(K):
        bset = set(ladder[s]["bypass_visits"])
        for mode, ex_arr, ag_arr in (
            ("skip", exact_skip, agr_skip),
            ("reuse_1", exact_reuse1, agr_reuse1),
            ("reuse_a", exact_reusea, agr_reusea),
        ):
            toks_m, _, _ = _batched_greedy_decode_plan(
                runner, id_lists, pad_id, eos_ids, bset, mode, layer_alphas,
                max_new_tokens=40, batch_size=8, capture_prefill_boundaries=False,
            )
            txts_m = [tok.decode(t, skip_special_tokens=True) for t in toks_m]
            for i, (tx, p) in enumerate(zip(txts_m, mt_plays)):
                ex_arr[i, s] = score_multitoken_json(tx, p)["exact_match"]
                ag_arr[i, s] = int(tx.strip() == full_txts[i].strip())

    assert h_dec is not None and bpd_sc is not None
    np.savez_compressed(
        cache_dir / f"{runner.arm_name}_{sp_name}.npz",
        h_last_dec=h_dec,
        bpd_scalars=bpd_sc,
        exact_full=exact_full,
        valid_full=valid_full,
        exact_skip=exact_skip,
        exact_reuse1=exact_reuse1,
        exact_reusea=exact_reusea,
        agr_skip=agr_skip,
        agr_reuse1=agr_reuse1,
        agr_reusea=agr_reusea,
    )
    meta_mt = [
        {"play_id": p["play_id"], "root_id": p["root_id"], "family": p["family"], "style": p["style"], "seq_len": len(id_lists[i])}
        for i, p in enumerate(mt_plays)
    ]
    (cache_dir / f"{runner.arm_name}_{sp_name}_meta.json").write_text(
        json.dumps({"plays": meta_mt}, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    per_fam_full = {}
    for fam in ALL_MT_FAMILIES:
        idx = [i for i, p in enumerate(mt_plays) if p["family"] == fam]
        per_fam_full[fam] = round(float(exact_full[idx].mean()), 4)

    summary = {
        "n_plays": N,
        "full_exact_json": round(float(exact_full.mean()), 5),
        "full_valid_json": round(float(valid_full.mean()), 5),
        "per_fam_full_exact": per_fam_full,
        "skip_exact_by_k": [round(float(exact_skip[:, s].mean()), 4) for s in range(K)],
        "reuse1_exact_by_k": [round(float(exact_reuse1[:, s].mean()), 4) for s in range(K)],
        "reusea_exact_by_k": [round(float(exact_reusea[:, s].mean()), 4) for s in range(K)],
        "skip_agr_by_k": [round(float(agr_skip[:, s].mean()), 4) for s in range(K)],
        "reuse1_agr_by_k": [round(float(agr_reuse1[:, s].mean()), 4) for s in range(K)],
        "reusea_agr_by_k": [round(float(agr_reusea[:, s].mean()), 4) for s in range(K)],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  [{runner.arm_name} {sp_name}] full_exact={summary['full_exact_json']*100:.1f}% ({per_fam_full}) | reuse1={summary['reuse1_exact_by_k']} | reusea={summary['reusea_exact_by_k']} | skip={summary['skip_exact_by_k']} ({summary['elapsed_s']}s)", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--receipts-dir", type=Path, default=ROOT / "receipts")
    ap.add_argument("--arms", nargs="+", default=["30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--skip-st-existing", action="store_true")
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.receipts_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cohorts = build_train_cal_cohorts(tok)

    for arm in args.arms:
        t_arm = time.perf_counter()
        runner = QwenLoopedCaterpillarRunner(arm, args.models_root / arm, device="cuda")
        p0 = cohorts["splits"]["train"][0]
        p0_ids = torch.tensor([tok.encode(p0["prompt"], add_special_tokens=bool(p0["add_special_tokens"]))], dtype=torch.long)
        parity = runner.verify_zero_drift_parity(p0_ids)
        assert parity == 0.0, f"Hook parity drift on {arm}: {parity}"
        print(f"[{arm}] SHA={runner.weights_sha256[:16]} hook_parity={parity:.2e}", flush=True)

        alpha_p = args.cache_dir / f"{arm}_train_layer_alphas.json"
        if args.skip_st_existing and alpha_p.exists() and (args.cache_dir / f"{arm}_st_train.npz").exists() and (args.cache_dir / f"{arm}_st_cal.npz").exists():
            layer_alphas = {int(k): float(v) for k, v in json.loads(alpha_p.read_text(encoding="utf-8")).items()}
            prev_rec = json.loads((args.receipts_dir / f"extract_train_cal_{arm}.json").read_text(encoding="utf-8"))
            st_tr, st_ca = prev_rec["st_train"], prev_rec["st_cal"]
            print(f"  [{arm}] Reusing verified existing st_train/st_cal + train_layer_alphas", flush=True)
        else:
            tr_ids = [tok.encode(p["prompt"], add_special_tokens=bool(p["add_special_tokens"])) for p in cohorts["splits"]["train"]]
            layer_alphas = _fit_train_layer_alphas(runner, tr_ids, pad_id, batch_size=8)
            alpha_p.write_text(
                json.dumps({str(k): v for k, v in sorted(layer_alphas.items())}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            st_tr = _extract_single_token_split(runner, cohorts["splits"]["train"], tok, layer_alphas, args.cache_dir, "train")
            st_ca = _extract_single_token_split(runner, cohorts["splits"]["cal"], tok, layer_alphas, args.cache_dir, "cal")

        mt_tr = _extract_mt_split(runner, cohorts["splits"]["mt_train"], tok, layer_alphas, args.cache_dir, "mt_train")
        mt_ca = _extract_mt_split(runner, cohorts["splits"]["mt_cal"], tok, layer_alphas, args.cache_dir, "mt_cal")

        w_after = runner.verify_weights_unchanged()
        assert w_after == runner.weights_sha256
        runner.close()

        rec = {
            "schema": "bd-exit-04-train-cal-extract-v2",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "arm": arm,
            "weights_sha256": w_after,
            "hook_zero_drift_parity": parity,
            "train_layer_alphas": {str(k): v for k, v in sorted(layer_alphas.items())},
            "st_train": st_tr,
            "st_cal": st_ca,
            "mt_train": mt_tr,
            "mt_cal": mt_ca,
            "elapsed_s": round(time.perf_counter() - t_arm, 2),
        }
        (args.receipts_dir / f"extract_train_cal_{arm}.json").write_text(
            json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
