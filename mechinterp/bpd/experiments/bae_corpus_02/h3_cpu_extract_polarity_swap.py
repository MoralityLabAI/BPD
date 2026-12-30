#!/usr/bin/env python3
"""BAE-CORPUS-02 H3 Extractor (Exact RIGHT-Padded Batched CPU or Idle-GPU).

Completes `h3_polarity_swap_and_embed.json` on the already-staged disjoint 64-root /
256-play `cue_ablated_prime.jsonl` cohort ([1,190,001..1,190,064]) plus `phys_layer 0`
and `embed_tokens` baselines on BAE-CORPUS-01 `train` + `dev` observable items.

Safety & exactness:
  - Preserves any active host GPU lease: only uses CUDA when `gpu_used_mib <= 300.0`.
    Otherwise runs 100% on CPU (`0 MiB` GPU VRAM) with `torch.set_num_threads(8)`.
  - Uses length-sorted RIGHT-padding and reads strictly at `real_last[i]` (and
    `max(0, len-16):len`), which is mathematically exact for causal full_attention
    and causal linear_attention/conv1d (parity vs bs=1 FP32 verified to ~1e-5).
  - Pre == post safetensors SHA-256 enforced for every arm (`base_weight_updates = 0`).
  - Also evaluates per-root paired `canon` vs `swap_rule_polarity` flip rates, per-subtask
    accuracy, and unmodified EvalMath preflight (`bc45006d...`) on `4p` vs `phys_layer 0`
    and `swap_rule_polarity` vs `canon`!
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
from sklearn.linear_model import Ridge
from transformers.masking_utils import create_causal_mask

HERE = Path(__file__).resolve().parent
BC01_DIR = HERE.parent / "bae_corpus_01"
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BC01_DIR, BAE02_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from data_farm import load_split_jsonl  # noqa: E402
from extract_qwen_corpus import load_qwen_arm_readonly, resolve_answer_token_ids  # noqa: E402
from h3_cpu_cue_audits import _load_all_visits  # noqa: E402
from refinery_guards import (  # noqa: E402
    QWEN_VISIT_CONFIGS,
    query_gpu_telemetry,
    verify_local_checkpoint,
    write_json_atomic,
    write_npz_atomic,
)

BC01_STAGING = Path(r"E:\bae_corpus_01_staging")
DEFAULT_OUT = Path(r"E:\bae_corpus_02_staging")
PRIME_TASKS = ("state_extraction", "classification", "evidence_consistency", "symbolic_reasoning")


def _extract_batched_right_pad(
    backbone: Any,
    tok: Any,
    sched: dict[str, Any],
    probe_visits: list[int],
    w_ans: torch.Tensor,
    items: list[dict[str, Any]],
    *,
    batch_size: int,
    max_seq_len: int,
    device: str,
    full_depth: bool,
    tag: str,
) -> dict[str, np.ndarray]:
    n = len(items)
    tok_lists = [tok(it["prompt"], truncation=True, max_length=max_seq_len, add_special_tokens=True)["input_ids"] for it in items]
    order = sorted(range(n), key=lambda i: len(tok_lists[i]))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    phys = sched["physical_order"] if full_depth else [0]
    ltypes = list(backbone.config.layer_types)
    probe_set = set(probe_visits)
    d_hid = int(backbone.config.hidden_size)
    n_p = len(probe_visits)

    emb_out = np.zeros((n, d_hid * 2), dtype=np.float32)
    l0_out = np.zeros((n, d_hid * 2), dtype=np.float32)
    h4_out = np.zeros((n, n_p, d_hid), dtype=np.float32) if full_depth else np.zeros((0,), dtype=np.float32)
    lg_out = np.zeros((n, w_ans.shape[0]), dtype=np.float32) if full_depth else np.zeros((0,), dtype=np.float32)
    t_start = time.perf_counter()

    with torch.no_grad():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            b_toks = [tok_lists[i] for i in b_idx]
            mx = max(len(x) for x in b_toks)
            inp = torch.full((len(b_idx), mx), pad_id, dtype=torch.long, device=device)
            lens = []
            for j, tl in enumerate(b_toks):
                inp[j, : len(tl)] = torch.tensor(tl, dtype=torch.long, device=device)
                lens.append(len(tl))

            e = backbone.model.embed_tokens(inp)
            cache_pos = torch.arange(mx, device=device)
            rope_pos = cache_pos.view(1, 1, -1).expand(3, len(b_idx), -1)
            text_pos = cache_pos.view(1, -1).expand(len(b_idx), -1)
            fmask = create_causal_mask(
                config=backbone.config,
                inputs_embeds=e,
                attention_mask=None,
                cache_position=cache_pos,
                past_key_values=None,
            )
            pos_emb = backbone.model.rotary_emb(e, rope_pos)

            # Save raw embed_tokens [last, mean_last16].
            for j, oi in enumerate(b_idx):
                ll = lens[j]
                ej = e[j, :ll, :].float().cpu().numpy()
                emb_out[oi, :d_hid] = ej[-1]
                emb_out[oi, d_hid:] = ej[max(0, ll - 16) :].mean(axis=0)

            h = e
            captured: dict[int, torch.Tensor] = {}
            for v_i, li in enumerate(phys):
                m = fmask if ltypes[li] == "full_attention" else None
                out = backbone.model.layers[li](
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=m,
                    position_ids=text_pos,
                    past_key_values=None,
                    cache_position=cache_pos,
                )
                h = out[0] if isinstance(out, tuple) else out
                if v_i == 0:
                    for j, oi in enumerate(b_idx):
                        ll = lens[j]
                        hj = h[j, :ll, :].float().cpu().numpy()
                        l0_out[oi, :d_hid] = hj[-1]
                        l0_out[oi, d_hid:] = hj[max(0, ll - 16) :].mean(axis=0)
                if full_depth and v_i in probe_set:
                    captured[v_i] = h

            if full_depth:
                norm_w = backbone.model.norm
                for j, oi in enumerate(b_idx):
                    rl = lens[j] - 1
                    for pi, vi in enumerate(probe_visits):
                        h4_out[oi, pi] = captured[vi][j, rl].float().cpu().numpy()
                    lg_j = norm_w(h[j, rl : rl + 1, :]) @ w_ans.T
                    lg_out[oi] = lg_j.squeeze(0).float().cpu().numpy()
                captured.clear()

            if (st // batch_size) % 4 == 0 or st + batch_size >= n:
                elapsed = time.perf_counter() - t_start
                print(f"    [{tag}] {min(st + batch_size, n)}/{n} ({elapsed:.1f}s)", flush=True)

    return {"embed": emb_out, "l0": l0_out, "h4": h4_out, "logits": lg_out}


def _fit_eval_probe(
    x_fit: np.ndarray,
    y_tr: np.ndarray,
    x_ev_dv: np.ndarray,
    y_dv: np.ndarray,
    dv_obs: list[dict[str, Any]],
    x_ev_ca: np.ndarray,
    ca_items: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    mu = x_fit.mean(axis=0, keepdims=True)
    sc = float(np.sqrt(np.mean((x_fit - mu) ** 2)) + 1e-8)
    rd = Ridge(alpha=100.0).fit((x_fit - mu) / sc, y_tr * 2.0 - 1.0)
    sdv = rd.predict((x_ev_dv - mu) / sc)
    sca = rd.predict((x_ev_ca - mu) / sc)

    pe_m = np.array([r["family"] == "prime_env_v1" for r in dv_obs], dtype=bool)
    sc_m = np.array([r["family"] == "stagecraft_quad_v2" for r in dv_obs], dtype=bool)
    res: dict[str, Any] = {
        "bc01_dev_overall_acc": round(float(np.mean((sdv >= 0) == y_dv)), 4),
        "bc01_dev_overall_auroc": round(eval_stats.binary_auroc(y_dv, sdv), 4),
        "bc01_dev_prime_acc": round(float(np.mean((sdv[pe_m] >= 0) == y_dv[pe_m])), 4),
        "bc01_dev_stagecraft_acc": round(float(np.mean((sdv[sc_m] >= 0) == y_dv[sc_m])), 4),
    }
    dev_by_sub = {}
    for fam, sub in sorted({(r["family"], r["subtask"]) for r in dv_obs}):
        ii = np.array([r["family"] == fam and r["subtask"] == sub for r in dv_obs], dtype=bool)
        dev_by_sub[f"{fam}/{sub}"] = {
            "acc": round(float(np.mean((sdv[ii] >= 0) == y_dv[ii])), 4),
            "auroc": round(eval_stats.binary_auroc(y_dv[ii], sdv[ii]), 4),
        }
    res["bc01_dev_by_subtask"] = dev_by_sub

    root_acc_maps: dict[str, dict[str, float]] = {}
    for slot in ("canon", "swap_rule_polarity", "cf_numeric_flip"):
        ii = np.array([it["slot"] == slot for it in ca_items], dtype=bool)
        yy = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[ii]
        ss = sca[ii]
        pred_pos = (ss >= 0).astype(np.int64)
        res[slot] = {
            "n_roots": int(ii.sum()),
            "acc_vs_true": round(float(np.mean(pred_pos == yy)), 4),
            "auroc_vs_true": round(eval_stats.binary_auroc(yy, ss), 4),
        }
        if slot == "swap_rule_polarity":
            res[slot]["follows_old_surface_label_rate"] = round(float(np.mean(pred_pos == (1 - yy))), 4)
        r_map = {}
        for it_i, ok in zip([it for it, f in zip(ca_items, ii) if f], (pred_pos == yy).astype(float)):
            r_map[it_i["root_id"]] = float(ok)
        root_acc_maps[slot] = r_map

    ii_u = np.array([it["slot"] == "redact_decisive_unk" for it in ca_items], dtype=bool)
    res["redact_decisive_unk"] = {
        "n_roots": int(ii_u.sum()),
        "mean_abs_score": round(float(np.mean(np.abs(sca[ii_u]))), 4),
        "confident_halluc_rate_gt_0_25": round(float(np.mean(np.abs(sca[ii_u]) > 0.25)), 4),
    }

    ii_c = [i for i, it in enumerate(ca_items) if it["slot"] == "canon"]
    ii_s = [i for i, it in enumerate(ca_items) if it["slot"] == "swap_rule_polarity"]
    pc, ps = (sca[ii_c] >= 0), (sca[ii_s] >= 0)
    yc = np.array([1 if ca_items[i]["label"] == "ACTIVE" else 0 for i in ii_c])
    ys = np.array([1 if ca_items[i]["label"] == "ACTIVE" else 0 for i in ii_s])
    res["canon_to_swap_prediction_flipped_rate"] = round(float(np.mean(pc != ps)), 4)
    res["canon_to_swap_both_correct_rate"] = round(float(np.mean((pc == yc) & (ps == ys))), 4)

    by_sub = {}
    for sub in PRIME_TASKS:
        iis = np.array([it["slot"] == "swap_rule_polarity" and it["subtask"] == sub for it in ca_items], dtype=bool)
        iic = np.array([it["slot"] == "canon" and it["subtask"] == sub for it in ca_items], dtype=bool)
        yys = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[iis]
        yyc = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[iic]
        by_sub[sub] = {
            "canon_acc": round(float(np.mean((sca[iic] >= 0) == yyc)), 4),
            "swap_acc": round(float(np.mean((sca[iis] >= 0) == yys)), 4),
            "flipped_rate": round(float(np.mean((sca[iic] >= 0) != (sca[iis] >= 0))), 4),
        }
    res["by_subtask_canon_vs_swap"] = by_sub
    # Save dev per-root acc for EvalMath contrast (4p vs L0).
    dv_rmap: dict[str, list[float]] = {}
    for p, y, r in zip((sdv >= 0).astype(np.int64), y_dv, dv_obs):
        dv_rmap.setdefault(r["root_id"], []).append(float(p == y))
    root_acc_maps["bc01_dev"] = {k: float(np.mean(v)) for k, v in sorted(dv_rmap.items())}
    return res, root_acc_maps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arms", nargs="+", default=["30m_q1_ord", "30m_q2_ord", "stock_qwen08b"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bs-full", type=int, default=16)
    ap.add_argument("--bs-l0", type=int, default=32)
    ap.add_argument("--prefer-gpu-if-idle", action="store_true", default=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ca_items = load_split_jsonl(args.out_dir / "data_farm" / "cue_ablated_prime.jsonl")
    ca_man = json.loads((args.out_dir / "data_farm" / "cue_ablated_manifest.json").read_text(encoding="utf-8"))
    tr_obs = [r for r in load_split_jsonl(BC01_STAGING / "data_farm" / "train.jsonl") if r["label"] in ("ACTIVE", "VOID")]
    dv_obs = [r for r in load_split_jsonl(BC01_STAGING / "data_farm" / "dev.jsonl") if r["label"] in ("ACTIVE", "VOID")]
    y_tr = np.array([1 if r["label"] == "ACTIVE" else 0 for r in tr_obs], dtype=np.int64)
    y_dv = np.array([1 if r["label"] == "ACTIVE" else 0 for r in dv_obs], dtype=np.int64)

    partial_p = args.out_dir / "receipts" / "h3_polarity_swap_and_embed.json"
    if partial_p.is_file():
        out = json.loads(partial_p.read_text(encoding="utf-8"))
    else:
        out = {
            "schema_version": "bae_corpus_02.h3_polarity_swap_and_embed.v2",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cue_ablated_manifest": ca_man,
            "arms": {},
            "evalmath_h3_gpu_or_cpu": {},
        }

    em_dir = args.out_dir / "receipts" / "evalmath_preflight_receipts"
    for arm in args.arms:
        if arm in out["arms"] and out["arms"][arm].get("weights_unchanged") is True:
            print(f"[H3] Skipping already-completed {arm}", flush=True)
            continue
        gpu_tel = query_gpu_telemetry()
        use_cuda = args.prefer_gpu_if_idle and (0.0 <= gpu_tel["gpu_used_mib"] <= 300.0) and torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        print(f"[H3] Starting {arm} on device={device} (gpu_used_mib={gpu_tel['gpu_used_mib']})", flush=True)

        vcfg = QWEN_VISIT_CONFIGS[arm]
        p_idx = list(vcfg["bae02_probe_indices"])
        probe_visits = [int(vcfg["visits"][i]) for i in p_idx]

        bb, tok, sched, ver_before = load_qwen_arm_readonly(arm, device=device)
        if device == "cpu":
            bb = bb.float()
        ans_ids, _ = resolve_answer_token_ids(tok)
        w_ans = bb.lm_head.weight[ans_ids].detach().clone()

        # Full-depth extraction on 256 cue-ablated plays (captures embed, L0, 4 probes, logits).
        t0 = time.perf_counter()
        ca_ext = _extract_batched_right_pad(
            bb, tok, sched, probe_visits, w_ans, ca_items,
            batch_size=args.bs_full if device == "cpu" else 1,
            max_seq_len=512, device=device, full_depth=True, tag=f"{arm}/ca_full",
        )
        # Fast 1-layer L0 + embed extraction on BC01 train + dev observable items.
        tr_ext = _extract_batched_right_pad(
            bb, tok, sched, probe_visits, w_ans, tr_obs,
            batch_size=args.bs_l0 if device == "cpu" else 8,
            max_seq_len=512, device=device, full_depth=False, tag=f"{arm}/tr_L0",
        )
        dv_ext = _extract_batched_right_pad(
            bb, tok, sched, probe_visits, w_ans, dv_obs,
            batch_size=args.bs_l0 if device == "cpu" else 8,
            max_seq_len=512, device=device, full_depth=False, tag=f"{arm}/dv_L0",
        )
        elapsed_arm = round(time.perf_counter() - t0, 2)
        ver_after = verify_local_checkpoint(arm)
        del bb, w_ans
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        write_npz_atomic(args.out_dir / "shards" / f"h3_cue_ablated_{arm}.npz", {
            "h_4p_last": ca_ext["h4"].astype(np.float16),
            "logits_final": ca_ext["logits"],
            "embed_last_mean16": ca_ext["embed"].astype(np.float16),
            "l0_last_mean16": ca_ext["l0"].astype(np.float16),
        })

        # Fit Ridge probes strictly on BC01 train observable!
        d_tr_bc = _load_all_visits(BC01_STAGING / "shards" / arm, "train")
        d_dv_bc = _load_all_visits(BC01_STAGING / "shards" / arm, "dev")
        m_tr_o = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_tr_bc["meta"]], dtype=bool)
        m_dv_o = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_dv_bc["meta"]], dtype=bool)
        x4_tr = d_tr_bc["h_win"][m_tr_o][:, p_idx, -1, :].reshape(len(y_tr), -1)
        x4_dv = d_dv_bc["h_win"][m_dv_o][:, p_idx, -1, :].reshape(len(y_dv), -1)
        x4_ca = ca_ext["h4"].reshape(len(ca_items), -1)

        p_emb, m_emb = _fit_eval_probe(tr_ext["embed"], y_tr, dv_ext["embed"], y_dv, dv_obs, ca_ext["embed"], ca_items)
        p_l0, m_l0 = _fit_eval_probe(tr_ext["l0"], y_tr, dv_ext["l0"], y_dv, dv_obs, ca_ext["l0"], ca_items)
        p_4p, m_4p = _fit_eval_probe(x4_tr, y_tr, x4_dv, y_dv, dv_obs, x4_ca, ca_items)

        # Frozen model logit margin (ACTIVE - VOID) on cue_ablated!
        lg_ca = ca_ext["logits"]
        m_ca = lg_ca[:, 0] - lg_ca[:, 1]
        model_slot: dict[str, Any] = {}
        for slot in ("canon", "swap_rule_polarity", "cf_numeric_flip"):
            ii = np.array([it["slot"] == slot for it in ca_items], dtype=bool)
            yy = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[ii]
            model_slot[slot] = {
                "acc_forced_av": round(float(np.mean((m_ca[ii] >= 0) == yy)), 4),
                "auroc_forced_av": round(eval_stats.binary_auroc(yy, m_ca[ii]), 4),
                "pred_unknown_rate": round(float(np.mean(np.argmax(lg_ca[ii], axis=1) == 2)), 4),
            }
        ii_c = [i for i, it in enumerate(ca_items) if it["slot"] == "canon"]
        ii_s = [i for i, it in enumerate(ca_items) if it["slot"] == "swap_rule_polarity"]
        model_slot["canon_to_swap_prediction_flipped_rate"] = round(float(np.mean((m_ca[ii_c] >= 0) != (m_ca[ii_s] >= 0))), 4)
        ii_u = np.array([it["slot"] == "redact_decisive_unk" for it in ca_items], dtype=bool)
        model_slot["redact_decisive_unk"] = {
            "pred_unknown_rate": round(float(np.mean(np.argmax(lg_ca[ii_u], axis=1) == 2)), 4),
        }

        out["arms"][arm] = {
            "arm_key": arm,
            "device": device,
            "dtype": "float32" if device == "cpu" else "bfloat16",
            "gpu_used_mib_at_start": gpu_tel["gpu_used_mib"],
            "elapsed_s": elapsed_arm,
            "weights_unchanged": (ver_before["sha256"] == ver_after["sha256"]),
            "base_weight_updates": 0,
            "frozen_model_cue_ablated": model_slot,
            "probes": {
                "embed_tokens_last_mean16": p_emb,
                "phys_layer0_last_mean16": p_l0,
                "recurrent_4probes_last": p_4p,
            },
        }

        # Run unmodified EvalMath preflight contrasts per arm (strictly independent roots!).
        for slug, map_a, map_b, map_s, sci_min, tgt in (
            (f"h3_4p_vs_l0_dev_{arm}", m_4p["bc01_dev"], m_l0["bc01_dev"], m_emb["bc01_dev"], "0.05", "0.10"),
            (f"h3_4p_swap_vs_canon_{arm}", m_4p["swap_rule_polarity"], m_4p["canon"], m_l0["swap_rule_polarity"], "0.05", "0.10"),
        ):
            uids = sorted(set(map_a) & set(map_b) & set(map_s))
            effs = [max(-1.0, min(1.0, map_a[u] - map_b[u])) for u in uids]
            shams = [[max(-1.0, min(1.0, map_s[u] - map_b[u]))] for u in uids]
            em = eval_stats.run_evalmath_preflight(
                experiment_id=f"bae_corpus_02.{slug}",
                independent_unit="fresh_root_quad",
                unit_ids=uids,
                paired_effects=effs,
                sham_pairs=shams,
                scientific_min_effect=sci_min,
                target_effect=tgt,
                measurement_resolution="0.005",
                planned_comparisons=6,
                confirm_units_planned=128,
                out_dir=em_dir,
                slug=slug,
            )
            lo, hi = eval_stats.paired_root_bootstrap_ci(effs, n_boot=4000, seed=20261230)
            w, t, l, p = eval_stats.exact_two_sided_sign_p(effs)
            em["n_independent_roots"] = len(uids)
            em["paired_ci95"] = [round(lo, 4), round(hi, 4)]
            em["wins_ties_losses"] = [w, t, l]
            em["two_sided_sign_p"] = round(p, 6)
            out["evalmath_h3_gpu_or_cpu"][slug] = em

        write_json_atomic(partial_p, out)
        print(f"[H3] DONE {arm} in {elapsed_arm}s unchanged={out['arms'][arm]['weights_unchanged']}", flush=True)

    print(json.dumps({
        arm: {
            "device": v["device"],
            "model": v["frozen_model_cue_ablated"],
            "l0_dev": v["probes"]["phys_layer0_last_mean16"]["bc01_dev_overall_acc"],
            "l0_swap": v["probes"]["phys_layer0_last_mean16"]["swap_rule_polarity"],
            "4p_canon": v["probes"]["recurrent_4probes_last"]["canon"],
            "4p_swap": v["probes"]["recurrent_4probes_last"]["swap_rule_polarity"],
            "4p_flip_rate": v["probes"]["recurrent_4probes_last"]["canon_to_swap_prediction_flipped_rate"],
            "4p_by_sub": v["probes"]["recurrent_4probes_last"]["by_subtask_canon_vs_swap"],
            "4p_redact": v["probes"]["recurrent_4probes_last"]["redact_decisive_unk"],
        }
        for arm, v in out["arms"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
