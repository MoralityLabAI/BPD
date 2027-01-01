#!/usr/bin/env python3
"""Update the 128 `kv_recall` slices in Phase 1 BF16 banks to the zero-leakage value-recall decision token
(`{"overridden":true,"resolved_key":"<KEY>","value":"V` -> `d_new` vs `d_old`), preserving all 256 greedy JSON
results and all 128 `logic_dependency` captures verbatim, then re-emitting `phase0_bf16_competence.json`."""
from __future__ import annotations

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

from deli_overlay_02.bf16_runner import BF16RecurrentQwen35Runner, EXPECTED_CKPT_SHA256, get_physical_order
from deli_overlay_02.cohorts import build_64_root_deli02_bundle
from run_phase0_1_bf16_capture import _compute_logit_lens_batch, _left_pad_batch


def main() -> None:
    ckpt_root = Path("D:/deli_overlay_02_ckpts")
    tok_dir = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
    cache_dir = Path.home() / ".gemini/antigravity/scratch/deli_overlay_02_cache"
    rec_dir = SCRIPT_DIR / "receipts"

    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    bundle = build_64_root_deli02_bundle(tokenizer=tok, n_per_family=32)
    (cache_dir / "pilot64_bundle.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    root_manifest = {k: v for k, v in bundle.items() if k != "plays"}
    (rec_dir / "pilot64_root_manifest.json").write_text(json.dumps(root_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    plays = bundle["plays"]
    kv_idxs = [i for i, p in enumerate(plays) if p["task_family"] == "kv_recall"]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    phase0_prev = json.loads((rec_dir / "phase0_bf16_competence.json").read_text(encoding="utf-8"))

    for ckpt_name in ("100M_Q2_ord", "30M_Q2_ord", "30M_Q1_ord"):
        arm, exp_sha = EXPECTED_CKPT_SHA256[ckpt_name]
        order = get_physical_order(arm)
        t0 = time.perf_counter()
        print(f"\n=== [{ckpt_name}] Updating 128 kv_recall value-readout trajectories (zero-leakage prefix) ===", flush=True)

        bank_path = cache_dir / f"bf16_bank_{ckpt_name}.npz"
        rec_path = cache_dir / f"bf16_records_{ckpt_name}.json"
        bank = dict(np.load(bank_path, allow_pickle=False))
        records = json.loads(rec_path.read_text(encoding="utf-8"))

        runner = BF16RecurrentQwen35Runner(ckpt_root / ckpt_name, arm=arm, device="cuda", expected_sha256=exp_sha)
        fn_w1, lm_w_cpu = runner.get_final_norm_and_embed_np()
        U_mix, U_mlp = bank["U_mix_f32"], bank["U_mlp_f32"]

        dec_ids = [tok.encode(plays[i]["decision_prefix"], add_special_tokens=False) for i in kv_idxs]
        cand_ids = [
            [
                tok.encode(plays[i]["decision_prefix"] + plays[i]["cand_A_str"], add_special_tokens=False)[-1],
                tok.encode(plays[i]["decision_prefix"] + plays[i]["cand_B_str"], add_special_tokens=False)[-1],
            ]
            for i in kv_idxs
        ]

        # Copy writable arrays
        mix_a = bank["mixer_out_f16"].copy()
        mlp_a = bank["mlp_out_f16"].copy()
        res_a = bank["resid_post_f16"].copy()
        fn_a = bank["final_norm_f16"].copy()
        msvd_a = bank["mix_svd_f32"].copy()
        psvd_a = bank["mlp_svd_f32"].copy()
        llr_a = bank["ll_resid_f32"].copy()
        llmx_a = bank["ll_mixer_f32"].copy()
        llmp_a = bank["ll_mlp_f32"].copy()

        for s0 in range(0, len(kv_idxs), 8):
            sub = list(range(s0, min(s0 + 8, len(kv_idxs))))
            b_ids, b_mask = _left_pad_batch([dec_ids[k] for k in sub], pad_id)
            b_cands = torch.tensor([cand_ids[k] for k in sub], dtype=torch.long)
            lg2, cap, _ = runner.forward_batch(b_ids, b_mask, capture_last_token=True, candidate_token_ids=b_cands)
            lg_np = lg2.cpu().numpy()
            w_diff = np.stack(
                [(lm_w_cpu[cand_ids[k][0]] - lm_w_cpu[cand_ids[k][1]]).numpy() for k in sub],
                axis=0,
            ).astype(np.float64)
            ll_r, ll_mx, ll_mp = _compute_logit_lens_batch(cap, fn_w1, w_diff, runner.rms_norm_eps)

            for bi, k in enumerate(sub):
                gi = kv_idxs[k]
                pl = plays[gi]
                mix_a[gi] = cap["mixer_out"][bi]
                mlp_a[gi] = cap["mlp_out"][bi]
                res_a[gi] = cap["resid_post"][bi]
                fn_a[gi] = cap["final_norm"][bi]
                llr_a[gi] = ll_r[bi]
                llmx_a[gi] = ll_mx[bi]
                llmp_a[gi] = ll_mp[bi]
                for v_idx, phys in enumerate(order):
                    msvd_a[gi, v_idx] = cap["mixer_out"][bi, v_idx].astype(np.float32) @ U_mix[phys]
                    psvd_a[gi, v_idx] = cap["mlp_out"][bi, v_idx].astype(np.float32) @ U_mlp[phys]

                la, lb = float(lg_np[bi, 0]), float(lg_np[bi, 1])
                sm = la - lb
                pred_c = "A" if sm >= 0.0 else "B"
                gold_c = pl["answer_class"]
                gm = sm if gold_c == "A" else -sm
                gp = float(1.0 / (1.0 + np.exp(-np.clip(gm, -30.0, 30.0))))

                r = records[pl["play_id"]]
                # Preserve original overridden_token_acc diagnostic before replacing decision readout with value readout!
                r["overridden_token_signed_margin"] = r.get("signed_margin")
                r["overridden_token_correct"] = r.get("decision_correct")
                r["cand_A_id"] = int(cand_ids[k][0])
                r["cand_B_id"] = int(cand_ids[k][1])
                r["logit_A"] = round(la, 5)
                r["logit_B"] = round(lb, 5)
                r["signed_margin"] = round(sm, 5)
                r["gold_margin"] = round(gm, 5)
                r["gold_prob"] = round(gp, 5)
                r["pred_class"] = pred_c
                r["decision_correct"] = bool(pred_c == gold_c)

        bank.update({
            "mixer_out_f16": mix_a,
            "mlp_out_f16": mlp_a,
            "resid_post_f16": res_a,
            "final_norm_f16": fn_a,
            "mix_svd_f32": msvd_a,
            "mlp_svd_f32": psvd_a,
            "ll_resid_f32": llr_a,
            "ll_mixer_f32": llmx_a,
            "ll_mlp_f32": llmp_a,
        })
        np.savez_compressed(bank_path, **bank)
        rec_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

        # Recompute kv_recall summary in phase0_bf16_competence.json
        by_root: dict[str, dict[str, Any]] = {}
        f_recs = []
        for gi in kv_idxs:
            p = plays[gi]
            r = records[p["play_id"]]
            f_recs.append(r)
            by_root.setdefault(p["root_id"], {})[p["variant"]] = r

        fl_both, fl_any, pr_inv, fl_sh, pr_dr = [], [], [], [], []
        all4 = 0
        for rid, vm in sorted(by_root.items()):
            if all(vm[v]["decision_correct"] for v in ("orig_A", "flip_B", "preserve_A", "preserve_B")):
                all4 += 1
            for a, b in [("orig_A", "flip_B"), ("preserve_A", "preserve_B")]:
                fl_both.append(int(vm[a]["decision_correct"] and vm[b]["decision_correct"]))
                fl_any.append(int(vm[a]["pred_class"] != vm[b]["pred_class"]))
                fl_sh.append(vm[a]["signed_margin"] - vm[b]["signed_margin"])
            for a, b in [("orig_A", "preserve_A"), ("flip_B", "preserve_B")]:
                pr_inv.append(int(vm[a]["pred_class"] == vm[b]["pred_class"]))
                pr_dr.append(abs(vm[a]["signed_margin"] - vm[b]["signed_margin"]))

        kv_stat = phase0_prev["checkpoints"][ckpt_name]["by_family"]["kv_recall"]
        kv_stat["readout_point"] = "zero_leakage_value_first_digit_after_fixed_overridden_true"
        kv_stat["overridden_token_acc_diagnostic"] = round(float(np.mean([r["overridden_token_correct"] for r in f_recs])), 4)
        kv_stat["decision_token_acc"] = round(float(np.mean([r["decision_correct"] for r in f_recs])), 4)
        kv_stat["mean_gold_margin"] = round(float(np.mean([r["gold_margin"] for r in f_recs])), 4)
        kv_stat["mean_gold_prob"] = round(float(np.mean([r["gold_prob"] for r in f_recs])), 4)
        kv_stat["all_4_cf_correct_roots"] = all4
        kv_stat["answer_changing_edge_both_correct_rate"] = round(float(np.mean(fl_both)), 4)
        kv_stat["answer_changing_edge_pred_flipped_rate"] = round(float(np.mean(fl_any)), 4)
        kv_stat["answer_preserving_edge_pred_invariant_rate"] = round(float(np.mean(pr_inv)), 4)
        kv_stat["mean_answer_changing_signed_margin_shift"] = round(float(np.mean(fl_sh)), 4)
        kv_stat["mean_answer_preserving_abs_margin_drift"] = round(float(np.mean(pr_dr)), 4)

        print(
            f"[{ckpt_name}] KV value-readout updated in {time.perf_counter()-t0:.1f}s | "
            f"dec_acc={kv_stat['decision_token_acc']:.1%} margin={kv_stat['mean_gold_margin']:+.2f} "
            f"all4={all4}/32 flip_rate={kv_stat['answer_changing_edge_pred_flipped_rate']:.1%} "
            f"pres_inv={kv_stat['answer_preserving_edge_pred_invariant_rate']:.1%} "
            f"flip_shift={kv_stat['mean_answer_changing_signed_margin_shift']:+.2f} vs pres_drift={kv_stat['mean_answer_preserving_abs_margin_drift']:.2f}",
            flush=True,
        )

        runner.close()
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (rec_dir / "phase0_bf16_competence.json").write_text(
        json.dumps(phase0_prev, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("\n=== ALL 3 CHECKPOINTS UPDATED TO ZERO-LEAKAGE VALUE READOUT ===")


if __name__ == "__main__":
    main()
