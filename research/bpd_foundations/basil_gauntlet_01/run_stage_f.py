"""Stage F: Fixed-point convergence, Basil vs Basil-TSD comparison, early-state predictability,
BPD stopping signals, and frozen-weight teacher trace capture (license-gated local only).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
DG_SRC = SCRATCH / "DataGoblin" / "src"
BPD_ROOT = SCRATCH / "BPD"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"
DATA_DIR = OUT_ROOT / "data"

for p in (str(BPD_ROOT), str(DG_SRC), str(LT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datagoblin.research.basil_gauntlet import build_gauntlet_suite, verify_task_output
from mechinterp.basil_loopscope.loopscope import LoopScopeConfig, LoopScopeEngine
from mechinterp.basil_loopscope.runtime import (
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    load_basil_native,
    run_budgeted_generation,
    run_mode_generation,
)
from research.bpd_foundations.basil_gauntlet_01.causal_transport import paired_bootstrap_ci

BASIL_1B_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_1B_REV = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
BASIL_1B_TSD_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b-tsd\snapshots\d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
)
BASIL_1B_TSD_REV = "d7b35d413d3fcb9c174b7e52e7dcd61f161af283"


@torch.no_grad()
def analyze_checkpoint_fixed_points(
    ckpt_label: str,
    ckpt_path: Path,
    revision: str,
    tasks: list,
    *,
    seed: int = 42,
    save_teacher_traces: Path | None = None,
) -> dict[str, Any]:
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(ckpt_path),
        revision=revision,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
    )
    inf, _, _ = load_basil_native(cfg)
    B_sz = inf.block_size

    # 1. Fixed-point dynamics across recurrent visits (r=0..3) and denoising passes (t=0..15)
    #    comparing loophole=True vs loophole=False on 16 tasks (2 per domain),
    #    AND recording per-pass early hidden features + coda-lens agreement + confidence-vs-correctness!
    rows_per_task: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    conv_curves: dict[str, dict[str, list[float]]] = {
        "loophole_on": defaultdict(list),
        "loophole_off": defaultdict(list),
    }

    for idx_t, task in enumerate(tasks):
        t_seed = seed + idx_t * 13
        g_xt = torch.Generator(device="cpu").manual_seed(t_seed)
        shared_xt0 = torch.randint(0, inf.vocab_size, (1, B_sz), generator=g_xt, dtype=torch.long)

        # Evaluate depth rescue: R=1..4 under matched prefix_eb (short-answer think=False)
        # and on the first 2 roots/domain (16 tasks) also under reasoning mode (think=True, 256 tok)
        r_outcomes: dict[int, bool] = {}
        r_texts: dict[int, str] = {}
        r_fwds: dict[int, int] = {}
        for r_depth in (1, 2, 3, 4):
            eng_r = PyTorchBlockEngine(inf, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16, n_loops=r_depth)
            txt_r, toks_r, prof_r = run_mode_generation(
                eng_r,
                task.prompt,
                mode="prefix_eb",
                max_new_tokens=96,
                think=False,
                seed=t_seed,
                checkpoint=ckpt_label,
                revision=revision,
            )
            ver_r = verify_task_output(task, txt_r, truncated=(len(toks_r) >= 96))
            r_outcomes[r_depth] = bool(ver_r.verified_pass)
            r_texts[r_depth] = txt_r
            r_fwds[r_depth] = prof_r.forward_passes
            del eng_r

        think_outcomes: dict[int, bool | None] = {1: None, 4: None}
        think_fwds: dict[int, int | None] = {1: None, 4: None}
        think_r4_txt: str | None = None
        if (idx_t % 3) < 2:  # 2 roots per domain = 16 matched reasoning roots
            for r_depth in (1, 4):
                eng_t = PyTorchBlockEngine(inf, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16, n_loops=r_depth)
                txt_t, toks_t, prof_t = run_mode_generation(
                    eng_t,
                    task.prompt,
                    mode="prefix_eb",
                    max_new_tokens=256,
                    think=True,
                    seed=t_seed,
                    checkpoint=ckpt_label,
                    revision=revision,
                )
                ver_t = verify_task_output(task, txt_t, truncated=(len(toks_t) >= 256))
                think_outcomes[r_depth] = bool(ver_t.verified_pass)
                think_fwds[r_depth] = prof_t.forward_passes
                if r_depth == 4:
                    think_r4_txt = txt_t
                del eng_t

        # Trace first generated block (32 tokens, 16 denoising steps x 4 visits) WITH and WITHOUT loophole
        for lh_flag, lh_key in ((True, "loophole_on"), (False, "loophole_off")):
            eng = PyTorchBlockEngine(inf, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16, n_loops=4)
            prompt_ids = inf.build_prompt(task.prompt, 64, think=False)
            p_len = len(prompt_ids)
            b_idx = p_len // B_sz
            lo = b_idx * B_sz
            x0 = torch.tensor([prompt_ids + [inf.pad_id] * B_sz], dtype=torch.long, device=inf.device)
            torch.manual_seed(t_seed)
            torch.cuda.manual_seed_all(t_seed)
            eng.extend_cache(x0, lo)

            ls = LoopScopeEngine(
                eng,
                config=LoopScopeConfig(
                    capture_full_tensors=False,
                    compute_visit_coda_readout=True,
                    compute_effective_rank=True,
                ),
            )
            xt = shared_xt0.clone().to(inf.device)
            frozen = torch.zeros(B_sz, dtype=torch.bool, device=inf.device)
            ts = torch.linspace(1.0, 0.0, 17, device=inf.device)
            alphas = inf.noise.alpha_t(ts)
            lat = None
            prev_xt = None
            prev_pred = None

            first_conf_step: int | None = None
            first_correct_step: int | None = None
            step_traces: list[dict[str, Any]] = []

            for step in range(16):
                torch.manual_seed(t_seed + 500 + step)
                torch.cuda.manual_seed_all(t_seed + 500 + step)
                drawn, scores, _, lat_out, _, sm = ls.instrumented_forward_block(
                    xt,
                    b_idx,
                    step,
                    alphas[step : step + 1].reshape(1, 1),
                    lat if lh_flag else None,
                    prev_xt=prev_xt,
                    prev_pred=prev_pred,
                    frozen_mask=frozen,
                )
                prev_xt = xt.clone()
                prev_pred = drawn.clone()
                lat = lat_out

                # Check intermediate argmax preview correctness & confidence
                open_pos = ~frozen
                k_c = 2
                picks = torch.topk(scores[0].masked_fill(~open_pos, float("-inf")), k=min(k_c, int(open_pos.sum().item()))).indices
                xt[0, picks] = drawn[0, picks]
                frozen[picks] = True

                # Decode intermediate full-block argmax prediction (committed + current argmax)
                # Only invoke expensive external verifiers (Lean/Code) on the primary loophole-on trajectory
                if lh_flag:
                    cand_toks = torch.where(frozen, xt[0], drawn[0]).tolist()
                    if inf.stop_id in cand_toks:
                        cand_toks = cand_toks[: cand_toks.index(inf.stop_id)]
                    cand_txt = inf.decode(cand_toks, skip_special_tokens=False)
                    cand_ok = verify_task_output(task, cand_txt, truncated=False).verified_pass
                else:
                    cand_ok = False

                if first_conf_step is None and sm.mean_top1_prob >= 0.80:
                    first_conf_step = step
                if lh_flag and first_correct_step is None and cand_ok:
                    first_correct_step = step

                # Strictly causal visit agreements (v0->v1 for stop@R2, v1->v2 for stop@R3) plus diagnostic v1->v3
                v_ids = [v["coda_lens_top1_ids"] for v in sm.visit_metrics]
                v0_v1_agree = float(np.mean([a == b for a, b in zip(v_ids[0], v_ids[1])]))
                v1_v2_agree = float(np.mean([a == b for a, b in zip(v_ids[1], v_ids[2])]))
                v1_v3_agree = float(np.mean([a == b for a, b in zip(v_ids[1], v_ids[3])]))
                v0_v3_agree = float(np.mean([a == b for a, b in zip(v_ids[0], v_ids[3])]))

                step_traces.append(
                    {
                        "step": step,
                        "hamming": sm.token_hamming_from_prev,
                        "revisions": sm.positions_revised_before_commit,
                        "entropy": sm.mean_logit_entropy,
                        "top1_prob": sm.mean_top1_prob,
                        "margin": sm.mean_top1_top2_margin,
                        "v1_disp": sm.visit_metrics[1]["cos_disp_from_prev_visit"],
                        "v2_disp": sm.visit_metrics[2]["cos_disp_from_prev_visit"],
                        "v3_disp": sm.visit_metrics[3]["cos_disp_from_prev_visit"],
                        "v3_rel_res": sm.visit_metrics[3]["rel_res_from_prev_visit"],
                        "v3_rank": sm.visit_metrics[3]["effective_rank"],
                        "v0_v1_agree": v0_v1_agree,
                        "v1_v2_agree": v1_v2_agree,
                        "v0_v3_agree": v0_v3_agree,
                        "v1_v3_agree": v1_v3_agree,
                        "coda_H_r0": sm.visit_metrics[0]["coda_lens_entropy"],
                        "coda_H_r3": sm.visit_metrics[3]["coda_lens_entropy"],
                        "intermediate_correct": cand_ok,
                    }
                )
                conv_curves[lh_key][f"step{step:02d}_v1_disp"].append(sm.visit_metrics[1]["cos_disp_from_prev_visit"])
                conv_curves[lh_key][f"step{step:02d}_v2_disp"].append(sm.visit_metrics[2]["cos_disp_from_prev_visit"])
                conv_curves[lh_key][f"step{step:02d}_v3_disp"].append(sm.visit_metrics[3]["cos_disp_from_prev_visit"])
                conv_curves[lh_key][f"step{step:02d}_entropy"].append(sm.mean_logit_entropy)
                conv_curves[lh_key][f"step{step:02d}_top1_prob"].append(sm.mean_top1_prob)
                conv_curves[lh_key][f"step{step:02d}_hamming"].append(float(sm.token_hamming_from_prev))
                conv_curves[lh_key][f"step{step:02d}_v0_v1_agree"].append(v0_v1_agree)
                conv_curves[lh_key][f"step{step:02d}_v1_v2_agree"].append(v1_v2_agree)
                conv_curves[lh_key][f"step{step:02d}_v1_v3_agree"].append(v1_v3_agree)

            final_toks = xt[0].tolist()
            if inf.stop_id in final_toks:
                final_toks = final_toks[: final_toks.index(inf.stop_id)]
            final_txt = inf.decode(final_toks, skip_special_tokens=False)
            final_ok = verify_task_output(task, final_txt, truncated=False).verified_pass

            if lh_flag:
                rows_per_task.append(
                    {
                        "checkpoint": ckpt_label,
                        "task_id": task.task_id,
                        "domain": task.domain,
                        "r1_pass": r_outcomes[1],
                        "r2_pass": r_outcomes[2],
                        "r3_pass": r_outcomes[3],
                        "r4_pass": r_outcomes[4],
                        "think_r1_pass": think_outcomes[1],
                        "think_r4_pass": think_outcomes[4],
                        "think_r1_fwds": think_fwds[1],
                        "think_r4_fwds": think_fwds[4],
                        "r1_fwds": r_fwds[1],
                        "r4_fwds": r_fwds[4],
                        "block1_final_pass": final_ok,
                        "first_conf_step_0p8": first_conf_step,
                        "first_correct_step": first_correct_step,
                        "conf_before_correct": (
                            first_conf_step is not None
                            and (first_correct_step is None or first_conf_step < first_correct_step)
                        ),
                        "early_t0_entropy": step_traces[0]["entropy"],
                        "early_t0_margin": step_traces[0]["margin"],
                        "early_t0_v1_disp": step_traces[0]["v1_disp"],
                        "early_t0_v2_disp": step_traces[0]["v2_disp"],
                        "early_t0_v3_disp": step_traces[0]["v3_disp"],
                        "early_t0_v3_rank": step_traces[0]["v3_rank"],
                        "early_t0_v0_v1_agree": step_traces[0]["v0_v1_agree"],
                        "early_t0_v1_v2_agree": step_traces[0]["v1_v2_agree"],
                        "early_t0_v1_v3_agree": step_traces[0]["v1_v3_agree"],
                        "early_t2_entropy": step_traces[2]["entropy"],
                        "early_t2_margin": step_traces[2]["margin"],
                        "early_t2_v1_disp": step_traces[2]["v1_disp"],
                        "early_t2_v2_disp": step_traces[2]["v2_disp"],
                        "early_t2_v3_disp": step_traces[2]["v3_disp"],
                        "early_t2_v0_v1_agree": step_traces[2]["v0_v1_agree"],
                        "early_t2_v1_v2_agree": step_traces[2]["v1_v2_agree"],
                        "early_t2_v1_v3_agree": step_traces[2]["v1_v3_agree"],
                        "step_traces": step_traces,
                    }
                )
                if save_teacher_traces is not None and (r_outcomes[4] or bool(think_outcomes[4])):
                    teacher_rows.append(
                        {
                            "checkpoint": ckpt_label,
                            "revision": revision,
                            "license_status": "undeclared_upstream_local_audit_only_not_for_redistribution",
                            "task_id": task.task_id,
                            "domain": task.domain,
                            "prompt": task.prompt,
                            "verified_r4_nothink_output": r_texts[4] if r_outcomes[4] else None,
                            "verified_r4_think_output": think_r4_txt if think_outcomes[4] else None,
                            "r_pass_vector": [r_outcomes[1], r_outcomes[2], r_outcomes[3], r_outcomes[4]],
                            "think_r1_r4_pass": [think_outcomes[1], think_outcomes[4]],
                            "first_correct_step": first_correct_step,
                            "first_conf_step": first_conf_step,
                        }
                    )
            del eng, ls
            gc.collect()
            torch.cuda.empty_cache()

        if (idx_t + 1) % 8 == 0 or idx_t + 1 == len(tasks):
            r4_rate = np.mean([r["r4_pass"] for r in rows_per_task])
            r1_rate = np.mean([r["r1_pass"] for r in rows_per_task])
            print(f"  [{ckpt_label}] {idx_t+1}/{len(tasks)} | R1={100*r1_rate:.1f}% R4={100*r4_rate:.1f}%", flush=True)

    if save_teacher_traces is not None and teacher_rows:
        with save_teacher_traces.open("a", encoding="utf-8") as tf:
            for tr in teacher_rows:
                tf.write(json.dumps(tr, ensure_ascii=False) + "\n")

    # Compute early-state / early-logit AUROC for predicting eventual R4 verifier success
    y = np.array([1 if r["r4_pass"] else 0 for r in rows_per_task], dtype=int)
    auroc_report: dict[str, Any] = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    if len(set(y.tolist())) == 2 and min(int(y.sum()), int((1 - y).sum())) >= 3:
        for feat_name, cols in [
            ("early_logits_t0_t2", ["early_t0_entropy", "early_t0_margin", "early_t2_entropy", "early_t2_margin"]),
            ("early_hidden_t0_t2", ["early_t0_v3_disp", "early_t0_v3_rank", "early_t2_v3_disp"]),
            ("bpd_coda_agreement_t0_t2", ["early_t0_v1_v3_agree", "early_t2_v1_v3_agree", "early_t2_v3_disp"]),
            (
                "combined_early_features",
                ["early_t0_entropy", "early_t0_margin", "early_t2_entropy", "early_t2_margin", "early_t0_v3_disp", "early_t2_v3_disp", "early_t2_v1_v3_agree"],
            ),
        ]:
            X = np.array([[r[c] for c in cols] for r in rows_per_task], dtype=np.float64)
            X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-8)
            n_splits = min(5, int(y.sum()), int((1 - y).sum()))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof = np.zeros(len(y), dtype=np.float64)
            for tr_i, va_i in skf.split(X, y):
                clf = LogisticRegression(C=0.5, max_iter=500)
                clf.fit(X[tr_i], y[tr_i])
                oof[va_i] = clf.predict_proba(X[va_i])[:, 1]
            auroc_report[feat_name] = {
                "cv_auroc": round(float(roc_auc_score(y, oof)), 4),
                "brier": round(float(np.mean((oof - y) ** 2)), 4),
            }

    # Rescue & regression accounting (R=1 -> R=4) in both short-answer and reasoning modes
    rescued = sum(1 for r in rows_per_task if (not r["r1_pass"]) and r["r4_pass"])
    regressed = sum(1 for r in rows_per_task if r["r1_pass"] and (not r["r4_pass"]))
    both_ok = sum(1 for r in rows_per_task if r["r1_pass"] and r["r4_pass"])
    both_fail = sum(1 for r in rows_per_task if (not r["r1_pass"]) and (not r["r4_pass"]))

    think_rows = [r for r in rows_per_task if r["think_r4_pass"] is not None]
    think_rescue = {
        "n_tasks": len(think_rows),
        "r1_acc": round(float(np.mean([1.0 if r["think_r1_pass"] else 0.0 for r in think_rows])), 4) if think_rows else None,
        "r4_acc": round(float(np.mean([1.0 if r["think_r4_pass"] else 0.0 for r in think_rows])), 4) if think_rows else None,
        "rescued": sum(1 for r in think_rows if (not r["think_r1_pass"]) and r["think_r4_pass"]),
        "regressed": sum(1 for r in think_rows if r["think_r1_pass"] and (not r["think_r4_pass"])),
        "both_pass": sum(1 for r in think_rows if r["think_r1_pass"] and r["think_r4_pass"]),
        "both_fail": sum(1 for r in think_rows if (not r["think_r1_pass"]) and (not r["think_r4_pass"])),
        "mean_r1_fwds": round(float(np.mean([r["think_r1_fwds"] for r in think_rows])), 2) if think_rows else None,
        "mean_r4_fwds": round(float(np.mean([r["think_r4_fwds"] for r in think_rows])), 2) if think_rows else None,
    }

    # Strictly causal (non-clairvoyant) BPD-inspired stopping signal simulations:
    # - Stop@R2 uses ONLY (v0_v1_agree, v1_disp) observed at visit r=1!
    # - Stop@R3 uses ONLY (v1_v2_agree, v2_disp) observed at visit r=2!
    stop_eval: list[dict[str, Any]] = []
    r4_base = round(float(np.mean([1.0 if r["r4_pass"] else 0.0 for r in rows_per_task])), 4)
    for stop_r, ag_col, disp_col, disp_cap in [
        (2, "early_t2_v0_v1_agree", "early_t2_v1_disp", 0.025),
        (3, "early_t2_v1_v2_agree", "early_t2_v2_disp", 0.015),
    ]:
        for thresh in (0.65, 0.80, 0.90):
            acc_list = []
            depth_list = []
            for r in rows_per_task:
                if r[ag_col] >= thresh and r[disp_col] <= disp_cap:
                    acc_list.append(1.0 if r[f"r{stop_r}_pass"] else 0.0)
                    depth_list.append(float(stop_r))
                else:
                    acc_list.append(1.0 if r["r4_pass"] else 0.0)
                    depth_list.append(4.0)
            stop_eval.append(
                {
                    "policy": f"causal_stop_at_R{stop_r}_agree_ge_{thresh}_disp_le_{disp_cap}",
                    "causal": True,
                    "mean_depth": round(float(np.mean(depth_list)), 3),
                    "depth_savings_pct": round(100.0 * (4.0 - float(np.mean(depth_list))) / 4.0, 2),
                    "accuracy": round(float(np.mean(acc_list)), 4),
                    "r4_baseline_accuracy": r4_base,
                }
            )

    summary_curves = {
        k: {m: round(float(np.mean(vals)), 5) for m, vals in sorted(d.items())}
        for k, d in conv_curves.items()
    }

    del inf
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "checkpoint": ckpt_label,
        "revision": revision,
        "n_tasks": len(rows_per_task),
        "r_accuracy": {f"R{r}": round(float(np.mean([x[f"r{r}_pass"] for x in rows_per_task])), 4) for r in (1, 2, 3, 4)},
        "depth_rescue_r1_to_r4_nothink": {"rescued": rescued, "regressed": regressed, "both_pass": both_ok, "both_fail": both_fail},
        "depth_rescue_r1_to_r4_think": think_rescue,
        "confidence_before_correctness_rate": round(float(np.mean([1.0 if x["conf_before_correct"] else 0.0 for x in rows_per_task])), 4),
        "mean_first_conf_step": round(float(np.mean([x["first_conf_step_0p8"] for x in rows_per_task if x["first_conf_step_0p8"] is not None])), 2)
        if any(x["first_conf_step_0p8"] is not None for x in rows_per_task)
        else None,
        "mean_first_correct_step": round(float(np.mean([x["first_correct_step"] for x in rows_per_task if x["first_correct_step"] is not None])), 2)
        if any(x["first_correct_step"] is not None for x in rows_per_task)
        else None,
        "early_predictability_auroc": auroc_report,
        "bpd_stopping_policies": stop_eval,
        "convergence_curves": summary_curves,
        "per_task": [{k: v for k, v in r.items() if k != "step_traces"} for r in rows_per_task],
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_tasks = build_gauntlet_suite(DATA_DIR, n_dev_per_domain=16, n_conf_per_domain=16)
    by_dom: dict[str, list] = defaultdict(list)
    for t in all_tasks:
        if t.split == "gauntlet_dev":
            by_dom[t.domain].append(t)
    # 24 matched roots (3 per domain) for paired Basil-1B vs Basil-1B-TSD comparison
    tasks_24 = [t for dom in sorted(by_dom) for t in by_dom[dom][:3]]
    teacher_path = OUT_ROOT / "local_only_teacher_traces.jsonl"
    if teacher_path.exists():
        teacher_path.unlink()

    print(f"=== Stage F: Fixed-Point & TSD Analysis on {len(tasks_24)} matched roots ===", flush=True)
    base_res = analyze_checkpoint_fixed_points(
        "Rhine-AI/basil-1b", BASIL_1B_LOCAL, BASIL_1B_REV, tasks_24, seed=42, save_teacher_traces=teacher_path
    )
    tsd_res = analyze_checkpoint_fixed_points(
        "Rhine-AI/basil-1b-tsd", BASIL_1B_TSD_LOCAL, BASIL_1B_TSD_REV, tasks_24, seed=42, save_teacher_traces=teacher_path
    )

    # Paired Basil-TSD minus Basil-Base contrasts across R=1..4
    paired_tsd_vs_base: dict[str, Any] = {}
    for r in (1, 2, 3, 4):
        diffs = [
            (1.0 if t_row[f"r{r}_pass"] else 0.0) - (1.0 if b_row[f"r{r}_pass"] else 0.0)
            for b_row, t_row in zip(base_res["per_task"], tsd_res["per_task"])
        ]
        paired_tsd_vs_base[f"tsd_minus_base_R{r}"] = paired_bootstrap_ci(diffs)

    fwd_diffs = [
        float(t_row["r4_fwds"] - b_row["r4_fwds"])
        for b_row, t_row in zip(base_res["per_task"], tsd_res["per_task"])
    ]
    paired_tsd_vs_base["tsd_minus_base_R4_forward_passes"] = paired_bootstrap_ci(fwd_diffs)

    # Also paired Basil-TSD minus Basil-Base in reasoning mode (think=True, 16 matched roots)
    for r in (1, 4):
        t_diffs = [
            (1.0 if t_row[f"think_r{r}_pass"] else 0.0) - (1.0 if b_row[f"think_r{r}_pass"] else 0.0)
            for b_row, t_row in zip(base_res["per_task"], tsd_res["per_task"])
            if b_row[f"think_r{r}_pass"] is not None and t_row[f"think_r{r}_pass"] is not None
        ]
        if t_diffs:
            paired_tsd_vs_base[f"tsd_minus_base_think_R{r}"] = paired_bootstrap_ci(t_diffs)
    tfwd_diffs = [
        float(t_row["think_r4_fwds"] - b_row["think_r4_fwds"])
        for b_row, t_row in zip(base_res["per_task"], tsd_res["per_task"])
        if b_row["think_r4_fwds"] is not None and t_row["think_r4_fwds"] is not None
    ]
    if tfwd_diffs:
        paired_tsd_vs_base["tsd_minus_base_think_R4_forward_passes"] = paired_bootstrap_ci(tfwd_diffs)

    out = {
        "stage": "F",
        "basil_1b": base_res,
        "basil_1b_tsd": tsd_res,
        "paired_tsd_vs_base": paired_tsd_vs_base,
        "teacher_trace_note": (
            "Saved locally to local_only_teacher_traces.jsonl (NOT committed to public Git) because "
            "upstream Rhine-AI/basil-1b and basil-1b-tsd declare no SPDX license; license clearance "
            "is required prior to distillation training."
        ),
    }
    (OUT_ROOT / "stage_f_fixed_point_tsd.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== Stage F complete! Wrote stage_f_fixed_point_tsd.json ===", flush=True)


if __name__ == "__main__":
    main()
