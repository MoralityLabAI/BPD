#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Separate NDIF Extraction Contract for Inkling-2-Mini (Same Stagecraft Worlds).

Strict contract boundaries:
  1. Inky API (`tinker.thinkingmachines.dev`) is TEXT-ONLY and NEVER provides model activations!
  2. Activations for `thinkingmachines/inkling-2-mini` (`D=2304`, 24 physical layers, 3 looped middle passes
     `[B1=layers[11], B2=layers[17]]` = EXACTLY 6 matched visits!) are extracted exclusively through this
     separate NDIF `nnsight` remote contract (`model.session(remote=True)`), using ONLY already-authorized
     NDIF quota, `0 B` local weight download, and `0 MiB` local GPU VRAM!
  3. Extracts the EXACT SAME Stagecraft worlds (`train`, `dev`, `confirm` prefixes of the full cohort)
     so we can train model-specific `2304 -> 128` input projections on Inkling `train`, plug them into
     the 100% FROZEN Nanbeige4.3-3B shared semantic heads, and test transfer on `dev` + `confirm` with
     ZERO confirmation refit!

Run with an `nnsight >= 0.8.4` CPU Python environment (0 MiB local GPU).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.centipede_blc_bae_01.checkpoint_lock import (
    INKY_HIDDEN_SIZE,
    INKY_NDIF_MODEL_ID,
    INKY_VISIT_SPECS,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.stagecraft_blc_worlds import (
    flatten_plays,
    generate_full_500_100_200_cohort,
    generate_pilot_cohort,
)

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


def load_ndif_api_key() -> str:
    env_k = os.environ.get("NDIF_API_KEY", "").strip()
    if env_k:
        m = _UUID_RE.search(env_k)
        return m.group(0) if m else env_k
    for cand in (
        Path.home() / "OneDrive" / "Desktop" / "NDIF.txt",
        Path.home() / "Desktop" / "NDIF.txt",
    ):
        if cand.is_file():
            m = _UUID_RE.search(cand.read_text(encoding="utf-8", errors="ignore"))
            if m:
                return m.group(0)
    raise RuntimeError("NDIF API key not found (set NDIF_API_KEY or Desktop/NDIF.txt).")


def _resolve_true_false_ids(tok: Any) -> dict[str, Any]:
    out = {}
    for k, s in (("True_bare", "True"), ("False_bare", "False"), ("True_sp", " True"), ("False_sp", " False")):
        ids = tok.encode(s, add_special_tokens=False)
        out[k] = {"ids": [int(i) for i in ids], "single": len(ids) == 1}
    # Prompt ends with "Answer:\n", so bare "True"/"False" is primary!
    if out["True_bare"]["single"] and out["False_bare"]["single"]:
        out["selected_true_id"] = out["True_bare"]["ids"][0]
        out["selected_false_id"] = out["False_bare"]["ids"][0]
        out["variant"] = "bare"
    else:
        out["selected_true_id"] = out["True_sp"]["ids"][0]
        out["selected_false_id"] = out["False_sp"]["ids"][0]
        out["variant"] = "leading_space"
    return out


def extract_inky_split_ndif_batched(
    model: Any,
    plays: list[dict[str, Any]],
    true_id: int,
    false_id: int,
    *,
    batch_size: int = 16,
    label: str = "split",
) -> dict[str, Any]:
    """Correct NDIF session pattern: materialize per-session chunks cleanly (32-64 plays/session)."""
    llm = model.model.language_model
    softcap = float(getattr(llm.config, "final_logit_softcapping", 30.0) or 0.0)
    N = len(plays)
    prompts = [p["prompt_terminal"] for p in plays]

    H_6 = np.zeros((N, 6, INKY_HIDDEN_SIZE), dtype=np.float16)
    margins = np.zeros((N, 6), dtype=np.float32)
    p_true = np.zeros((N, 6), dtype=np.float32)
    top12_margin = np.zeros((N, 6), dtype=np.float32)
    p_top1 = np.zeros((N, 6), dtype=np.float32)
    neg_ent = np.zeros((N, 6), dtype=np.float32)
    term_margin = np.zeros((N,), dtype=np.float32)
    term_top12 = np.zeros((N,), dtype=np.float32)
    term_ptop1 = np.zeros((N,), dtype=np.float32)
    term_nent = np.zeros((N,), dtype=np.float32)
    parity_errs: list[float] = []

    t0 = time.perf_counter()
    # Chunk into sessions of 64 plays (4 batches of 16) with transient network retry
    session_chunk = batch_size * 4
    n_sessions = 0
    for s0 in range(0, N, session_chunk):
        s1 = min(s0 + session_chunk, N)
        n_sessions += 1
        last_exc: Exception | None = None
        for attempt in range(1, 5):
            try:
                with model.session(remote=True):
                    s_h = list().save()
                    s_m = list().save()
                    s_t12 = list().save()
                    s_pt1 = list().save()
                    s_ne = list().save()
                    s_tm = list().save()
                    s_tt12 = list().save()
                    s_tpt1 = list().save()
                    s_tne = list().save()
                    s_par = list().save()

                    for b0 in range(s0, s1, batch_size):
                        b1 = min(b0 + batch_size, s1)
                        with model.trace(prompts[b0:b1]) as tracer:
                            # 1. Capture ONLY raw hidden states during the 3 loop passes (ZERO early calls to llm.norm/lm_head!)
                            raw_hvs = []
                            for _ in tracer.iter[:3]:
                                raw_hvs.append(llm.layers[11].output[:, -1, :])
                                raw_hvs.append(llm.layers[17].output[:, -1, :])

                            # 2. Capture coda exit & native terminal logits BEFORE invoking llm.norm / model.lm_head!
                            l23 = llm.layers[23]
                            _, blocks_in23 = l23.inputs[0][:2]
                            out23 = l23.output
                            coda_mixed = llm.final_input(blocks_in23, out23)[0][:, -1, :]
                            logits_direct = model.output.logits[:, -1, :].float()

                            # 3. Now safely invoke frozen llm.norm + model.lm_head + exact logit_softcap after forward completion!
                            logits_head = model.lm_head(llm.norm(coda_mixed)).float()
                            if softcap > 0.0:
                                logits_head = torch.tanh(logits_head / softcap) * softcap
                            ld_cpu = logits_direct.detach().cpu()
                            lh_cpu = logits_head.detach().cpu()
                            s_par.append((ld_cpu - lh_cpu).abs().max())
                            s_tm.append(ld_cpu[:, true_id] - ld_cpu[:, false_id])
                            tt2 = torch.topk(ld_cpu, k=2, dim=-1).values
                            s_tt12.append(tt2[:, 0] - tt2[:, 1])
                            tlp = F.log_softmax(ld_cpu, dim=-1)
                            tpr = tlp.exp()
                            s_tpt1.append(tpr.max(dim=-1).values)
                            s_tne.append((tpr * tlp).sum(dim=-1))

                            # 4. Exact frozen native early-exit readouts for all 6 middle-loop visits
                            bh, bm, bt12, bpt1, bne = [], [], [], [], []
                            for hv in raw_hvs:
                                bh.append(hv.detach().to(torch.float16).cpu())
                                lv = model.lm_head(llm.norm(hv)).float()
                                if softcap > 0.0:
                                    lv = torch.tanh(lv / softcap) * softcap
                                lv = lv.detach().cpu()
                                mv = lv[:, true_id] - lv[:, false_id]
                                t2 = torch.topk(lv, k=2, dim=-1).values
                                lp = F.log_softmax(lv, dim=-1)
                                pr = lp.exp()
                                bm.append(mv)
                                bt12.append(t2[:, 0] - t2[:, 1])
                                bpt1.append(pr.max(dim=-1).values)
                                bne.append((pr * lp).sum(dim=-1))
                            s_h.append(torch.stack(bh, dim=1))
                            s_m.append(torch.stack(bm, dim=1))
                            s_t12.append(torch.stack(bt12, dim=1))
                            s_pt1.append(torch.stack(bpt1, dim=1))
                            s_ne.append(torch.stack(bne, dim=1))
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                print(f"[Inky NDIF {label}] chunk {s0}:{s1} attempt {attempt} failed: {exc}", flush=True)
                time.sleep(3.0 * attempt)
        if last_exc is not None:
            raise last_exc

        # Unpack materialized tensors for [s0:s1]
        h_cat = torch.cat(list(s_h), dim=0).numpy()
        m_cat = torch.cat(list(s_m), dim=0).numpy()
        t12_cat = torch.cat(list(s_t12), dim=0).numpy()
        pt1_cat = torch.cat(list(s_pt1), dim=0).numpy()
        ne_cat = torch.cat(list(s_ne), dim=0).numpy()
        tm_cat = torch.cat(list(s_tm), dim=0).numpy()
        tt12_cat = torch.cat(list(s_tt12), dim=0).numpy()
        tpt1_cat = torch.cat(list(s_tpt1), dim=0).numpy()
        tne_cat = torch.cat(list(s_tne), dim=0).numpy()

        H_6[s0:s1] = h_cat
        margins[s0:s1] = m_cat
        p_true[s0:s1] = 1.0 / (1.0 + np.exp(-np.clip(m_cat, -40.0, 40.0)))
        top12_margin[s0:s1] = t12_cat
        p_top1[s0:s1] = pt1_cat
        neg_ent[s0:s1] = ne_cat
        term_margin[s0:s1] = tm_cat
        term_top12[s0:s1] = tt12_cat
        term_ptop1[s0:s1] = tpt1_cat
        term_nent[s0:s1] = tne_cat
        parity_errs.extend(float(x.item()) for x in s_par)
        print(f"[Inky NDIF {label}] {s1}/{N} plays ({time.perf_counter()-t0:.1f}s, sessions={n_sessions})", flush=True)

    # Note: for Inkling's terminal readout (after C_6 coda), we use exact terminal margin at v=5 readout
    # alongside the 6 middle-loop visit activations & their native early-exit readouts!
    return {
        "H_6": H_6,
        "margins_visit": margins,
        "margins_with_coda_v5": np.concatenate([margins[:, :5], term_margin[:, None]], axis=1),
        "p_true": p_true,
        "top12_margin": top12_margin,
        "p_top1": p_top1,
        "neg_ent": neg_ent,
        "term_margin": term_margin,
        "term_top12": term_top12,
        "term_ptop1": term_ptop1,
        "term_nent": term_nent,
        "telemetry": {
            "n_plays": N,
            "n_sessions": n_sessions,
            "batch_size": batch_size,
            "max_coda_logit_parity_err": round(max(parity_errs) if parity_errs else 0.0, 6),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cohort", choices=("pilot", "full"), default="full")
    ap.add_argument("--n-train-roots", type=int, default=64)
    ap.add_argument("--n-dev-roots", type=int, default=32)
    ap.add_argument("--n-confirm-roots", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--extract-confirm", action="store_true")
    ap.add_argument("--only-confirm", action="store_true", help="Extract only confirm split and merge into existing receipt")
    args = ap.parse_args()

    assert not torch.cuda.is_initialized(), "Inky NDIF contract must use 0 MiB local GPU!"
    key = load_ndif_api_key()
    import nnsight
    from nnsight import CONFIG, TransformersModel

    CONFIG.API.APIKEY = key
    os.environ["NDIF_API_KEY"] = key

    who_before = nnsight.whoami()
    rem_before = who_before.get("runtime_limit", {}) if isinstance(who_before, dict) else {}
    print(f"[Inky NDIF] Account tags={who_before.get('tags')}, quota_before={rem_before}", flush=True)

    model = TransformersModel(INKY_NDIF_MODEL_ID, task="image-text-to-text")
    tok_info = _resolve_true_false_ids(model.tokenizer)
    true_id = int(tok_info["selected_true_id"])
    false_id = int(tok_info["selected_false_id"])
    print(f"[Inky NDIF] Token IDs: True={true_id}, False={false_id} ({tok_info['variant']})", flush=True)

    coh = generate_pilot_cohort() if args.cohort == "pilot" else generate_full_500_100_200_cohort()
    rec_path = args.out_dir / f"inky_ndif_extraction_receipt_{args.cohort}.json"
    split_telemetry: dict[str, Any] = {}
    if args.only_confirm:
        if rec_path.is_file():
            prev = json.loads(rec_path.read_text(encoding="utf-8"))
            split_telemetry.update(prev.get("splits", {}))
        split_specs = [("confirm", coh["splits"]["confirm"][: args.n_confirm_roots])]
    else:
        split_specs = [
            ("train", coh["splits"]["train"][: args.n_train_roots]),
            ("dev", coh["splits"]["dev"][: args.n_dev_roots]),
        ]
        if args.extract_confirm and "confirm" in coh["splits"]:
            split_specs.append(("confirm", coh["splits"]["confirm"][: args.n_confirm_roots]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sp_name, roots in split_specs:
        plays = flatten_plays(roots)
        res = extract_inky_split_ndif_batched(model, plays, true_id, false_id, batch_size=args.batch_size, label=sp_name)
        gt = np.array([p["gt_label"] for p in plays], dtype=np.int64)
        out_npz = args.out_dir / f"inky_ndif_{args.cohort}_{sp_name}.npz"
        np.savez(
            out_npz,
            H_6=res["H_6"],
            margins=res["margins_with_coda_v5"],
            margins_visit_raw=res["margins_visit"],
            term_margin=res["term_margin"],
            top12_margin=res["top12_margin"],
            p_top1=res["p_top1"],
            neg_ent=res["neg_ent"],
            term_top12=res["term_top12"],
            term_ptop1=res["term_ptop1"],
            term_nent=res["term_nent"],
            gt_label=gt,
            o1_label=np.array([p["o1_label"] for p in plays], dtype=np.int64),
            o2_label=np.array([p["o2_label"] for p in plays], dtype=np.int64),
            o3_label=np.array([p["o3_label"] for p in plays], dtype=np.int64),
            root_idx=np.array([p["root_idx"] for p in plays], dtype=np.int64),
            variant_idx=np.array([p["variant_idx"] for p in plays], dtype=np.int64),
        )
        res["telemetry"]["n_roots"] = len(roots)
        res["telemetry"]["npz_bytes"] = int(out_npz.stat().st_size)
        res["telemetry"]["terminal_raw_acc"] = round(float(np.mean((res["term_margin"] > 0.0) == gt)), 4)
        res["telemetry"]["pass0_b2_raw_acc"] = round(float(np.mean((res["margins_visit"][:, 1] > 0.0) == gt)), 4)
        res["telemetry"]["pass1_b2_raw_acc"] = round(float(np.mean((res["margins_visit"][:, 3] > 0.0) == gt)), 4)
        res["telemetry"]["pass2_b2_raw_acc"] = round(float(np.mean((res["margins_visit"][:, 5] > 0.0) == gt)), 4)
        split_telemetry[sp_name] = res["telemetry"]

    who_after = nnsight.whoami()
    rem_after = who_after.get("runtime_limit", {}) if isinstance(who_after, dict) else {}
    receipt = {
        "schema": "centipede-inky-ndif-extraction-contract-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": INKY_NDIF_MODEL_ID,
        "hidden_size": INKY_HIDDEN_SIZE,
        "visit_specs": list(INKY_VISIT_SPECS),
        "api_text_gives_activations": False,
        "local_weights_downloaded": False,
        "local_gpu_vram_mib": 0,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "ndif_account_tags": list(who_before.get("tags", [])) if isinstance(who_before, dict) else [],
        "ndif_quota_before": rem_before,
        "ndif_quota_after": rem_after,
        "token_ids": tok_info,
        "cohort": args.cohort,
        "splits": split_telemetry,
    }
    rec_path = args.out_dir / f"inky_ndif_extraction_receipt_{args.cohort}.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Inky NDIF COMPLETE] {rec_path.name}, quota_after={rem_after}", flush=True)


if __name__ == "__main__":
    main()
