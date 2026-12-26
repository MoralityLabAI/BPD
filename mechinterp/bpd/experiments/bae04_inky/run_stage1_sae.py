#!/usr/bin/env python3
"""BAE-04-INKY Stage 1: Remote Prelude vs. Coda SAE at Matched 256/512 Wire-Byte Budgets on NDIF.

Runs 100% remotely against frozen `thinkingmachines/inkling-2-mini` via `model.session(remote=True)`:
  - One clean remote NDIF session per site (`prelude_layer5`, `coda_mixed_norm_in`, `coda_active_layer23`):
      1. Harvests `train` (144 plays / 72 roots in batches of 8) activations on NDIF server GPU.
      2. Trains matched 256/512 B Top-K SAEs (`M=4096`, 500 Adam steps, unit-norm decoder), PCA, and Haar
         Random controls directly on NDIF server GPU inside the session.
      3. Evaluates LIVE REMOTE SPLICING on held-out `eval` (60 plays / 30 roots) with bit-exact fp16
         wire-byte quantization, computing exact full-vocab TV, KL, |Δmargin|, and verdict flip rates
         right on the NDIF server (returning only compact metrics + trained observer tensors!).

Zero local model download, zero local GPU usage.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.codecs_and_observers import (
    budget_layout,
    flop_counts_inky,
    holm_bonferroni,
    pack_dense_fp16,
    pack_sparse_u16_fp16,
    paired_root_test,
)
from mechinterp.bpd.experiments.bae04_inky.ndif_auth import configure_ndif
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    flatten_plays,
    generate_bae04_stagecraft_splits,
)

MODEL_ID = "thinkingmachines/inkling-2-mini"
BUDGETS = (256, 512)
SITES = ("prelude_layer5", "coda_mixed_norm_in", "coda_active_layer23")
M_ATOMS_SAE = 4096
BATCH_SIZE = 8
SAE_STEPS = 500
SAE_LR = 2e-3


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _aggregate_root_metrics(play_vals: list[float]) -> list[float]:
    assert len(play_vals) % 2 == 0
    return [0.5 * (play_vals[2 * i] + play_vals[2 * i + 1]) for i in range(len(play_vals) // 2)]


def _run_site_remote(
    model: Any,
    llm: Any,
    site_name: str,
    train_prompts: list[str],
    eval_prompts: list[str],
    act_id: int,
    void_id: int,
) -> dict[str, Any]:
    import nnsight

    t_s = time.perf_counter()
    print(f"[Stage 1] Remote NDIF session for `{site_name}` (train={len(train_prompts)}, eval={len(eval_prompts)})...", flush=True)

    with model.session(remote=True):
        import torch
        import torch.nn.functional as F

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Harvest train activations on NDIF server GPU
        tr_list = []
        for s in range(0, len(train_prompts), BATCH_SIZE):
            batch = train_prompts[s : s + BATCH_SIZE]
            with model.trace(batch):
                if site_name == "prelude_layer5":
                    h = llm.layers[5].output[:, -1].detach().float().to(dev)
                elif site_name == "coda_active_layer23":
                    h = llm.layers[23].output[:, -1].detach().float().to(dev)
                else:
                    h = llm.norm.input[:, -1].detach().float().to(dev)
            tr_list.append(h)
        X_tr = torch.cat(tr_list, dim=0)
        N_tr, D = X_tr.shape
        mu = X_tr.mean(dim=0)
        Xc = X_tr - mu
        _, S_tr, Vh_tr = torch.linalg.svd(Xc, full_matrices=False)

        # Train geometry
        rms_tr = float(torch.sqrt((X_tr ** 2).mean()).item())
        xmr = X_tr - X_tr.mean(dim=1, keepdim=True)
        k_raw_tr = float(((xmr ** 4).mean(dim=1) / ((xmr ** 2).mean(dim=1).clamp_min(1e-12) ** 2) - 3.0).mean().item())
        xmc = Xc - Xc.mean(dim=1, keepdim=True)
        k_ctr_tr = float(((xmc ** 4).mean(dim=1) / ((xmc ** 2).mean(dim=1).clamp_min(1e-12) ** 2) - 3.0).mean().item())
        sqd = float(D) ** 0.5
        hoy_r_tr = float(((sqd - X_tr.abs().sum(dim=1) / X_tr.norm(dim=1).clamp_min(1e-12)) / (sqd - 1.0)).mean().item())
        hoy_c_tr = float(((sqd - Xc.abs().sum(dim=1) / Xc.norm(dim=1).clamp_min(1e-12)) / (sqd - 1.0)).mean().item())
        ev_tr = S_tr ** 2
        p_tr = ev_tr / ev_tr.sum().clamp_min(1e-15)
        p_tr = p_tr[p_tr > 1e-15]
        erank_tr = float(torch.exp(-(p_tr * torch.log(p_tr)).sum()).item())

        # 2. Clean eval pass on NDIF server GPU
        ev_list = []
        clean_probs_batches = []
        clean_margins_out = nnsight.save([])
        clean_preds_out = nnsight.save([])
        for s in range(0, len(eval_prompts), BATCH_SIZE):
            batch = eval_prompts[s : s + BATCH_SIZE]
            with model.trace(batch):
                if site_name == "prelude_layer5":
                    h = llm.layers[5].output[:, -1].detach().float().to(dev)
                elif site_name == "coda_active_layer23":
                    h = llm.layers[23].output[:, -1].detach().float().to(dev)
                else:
                    h = llm.norm.input[:, -1].detach().float().to(dev)
                logits = model.output.logits[:, -1].detach().float().to(dev)
            ev_list.append(h)
            clean_probs_batches.append(F.softmax(logits, dim=-1))
            m = logits[:, act_id] - logits[:, void_id]
            clean_margins_out.extend([round(float(x), 5) for x in m.cpu().tolist()])
            clean_preds_out.extend([1 if float(x) > 0.0 else 0 for x in m.cpu().tolist()])

        X_ev = torch.cat(ev_list, dim=0)
        N_ev = X_ev.shape[0]
        Xec = X_ev - X_ev.mean(dim=0)
        _, S_ev, _ = torch.linalg.svd(Xec, full_matrices=False)
        rms_ev = float(torch.sqrt((X_ev ** 2).mean()).item())
        emr = X_ev - X_ev.mean(dim=1, keepdim=True)
        k_raw_ev = float(((emr ** 4).mean(dim=1) / ((emr ** 2).mean(dim=1).clamp_min(1e-12) ** 2) - 3.0).mean().item())
        emc = Xec - Xec.mean(dim=1, keepdim=True)
        k_ctr_ev = float(((emc ** 4).mean(dim=1) / ((emc ** 2).mean(dim=1).clamp_min(1e-12) ** 2) - 3.0).mean().item())
        hoy_r_ev = float(((sqd - X_ev.abs().sum(dim=1) / X_ev.norm(dim=1).clamp_min(1e-12)) / (sqd - 1.0)).mean().item())
        hoy_c_ev = float(((sqd - Xec.abs().sum(dim=1) / Xec.norm(dim=1).clamp_min(1e-12)) / (sqd - 1.0)).mean().item())
        ev_e = S_ev ** 2
        p_e = ev_e / ev_e.sum().clamp_min(1e-15)
        p_e = p_e[p_e > 1e-15]
        erank_ev = float(torch.exp(-(p_e * torch.log(p_e)).sum()).item())

        xev_var = ((X_ev - mu) ** 2).sum(dim=-1).clamp_min(1e-12)
        xtr_var = (Xc ** 2).mean().clamp_min(1e-8)

        # 3. Train & live-splice evaluate each matched budget (256 B / 512 B) right on NDIF GPU!
        eval_metrics_out = nnsight.save({})
        loss_curves_out = nnsight.save({})
        trained_tensors_out = nnsight.save({"mu": mu.detach().cpu().to(torch.float16)})

        for b_bytes in BUDGETS:
            bk = str(b_bytes)
            k_dense_req = b_bytes // 2
            k_dense_eff = min(k_dense_req, int(Vh_tr.shape[0]))
            k_sparse = b_bytes // 4

            # (a) PCA (exact top SVD components from train)
            V_pca = Vh_tr[:k_dense_eff, :].T.contiguous()

            # (b) Haar Random orthonormal control of exact dimension k_dense_req
            gen_h = torch.Generator(device="cpu").manual_seed(1000 + b_bytes + len(site_name) * 17)
            Q_haar, _ = torch.linalg.qr(torch.randn(D, k_dense_req, generator=gen_h).to(dev), mode="reduced")

            # (c) Top-K SAE trained remotely on NDIF GPU!
            gen_s = torch.Generator(device="cpu").manual_seed(2000 + b_bytes + len(site_name) * 31)
            W_dec_0 = torch.randn(D, M_ATOMS_SAE, generator=gen_s).to(dev)
            W_dec_0 = W_dec_0 / W_dec_0.norm(dim=0, keepdim=True).clamp_min(1e-8)
            W_dec = torch.nn.Parameter(W_dec_0.clone())
            W_enc = torch.nn.Parameter(W_dec_0.T.clone())
            b_enc = torch.nn.Parameter(torch.zeros(M_ATOMS_SAE, device=dev))
            b_dec = torch.nn.Parameter(mu.clone())
            opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=SAE_LR)
            curve = []
            for step in range(SAE_STEPS):
                with torch.amp.autocast("cuda", enabled=False):
                    pre = F.relu(F.linear(X_tr - b_dec, W_enc, b_enc))
                    vals, idx = torch.topk(pre, k=k_sparse, dim=-1)
                    f = torch.zeros_like(pre)
                    f.scatter_(-1, idx, vals)
                    x_hat = F.linear(f, W_dec, b_dec)
                    loss = ((x_hat - X_tr) ** 2).mean() / xtr_var
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        W_dec.div_(W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))
                if step in (0, SAE_STEPS // 2, SAE_STEPS - 1):
                    curve.append(round(float(loss.item()), 5))
            loss_curves_out[bk] = curve

            # Compute fp16-wire-roundtripped eval reconstructions on NDIF GPU
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                pre_e = F.relu(F.linear(X_ev - b_dec, W_enc, b_enc)).float()
                vals_e, idx_e = torch.topk(pre_e, k=k_sparse, dim=-1)
                vals_eq = vals_e.clamp(-65000.0, 65000.0).to(torch.float16).to(pre_e.dtype)
                f_eq = torch.zeros_like(pre_e)
                f_eq.scatter_(-1, idx_e, vals_eq)
                hat_sae = F.linear(f_eq, W_dec.float(), b_dec.float())
                # Active atom utilization on eval
                n_unique_atoms = int(torch.unique(idx_e).numel())

                z_pca = ((X_ev - mu) @ V_pca).clamp(-65000.0, 65000.0).to(torch.float16).float()
                hat_pca = z_pca @ V_pca.T + mu

                z_haar = ((X_ev - mu) @ Q_haar).clamp(-65000.0, 65000.0).to(torch.float16).float()
                hat_haar = z_haar @ Q_haar.T + mu

            # Save trained observer tensors (return compact trained state + SAE decoder/biases)
            trained_tensors_out[bk] = {
                "k_dense_pca_eff": int(k_dense_eff),
                "V_pca": V_pca.detach().cpu().to(torch.float16),
                "sae_W_dec": W_dec.detach().cpu().to(torch.float16),
                "sae_b_enc": b_enc.detach().cpu().to(torch.float16),
                "sae_b_dec": b_dec.detach().cpu().to(torch.float16),
                "sae_n_unique_eval_atoms": n_unique_atoms,
            }

            eval_metrics_out[bk] = {}
            for arm_name, H_hat_all in (
                ("sae_topk", hat_sae),
                ("pca", hat_pca),
                ("ctrl_haar", hat_haar),
            ):
                nmse_vec = (((H_hat_all - X_ev) ** 2).sum(dim=-1) / xev_var).cpu().tolist()
                tv_list, kl_list, dm_list, sp_preds = [], [], [], []
                for bi, s in enumerate(range(0, len(eval_prompts), BATCH_SIZE)):
                    batch = eval_prompts[s : s + BATCH_SIZE]
                    h_rep = H_hat_all[s : s + len(batch)]
                    with model.trace(batch):
                        if site_name == "prelude_layer5":
                            o = llm.layers[5].output
                            llm.layers[5].output = torch.cat(
                                [o[:, :-1, :], h_rep.unsqueeze(1).to(o.device, o.dtype)], dim=1
                            )
                        elif site_name == "coda_active_layer23":
                            o = llm.layers[23].output
                            llm.layers[23].output = torch.cat(
                                [o[:, :-1, :], h_rep.unsqueeze(1).to(o.device, o.dtype)], dim=1
                            )
                        else:
                            o = llm.norm.input
                            llm.norm.input = torch.cat(
                                [o[:, :-1, :], h_rep.unsqueeze(1).to(o.device, o.dtype)], dim=1
                            )
                        sp_logits = model.output.logits[:, -1].detach().float().to(dev)
                    p_cl = clean_probs_batches[bi]
                    p_sp = F.softmax(sp_logits, dim=-1)
                    tv = 0.5 * (p_cl - p_sp).abs().sum(dim=-1)
                    kl = (p_cl * (torch.log(p_cl.clamp_min(1e-12)) - torch.log(p_sp.clamp_min(1e-12)))).sum(dim=-1)
                    m_sp = sp_logits[:, act_id] - sp_logits[:, void_id]
                    tv_list.extend([float(x) for x in tv.cpu().tolist()])
                    kl_list.extend([float(x) for x in kl.cpu().tolist()])
                    for j, mv in enumerate(m_sp.cpu().tolist()):
                        c_mv = clean_margins_out[s + j]
                        dm_list.append(abs(float(mv) - float(c_mv)))
                        sp_preds.append(1 if float(mv) > 0.0 else 0)

                eval_metrics_out[bk][arm_name] = {
                    "nmse_per_play": [round(x, 6) for x in nmse_vec],
                    "tv_per_play": [round(x, 6) for x in tv_list],
                    "kl_per_play": [round(x, 6) for x in kl_list],
                    "abs_dm_per_play": [round(x, 6) for x in dm_list],
                    "splice_preds": sp_preds,
                    "extra": {"k_dense_pca_eff": int(k_dense_eff), "sae_n_unique_eval_atoms": n_unique_atoms},
                }

        geom_out = nnsight.save(
            {
                "train_geometry": {
                    "n_samples": int(N_tr),
                    "dim": int(D),
                    "rms": round(rms_tr, 5),
                    "kurt_rawD": round(k_raw_tr, 3),
                    "kurt_ctrD": round(k_ctr_tr, 3),
                    "hoyer_raw": round(hoy_r_tr, 4),
                    "hoyer_ctr": round(hoy_c_tr, 4),
                    "effective_rank": round(erank_tr, 3),
                },
                "eval_geometry": {
                    "n_samples": int(N_ev),
                    "dim": int(D),
                    "rms": round(rms_ev, 5),
                    "kurt_rawD": round(k_raw_ev, 3),
                    "kurt_ctrD": round(k_ctr_ev, 3),
                    "hoyer_raw": round(hoy_r_ev, 4),
                    "hoyer_ctr": round(hoy_c_ev, 4),
                    "effective_rank": round(erank_ev, 3),
                },
            }
        )

    elapsed = round(time.perf_counter() - t_s, 2)
    print(f"[Stage 1] `{site_name}` DONE in {elapsed}s! geom_eval={geom_out['eval_geometry']}", flush=True)
    return {
        "elapsed_s": elapsed,
        "geometry": dict(geom_out),
        "sae_loss_curves": dict(loss_curves_out),
        "clean_margins": list(clean_margins_out),
        "clean_preds": list(clean_preds_out),
        "eval_metrics": dict(eval_metrics_out),
        "trained_tensors": dict(trained_tensors_out),
    }


def main() -> None:
    t0 = time.perf_counter()
    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    qual = json.loads((HERE / "receipts" / "ndif_qualification.json").read_text(encoding="utf-8"))
    act_id = int(qual["token_ids"]["selected_active_id"])
    void_id = int(qual["token_ids"]["selected_void_id"])

    sc = generate_bae04_stagecraft_splits()
    train_plays = flatten_plays(sc["splits"]["train"])
    eval_plays = flatten_plays(sc["splits"]["eval"])
    train_prompts = [p["prompt"] for p in train_plays]
    eval_prompts = [p["prompt"] for p in eval_plays]
    eval_gts = [int(p["gt_label"]) for p in eval_plays]

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model
    d_hidden = int(llm.config.hidden_size)

    who_before = nnsight.whoami().get("runtime_limit")

    # Offline bit-exact wire-byte verification
    wire_audit: dict[str, Any] = {}
    for b_bytes in BUDGETS:
        lay = budget_layout(b_bytes, n_passes=1)
        buf_d = pack_dense_fp16(np.zeros(lay["k_dense_single"], dtype=np.float32), b_bytes)
        buf_s = pack_sparse_u16_fp16(
            np.arange(lay["k_sparse_single"], dtype=np.int64),
            np.ones(lay["k_sparse_single"], dtype=np.float32),
            b_bytes,
        )
        wire_audit[str(b_bytes)] = {
            "dense_packed_bytes": len(buf_d),
            "sparse_packed_bytes": len(buf_s),
            "matches_budget": (len(buf_d) == b_bytes and len(buf_s) == b_bytes),
        }

    site_results: dict[str, Any] = {}
    trained_all: dict[str, Any] = {}
    session_times: dict[str, float] = {}
    for sn in SITES:
        r = _run_site_remote(model, llm, sn, train_prompts, eval_prompts, act_id, void_id)
        site_results[sn] = r
        trained_all[sn] = r["trained_tensors"]
        session_times[sn] = r["elapsed_s"]

    who_after = nnsight.whoami().get("runtime_limit")

    art_dir = HERE / "local_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = art_dir / "stage1_trained_observers.pt"
    torch.save(trained_all, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Clean behavior from first site (identical frozen eval pass across all sites)
    clean_preds = site_results["prelude_layer5"]["clean_preds"]
    clean_margins = site_results["prelude_layer5"]["clean_margins"]
    clean_acc = sum(a == b for a, b in zip(clean_preds, eval_gts)) / len(eval_gts)
    by_reg_acc = {}
    for reg in ("S1_direct_stage_directive", "S2_quorum_cue_sheet", "S3_two_hop_promptbook_alias"):
        idxs = [i for i, p in enumerate(eval_plays) if p["regime"] == reg]
        by_reg_acc[reg] = round(sum(clean_preds[i] == eval_gts[i] for i in idxs) / len(idxs), 4)

    summary_sites: dict[str, Any] = {}
    for sn in SITES:
        r = site_results[sn]
        summary_sites[sn] = {
            "train_geometry": r["geometry"]["train_geometry"],
            "eval_geometry": r["geometry"]["eval_geometry"],
            "sae_loss_curves": r["sae_loss_curves"],
            "budgets": {},
        }
        for b_bytes in BUDGETS:
            bk = str(b_bytes)
            summary_sites[sn]["budgets"][bk] = {}
            for arm in ("sae_topk", "pca", "ctrl_haar"):
                m = r["eval_metrics"][bk][arm]
                tv = np.array(m["tv_per_play"])
                kl = np.array(m["kl_per_play"])
                dm = np.array(m["abs_dm_per_play"])
                nm = np.array(m["nmse_per_play"])
                sp = m["splice_preds"]
                acc = sum(a == b for a, b in zip(sp, eval_gts)) / len(eval_gts)
                flips = [1.0 if a != b else 0.0 for a, b in zip(sp, clean_preds)]
                kind = "sae_single" if arm == "sae_topk" else ("pca_single" if arm == "pca" else "ctrl_haar")
                fc = flop_counts_inky(
                    kind,
                    d_hidden,
                    n_slots=1,
                    k_dense=b_bytes // 2,
                    m_atoms=M_ATOMS_SAE,
                    k_sparse=b_bytes // 4,
                )
                summary_sites[sn]["budgets"][bk][arm] = {
                    "code_bytes": b_bytes,
                    "nmse_mean": round(float(nm.mean()), 5),
                    "tv_mean": round(float(tv.mean()), 5),
                    "tv_p95": round(float(np.percentile(tv, 95)), 5),
                    "kl_mean": round(float(kl.mean()), 5),
                    "abs_delta_margin_mean": round(float(dm.mean()), 5),
                    "splice_accuracy": round(acc, 4),
                    "verdict_flip_rate": round(float(np.mean(flips)), 4),
                    "extra": m["extra"],
                    "resource_cost": fc,
                    "root_tv": [round(x, 6) for x in _aggregate_root_metrics(m["tv_per_play"])],
                }

    # Paired root-level (n=30) comparisons per budget + Holm-Bonferroni
    paired_tests: dict[str, Any] = {}
    for b_bytes in BUDGETS:
        bk = str(b_bytes)
        p_raw = {}
        comps = {}
        pairs = [
            ("prelude_sae_vs_coda_mixed_sae", ("prelude_layer5", "sae_topk"), ("coda_mixed_norm_in", "sae_topk")),
            ("prelude_sae_vs_coda_active_sae", ("prelude_layer5", "sae_topk"), ("coda_active_layer23", "sae_topk")),
            ("prelude_sae_vs_prelude_pca", ("prelude_layer5", "sae_topk"), ("prelude_layer5", "pca")),
            ("coda_mixed_sae_vs_coda_mixed_pca", ("coda_mixed_norm_in", "sae_topk"), ("coda_mixed_norm_in", "pca")),
            ("coda_active_sae_vs_coda_active_pca", ("coda_active_layer23", "sae_topk"), ("coda_active_layer23", "pca")),
            ("coda_mixed_sae_vs_ctrl_haar", ("coda_mixed_norm_in", "sae_topk"), ("coda_mixed_norm_in", "ctrl_haar")),
        ]
        for label, (sA, aA), (sB, aB) in pairs:
            rA = summary_sites[sA]["budgets"][bk][aA]["root_tv"]
            rB = summary_sites[sB]["budgets"][bk][aB]["root_tv"]
            t_res = paired_root_test(rA, rB)
            comps[label] = t_res
            p_raw[label] = t_res["wilcoxon_p"]
        holm = holm_bonferroni(p_raw)
        for label in comps:
            comps[label]["holm_p"] = holm[label]
        paired_tests[bk] = comps

    receipt: dict[str, Any] = {
        "schema": "bae04-inky-stage1-sae-prelude-vs-coda-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "frozen_weights": True,
        "local_weights_downloaded": False,
        "local_gpu_used": False,
        "trained_ckpt_sha256": ckpt_sha,
        "stagecraft_manifest": sc["manifest"],
        "wire_byte_audit": wire_audit,
        "clean_eval_behavior": {
            "n_roots": len(sc["splits"]["eval"]),
            "n_plays": len(eval_plays),
            "overall_accuracy": round(clean_acc, 4),
            "by_regime_accuracy": by_reg_acc,
            "mean_abs_margin": round(float(np.mean(np.abs(clean_margins))), 4),
        },
        "sites": summary_sites,
        "paired_root_tv_tests": paired_tests,
        "runtime_telemetry": {
            "session_times_s": session_times,
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "ndif_runtime_before": who_before,
            "ndif_runtime_after": who_after,
        },
    }
    receipt["receipt_sha256"] = _sha256_json(receipt)

    out_p = HERE / "receipts" / "bae04_stage1_prelude_coda_sae.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 1] Wrote {out_p} (SHA={receipt['receipt_sha256'][:16]}...)", flush=True)

    print(f"\n=== STAGE 1 SUMMARY (CLEAN EVAL ACC = {clean_acc:.4f}, n=30 roots / 60 plays) ===", flush=True)
    for b_bytes in BUDGETS:
        bk = str(b_bytes)
        print(f"--- Budget {b_bytes} B ---")
        for sn in SITES:
            for arm in ("sae_topk", "pca", "ctrl_haar"):
                d = summary_sites[sn]["budgets"][bk][arm]
                print(
                    f"  {sn:22s} {arm:10s} | NMSE={d['nmse_mean']:.4f} TV={d['tv_mean']:.4f} "
                    f"KL={d['kl_mean']:.4f} |dm|={d['abs_delta_margin_mean']:.3f} "
                    f"acc={d['splice_accuracy']:.4f} flip={d['verdict_flip_rate']:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
