#!/usr/bin/env python3
"""BAE-HARDEN-01 Part C: Fresh Root-Disjoint NDIF Live Qualification on Inkling-2-Mini (26B).

Executes 100% remotely against frozen `thinkingmachines/inkling-2-mini` via FREE NDIF
(`model.session(remote=True)`, 0 MiB local GPU, 0 local model weights) in clean, resumable stages:

  Stage 1 (`--stage harvest`):
    - Forward-only harvest of all 5 root-disjoint fresh splits (`train_seen [144]`,
      `cal_split [32]`, `eval_seen [48]`, `eval_unseen [48]`, `eval_decoys [16]`) + identity
      splice parity check (`max_tv == 0.0`).
    - Exact 3-pass backward adjoint harvest (`[B1, B2]`) STRICTLY on `train_seen` (`144` plays)!
      ZERO backward pass is ever run on `cal_split`, `eval_seen`, `eval_unseen`, or `eval_decoys`.

  Stage 2 (`--stage freeze`):
    - Trains and FREEZES all adversarial observers & shams strictly on `train_seen` (`H_tr, L_tr, M_tr`)
      on CPU (`torch.set_num_threads(1)`, 0 GPU, 0 NDIF), recording SHA-256 checksums in
      `receipts/frozen_observers_manifest.json` BEFORE any live eval splice is opened!

  Stage 3 (`--stage c1`):
    - Live 26B transformer reconstruction splices across `cal_split`, `eval_seen`, and `eval_unseen`
      at 256 B & 512 B (plus 2 B direct margin floor).
    - Measures full-vocab TV (`201,024` tokens), non-target vocab TV, non-target conditional TV,
      non-target logit RMS, KL, `|Δmargin|`, verdict preservation, AND exact split-conformal
      uncertainty coverage (`alpha=0.10`, Clopper-Pearson 95% CIs, separately on seen & unseen!).

  Stage 4 (`--stage c234`):
    - Live 26B transformer counterfactual interventions on:
        * C2_seen_flip (`32` directed swaps, `16` roots, seen rules) — BOTH `k=8` AND `full_code`!
        * C2_unseen_flip (`32` directed swaps, `16` roots, unseen rules + Pool-B entities!)
        * C3_seen_paraphrase (`16` label-preserving swaps — false causal attribution #1!)
        * C3_unseen_paraphrase (`16` label-preserving swaps — false causal attribution #1 OOD!)
        * C4_decoys (`16` off-target Pool-C decoy swaps — false causal attribution #2!)
    - Measures full-vocab TV vs `full_state_swap_ceiling`, normalized live intervention error,
      margin recovery `% ceiling`, non-target distortion, true flip rate, spurious flip rate,
      and false-attribution ratios, with paired root bootstrap 95% CIs + Wilcoxon + Holm!

  Stage 5 (`--stage c5`):
    - Live multi-pass recurrent transition dissection (`Pass-0 only`, `Pass-1 only`, `Pass-2 only`,
      `Pass-0+1 only`, `All 3 passes`) proving empirically whether transitions flow through
      recurrent middle passes or strictly overwrite the final Pass-2 loop exit!
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats as stats
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adversarial_observers import (  # noqa: E402
    apply_observer,
    build_counterfactual_swap_delta,
    fit_direct_margin_2b,
    fit_looped_bibae,
    fit_margin_plus_pca,
    fit_multipass_topk_sae,
    fit_per_pass_standardizer,
    fit_per_visit_pca,
    fit_trajectory_pca,
    split_evenly,
)
from fresh_stagecraft_primeenv import generate_fresh_harden_cohorts  # noqa: E402
from ndif_auth import configure_ndif  # noqa: E402
from part_a_cpu_reconstruction import holm_bonferroni, paired_root_stats  # noqa: E402

RECEIPTS_DIR = HERE / "receipts"
DEFAULT_CACHE_DIR = Path(os.environ.get("BAE_HARDEN_CACHE_DIR", str(Path(tempfile.gettempdir()) / "bae_harden_01_cache")))
MODEL_ID = "thinkingmachines/inkling-2-mini"
ACT_ID = 199285   # " ACTIVE"
VOID_ID = 199310  # " VOID"
FWD_BS = 8
BWD_BS = 2


def _with_ndif_retry(fn: Any, label: str, max_attempts: int = 8, base_sleep: float = 15.0) -> Any:
    """Retry transient NDIF 503 / backend reconnect errors with bounded backoff."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_transient = ("503" in msg) or ("temporarily unavailable" in msg) or ("reconnecting" in msg) or ("timeout" in msg)
            if (not is_transient) or (attempt == max_attempts):
                raise
            wait_s = min(90.0, base_sleep * attempt)
            print(f"  [NDIF retry {attempt}/{max_attempts}] `{label}` hit transient error: {exc!s:.140s}; sleeping {wait_s:.0f}s...", flush=True)
            time.sleep(wait_s)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 5), round(hi, 5))


def _flatten_cohort_plays(cohorts: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for sp_name, roots in cohorts["splits"].items():
        plays = []
        for r in roots:
            order = ["orig", "polarity_flip"]
            if "paraphrase" in r["plays"]:
                order.append("paraphrase")
            if sp_name == "eval_decoys":
                order = ["orig"]
            for pk in order:
                p = r["plays"][pk]
                plays.append({
                    "root_id": r["root_id"],
                    "seed": r["seed"],
                    "split": sp_name,
                    "regime": r["regime"],
                    "rule_seen": r["rule_seen"],
                    "play_kind": pk,
                    "gt_status": p["gt_status"],
                    "gt_label": p["gt_label"],
                    "prompt_sha256": p["prompt_sha256"],
                    "prompt": p["prompt"],
                })
        out[sp_name] = plays
    return out


# =============================================================================
# Stage 1: Fresh NDIF Forward Harvest + Train-Only 3-Pass Adjoint Harvest
# =============================================================================


def stage_harvest(cache_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cohorts = generate_fresh_harden_cohorts()
    flat = _flatten_cohort_plays(cohorts)

    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    who_before = nnsight.whoami().get("runtime_limit")
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model

    # 1A. Forward-only harvest of all 5 splits + exact identity splice parity check
    all_split_names = ["train_seen", "cal_split", "eval_seen", "eval_unseen", "eval_decoys"]
    all_prompts: list[str] = []
    offsets: dict[str, tuple[int, int]] = {}
    for sp in all_split_names:
        s0 = len(all_prompts)
        all_prompts.extend([p["prompt"] for p in flat[sp]])
        offsets[sp] = (s0, len(all_prompts))

    print(f"[C0] Forward-only NDIF harvest of {len(all_prompts)} fresh plays + identity splice parity...", flush=True)
    t_fwd = time.perf_counter()

    def _run_fwd_session() -> dict[str, Any]:
        with model.session(remote=True):
            import torch
            import torch.nn.functional as F

            b1_l, b2_l, m_l, top1_l = [], [], [], []
            probe_clean_p = None
            for s in range(0, len(all_prompts), FWD_BS):
                batch = all_prompts[s : s + FWD_BS]
                b1_b, b2_b = [], []
                with model.trace(batch) as tracer:
                    for _ in tracer.iter[:3]:
                        b1_b.append(llm.layers[11].output[:, -1].detach().to(torch.float16).cpu())
                        b2_b.append(llm.layers[17].output[:, -1].detach().to(torch.float16).cpu())
                    logits = model.output.logits[:, -1].detach().float()
                b1_l.append(torch.stack(b1_b, dim=1))
                b2_l.append(torch.stack(b2_b, dim=1))
                m_l.append((logits[:, ACT_ID] - logits[:, VOID_ID]).cpu())
                top1_l.append(logits.argmax(dim=-1).cpu())
                if s == 0:
                    probe_clean_p = F.softmax(logits, dim=-1)

            pb_b1 = b1_l[0]
            pb_b2 = b2_l[0]
            with model.trace(all_prompts[:FWD_BS]) as tracer:
                for p_idx in tracer.iter[:3]:
                    o11 = llm.layers[11].output
                    llm.layers[11].output = torch.cat(
                        [o11[:, :-1, :], pb_b1[:, p_idx, :].unsqueeze(1).to(o11.device, o11.dtype)], dim=1
                    )
                    o17 = llm.layers[17].output
                    llm.layers[17].output = torch.cat(
                        [o17[:, :-1, :], pb_b2[:, p_idx, :].unsqueeze(1).to(o17.device, o17.dtype)], dim=1
                    )
                id_logits = model.output.logits[:, -1].detach().float()
            id_tv = 0.5 * (probe_clean_p - F.softmax(id_logits, dim=-1)).abs().sum(dim=-1)

            saved = nnsight.save({
                "B1": torch.cat(b1_l, dim=0),
                "B2": torch.cat(b2_l, dim=0),
                "margins": torch.cat(m_l, dim=0),
                "top1_ids": torch.cat(top1_l, dim=0),
                "identity_splice_max_tv": float(id_tv.max().item()),
            })
        return dict(saved)

    fwd_out = _with_ndif_retry(_run_fwd_session, "C0_forward_harvest")
    fwd_s = round(time.perf_counter() - t_fwd, 2)
    print(f"[C0] Forward harvest DONE in {fwd_s}s! identity_splice_max_tv={fwd_out['identity_splice_max_tv']:.6e}", flush=True)

    # 1B. Exact 3-pass backward adjoints STRICTLY on train_seen (144 plays in 3 chunks of 48, ZERO eval backward!)
    tr_prompts = [p["prompt"] for p in flat["train_seen"]]
    assert len(tr_prompts) == 144
    chunk_sz = 48
    g1_chunks, g2_chunks, bwd_times = [], [], []
    for ci in range(0, len(tr_prompts), chunk_sz):
        c_prompts = tr_prompts[ci : ci + chunk_sz]
        c_name = f"train_bwd_c{ci // chunk_sz}"
        t_c = time.perf_counter()
        print(f"[C0] Train-ONLY adjoint session `{c_name}` ({len(c_prompts)} plays, bwd_bs={BWD_BS})...", flush=True)

        def _run_bwd_chunk(cp: list[str] = c_prompts) -> dict[str, Any]:
            with model.session(remote=True):
                import gc
                import torch

                D = int(llm.config.hidden_size)
                g1_l, g2_l = [], []
                for s in range(0, len(cp), BWD_BS):
                    batch = cp[s : s + BWD_BS]
                    bsz = len(batch)
                    eps1 = [torch.nn.Parameter(torch.zeros(bsz, D)) for _ in range(3)]
                    eps2 = [torch.nn.Parameter(torch.zeros(bsz, D)) for _ in range(3)]
                    with model.trace(batch) as tracer:
                        for p_idx in tracer.iter[:3]:
                            o11 = llm.layers[11].output
                            e1 = eps1[p_idx].unsqueeze(1).to(o11.device, o11.dtype)
                            llm.layers[11].output = torch.cat([o11[:, :-1, :], o11[:, -1:, :] + e1], dim=1)
                            o17 = llm.layers[17].output
                            e2 = eps2[p_idx].unsqueeze(1).to(o17.device, o17.dtype)
                            llm.layers[17].output = torch.cat([o17[:, :-1, :], o17[:, -1:, :] + e2], dim=1)
                        logits = model.output.logits[:, -1].float()
                        margins = logits[:, ACT_ID] - logits[:, VOID_ID]
                        margins.sum().backward()
                    g1_l.append(torch.stack([p.grad.detach().to(torch.float16).cpu() for p in eps1], dim=1))
                    g2_l.append(torch.stack([p.grad.detach().to(torch.float16).cpu() for p in eps2], dim=1))
                    del eps1, eps2
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                saved = nnsight.save({"G1": torch.cat(g1_l, dim=0), "G2": torch.cat(g2_l, dim=0)})
            return dict(saved)

        c_out = _with_ndif_retry(_run_bwd_chunk, c_name)
        el_c = round(time.perf_counter() - t_c, 2)
        bwd_times.append(el_c)
        g1_chunks.append(c_out["G1"])
        g2_chunks.append(c_out["G2"])
        print(
            f"[C0] `{c_name}` DONE in {el_c}s! G1_rms={float(c_out['G1'].float().pow(2).mean().sqrt()):.5f} "
            f"G2_rms={float(c_out['G2'].float().pow(2).mean().sqrt()):.5f}",
            flush=True,
        )

    who_after = nnsight.whoami().get("runtime_limit")

    # Slice forward data by split & compute clean competence audit
    split_tensors: dict[str, dict[str, Any]] = {}
    clean_audit: dict[str, Any] = {}
    for sp in all_split_names:
        s0, s1 = offsets[sp]
        b1 = fwd_out["B1"][s0:s1]
        b2 = fwd_out["B2"][s0:s1]
        m = fwd_out["margins"][s0:s1]
        t1 = fwd_out["top1_ids"][s0:s1]
        gt = torch.tensor([p["gt_label"] for p in flat[sp]], dtype=torch.long)
        pred = (m > 0.0).long()
        acc = float((pred == gt).float().mean().item())
        by_kind: dict[str, Any] = {}
        for pk in sorted({p["play_kind"] for p in flat[sp]}):
            idxs = [i for i, p in enumerate(flat[sp]) if p["play_kind"] == pk]
            pk_acc = float((pred[idxs] == gt[idxs]).float().mean().item())
            pk_abs_m = float(m[idxs].abs().mean().item())
            by_kind[pk] = {"n": len(idxs), "acc": round(pk_acc, 5), "mean_abs_margin": round(pk_abs_m, 4)}
        by_reg: dict[str, Any] = {}
        for reg in sorted({p["regime"] for p in flat[sp]}):
            idxs = [i for i, p in enumerate(flat[sp]) if p["regime"] == reg]
            by_reg[reg] = {
                "n": len(idxs),
                "acc": round(float((pred[idxs] == gt[idxs]).float().mean().item()), 5),
                "mean_abs_margin": round(float(m[idxs].abs().mean().item()), 4),
            }
        clean_audit[sp] = {
            "n_plays": len(flat[sp]),
            "overall_acc": round(acc, 5),
            "mean_abs_margin": round(float(m.abs().mean().item()), 4),
            "top1_is_act_or_void_frac": round(float(((t1 == ACT_ID) | (t1 == VOID_ID)).float().mean().item()), 5),
            "by_play_kind": by_kind,
            "by_regime": by_reg,
        }
        split_tensors[sp] = {
            "B1": b1,
            "B2": b2,
            "margins": m,
            "top1_ids": t1,
            "gt_labels": gt,
            "plays": flat[sp],
        }

    split_tensors["train_seen"]["G1"] = torch.cat(g1_chunks, dim=0)
    split_tensors["train_seen"]["G2"] = torch.cat(g2_chunks, dim=0)
    assert torch.isfinite(split_tensors["train_seen"]["G1"]).all()
    assert torch.isfinite(split_tensors["train_seen"]["G2"]).all()

    cache_p = cache_dir / "fresh_inky_harvest.pt"
    bundle = {
        "schema": "bae-harden-01-fresh-inky-harvest-v1",
        "model_id": MODEL_ID,
        "act_id": ACT_ID,
        "void_id": VOID_ID,
        "cohort_manifest": cohorts["manifest"],
        "splits": split_tensors,
        "eval_backward_performed": False,
    }
    torch.save(bundle, cache_p)
    cache_sha = _sha256_bytes(cache_p.read_bytes())

    g1_rms = [round(float(split_tensors["train_seen"]["G1"][:, p].float().pow(2).mean().sqrt()), 6) for p in range(3)]
    g2_rms = [round(float(split_tensors["train_seen"]["G2"][:, p].float().pow(2).mean().sqrt()), 6) for p in range(3)]

    receipt = {
        "schema": "bae-harden-01-part-c0-fresh-harvest-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "token_ids": {"active": ACT_ID, "void": VOID_ID},
        "eval_backward_performed": False,
        "identity_splice_max_tv": round(float(fwd_out["identity_splice_max_tv"]), 8),
        "cohort_manifest_sha256": _sha256_json(cohorts["manifest"]),
        "external_cache_sha256": cache_sha,
        "external_cache_size_mb": round(cache_p.stat().st_size / (1024 * 1024), 3),
        "train_only_adjoint_rms_by_pass": {"B1": g1_rms, "B2": g2_rms},
        "clean_model_competence": clean_audit,
        "timing_s": {"forward_all_splits": fwd_s, "train_bwd_chunks": bwd_times, "total": round(time.perf_counter() - t0, 2)},
        "ndif_runtime_before": who_before,
        "ndif_runtime_after": who_after,
    }
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RECEIPTS_DIR / "part_c0_fresh_harvest_manifest.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C0] Wrote {out_p.name} | clean_acc={ {k: v['overall_acc'] for k, v in clean_audit.items()} }", flush=True)
    return receipt


# =============================================================================
# Stage 2: Freeze ALL Adversarial Observers Strictly on train_seen (CPU, 0 NDIF)
# =============================================================================


def _hash_observer(obs: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(str(obs["kind"]).encode("utf-8"))
    for k in sorted(obs.keys()):
        v = obs[k]
        if isinstance(v, torch.Tensor):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().float().numpy().tobytes())
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            h.update(k.encode("utf-8"))
            for t in v:
                h.update(t.detach().cpu().float().numpy().tobytes())
        elif isinstance(v, torch.nn.Module):
            for pn, pv in sorted(v.state_dict().items()):
                h.update(pn.encode("utf-8"))
                h.update(pv.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def stage_freeze(cache_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert not torch.cuda.is_initialized(), "Freeze stage must remain strictly CPU-only!"
    torch.set_num_threads(1)
    torch.manual_seed(20261231)
    rng = np.random.default_rng(20261231)

    harvest_p = cache_dir / "fresh_inky_harvest.pt"
    bundle = torch.load(harvest_p, map_location="cpu", weights_only=False)
    tr = bundle["splits"]["train_seen"]
    H_tr = torch.cat([tr["B1"].float(), tr["B2"].float()], dim=-1)  # [144, 3, 4608]
    L_tr = torch.cat([tr["G1"].float(), tr["G2"].float()], dim=-1)  # [144, 3, 4608]
    M_tr = tr["margins"].float()                                     # [144]
    N_tr = H_tr.shape[0]

    mu_H, sc_H = fit_per_pass_standardizer(H_tr)
    sc_L = torch.sqrt((L_tr**2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)
    Hn_tr = (H_tr - mu_H) / sc_H
    Ln_tr = L_tr / sc_L
    dH_tr_pair = H_tr[1::2] - H_tr[0::2]

    # Sample-level shuffled-visit training data (preserves exact per-pass marginals!)
    Hn_tr_shuf = Hn_tr.clone()
    Ln_tr_shuf = Ln_tr.clone()
    L_tr_shuf = L_tr.clone()
    for pi in (1, 2):
        perm = torch.tensor(rng.permutation(N_tr), dtype=torch.long)
        Hn_tr_shuf[:, pi, :] = Hn_tr[perm, pi, :]
        Ln_tr_shuf[:, pi, :] = Ln_tr[perm, pi, :]
        L_tr_shuf[:, pi, :] = L_tr[perm, pi, :]

    # Label/adjoint-permutation sham
    pair_signs = torch.tensor(rng.choice([-1.0, 1.0], size=N_tr // 2), dtype=torch.float32)
    play_signs = pair_signs.repeat_interleave(2)
    M_tr_perm = M_tr * play_signs
    Ln_tr_perm = Ln_tr * play_signs.view(N_tr, 1, 1)
    L_tr_perm = L_tr * play_signs.view(N_tr, 1, 1)

    observers: dict[str, dict[str, Any]] = {}
    print("[FREEZE] Fitting linear/PCA/Dense-BAE/2B-margin/margin+PCA observers strictly on train_seen...", flush=True)
    observers["direct_margin_2B"] = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, ridge_alpha=10.0, mode="ridge_margin")
    observers["direct_adjoint_2B"] = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, mode="adjoint_mean")

    for b_bytes in (256, 512):
        k_d = b_bytes // 2
        observers[f"pca_traj_{b_bytes}B"] = fit_trajectory_pca(Hn_tr, k_d, lam_g=0.0)
        observers[f"pca_per_visit_{b_bytes}B"] = fit_per_visit_pca(Hn_tr, split_evenly(k_d, 3))
        observers[f"dense_bae_{b_bytes}B"] = fit_trajectory_pca(Hn_tr, k_d, L_tr=L_tr, lam_g=1.0)
        observers[f"margin_plus_pca_{b_bytes}B"] = fit_margin_plus_pca(Hn_tr, M_tr, k_d, Ln_tr=Ln_tr, L_tr=L_tr, ridge_alpha=10.0)

    print("[FREEZE] Fitting LoopedBiBAE & ablations strictly on train_seen...", flush=True)
    observers["looped_bibae_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=42, steps=400, w_lam=1.5, w_lt=0.5, seed=303
    )
    observers["looped_bibae_nolt_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=42, steps=400, w_lam=1.5, w_lt=0.0, seed=304
    )
    observers["looped_bibae_unsup_252B"] = fit_looped_bibae(
        Hn_tr, None, None, None, None, k_per_pass=42, steps=400, w_lam=0.0, w_lt=0.0, seed=305
    )

    print("[FREEZE] Fitting per-visit SAE & hardened VJP-SAE controls strictly on train_seen...", flush=True)
    observers["per_visit_sae_256B"] = fit_multipass_topk_sae(
        Hn_tr, split_evenly(64, 3), m_atoms=512, shared_across_passes=False, steps=300, seed=6100
    )
    observers["per_visit_sae_512B"] = fit_multipass_topk_sae(
        Hn_tr, split_evenly(128, 3), m_atoms=512, shared_across_passes=False, steps=300, seed=6101
    )
    observers["vjp_sae_fullrank_256B"] = fit_multipass_topk_sae(
        Hn_tr, split_evenly(64, 3), m_atoms=512, shared_across_passes=False,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=300, seed=6200,
    )
    observers["vjp_sae_fullrank_eqactive126_504B"] = fit_multipass_topk_sae(
        Hn_tr, [42, 42, 42], m_atoms=512, shared_across_passes=False,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=300, seed=6201,
    )
    observers["vjp_sae_isoparam_shared_256B"] = fit_multipass_topk_sae(
        Hn_tr, [22, 21, 21], m_atoms=43, shared_across_passes=True,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=400, seed=6202,
    )

    print("[FREEZE] Fitting shuffled-visit & label-permutation shams strictly on train_seen...", flush=True)
    observers["sham_shuffled_visit_bibae_252B"] = fit_looped_bibae(
        Hn_tr_shuf, Ln_tr_shuf, L_tr_shuf, dH_tr_pair, sc_L, k_per_pass=42, steps=400, w_lam=1.5, w_lt=0.5, seed=701
    )
    observers["sham_label_perm_bibae_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr_perm, L_tr_perm, dH_tr_pair, sc_L, k_per_pass=42, steps=400, w_lam=1.5, w_lt=0.5, seed=702
    )
    observers["sham_label_perm_margin_pca_256B"] = fit_margin_plus_pca(
        Hn_tr, M_tr_perm, 128, Ln_tr=Ln_tr_perm, L_tr=L_tr_perm, ridge_alpha=10.0
    )

    obs_meta: dict[str, Any] = {}
    for nm, obs in observers.items():
        obs_meta[nm] = {
            "kind": obs["kind"],
            "actual_wire_bytes": obs["actual_wire_bytes"],
            "active_dims": obs["k_eff"],
            "params": obs["params"],
            "enc_mflops": obs["enc_mflops"],
            "dec_mflops": obs["dec_mflops"],
            "frozen_sha256": _hash_observer(obs),
        }

    frozen_p = cache_dir / "frozen_observers.pt"
    torch.save({
        "mu_H": mu_H,
        "sc_H": sc_H,
        "sc_L": sc_L,
        "observers": observers,
        "obs_meta": obs_meta,
    }, frozen_p)

    manifest = {
        "schema": "bae-harden-01-frozen-observers-manifest-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "trained_strictly_on": "train_seen (144 plays, 72 roots)",
        "eval_or_cal_data_touched": False,
        "elapsed_cpu_seconds": round(time.perf_counter() - t0, 2),
        "frozen_bundle_sha256": _sha256_bytes(frozen_p.read_bytes()),
        "observers": obs_meta,
    }
    out_p = RECEIPTS_DIR / "frozen_observers_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[FREEZE] Froze {len(observers)} observers in {manifest['elapsed_cpu_seconds']}s -> {out_p.name}", flush=True)
    return manifest


# =============================================================================
# Helper: Remote Live Splice Evaluator (Full-Vocab + Non-Target Metrics!)
# =============================================================================


def _remote_eval_splice_batch(
    model: Any,
    llm: Any,
    prompts: list[str],
    arm_h_dict: dict[str, torch.Tensor],
    *,
    ref_full_flip_H: torch.Tensor | None = None,
    ref_full_flip_count: int = 0,
    pass_masks: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Run live 26B transformer splices on NDIF GPU for a batch of arms (~3-4 arms / ~10 MB upload).

    Computes exact 201,024-vocab metrics directly on NDIF GPU without downloading large logit matrices:
      - vs clean baseline (`tv_vs_clean`, `nontarget_tv_vs_clean`, `nontarget_cond_tv_vs_clean`,
        `nontarget_logit_rms_vs_clean`, `kl_vs_clean`, `margin_new`)
      - and when `ref_full_flip_H` is provided (for first `ref_full_flip_count` plays, i.e., C2):
        vs live `full_state_swap_ceiling` (`tv_vs_full_flip`, `nontarget_tv_vs_full_flip`,
        `nontarget_cond_tv_vs_full_flip`, `nontarget_logit_rms_vs_full_flip`, `kl_vs_full_flip`)!
    """
    import nnsight

    arm_names = list(arm_h_dict.keys())
    # Keep tensors fp16 on upload to minimize serialized payload size
    upload_tensors = {k: v.to(torch.float16).contiguous() for k, v in arm_h_dict.items()}
    upload_ref = ref_full_flip_H.to(torch.float16).contiguous() if ref_full_flip_H is not None else None
    masks_map = pass_masks or {}

    t_s = time.perf_counter()

    def _run_batch_session() -> tuple[dict[str, Any], dict[str, Any]]:
        with model.session(remote=True):
            import torch
            import torch.nn.functional as F

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            D = int(llm.config.hidden_size)
            N = len(prompts)

            # 1. Clean reference pass on NDIF GPU
            cl_logits_list = []
            for s in range(0, N, FWD_BS):
                batch = prompts[s : s + FWD_BS]
                with model.trace(batch) as _:
                    lg = model.output.logits[:, -1].detach().float().to(dev)
                cl_logits_list.append(lg)
            cl_logits = torch.cat(cl_logits_list, dim=0)  # [N, V]
            V = int(cl_logits.shape[-1])
            cl_probs = F.softmax(cl_logits, dim=-1)
            cl_margins = cl_logits[:, ACT_ID] - cl_logits[:, VOID_ID]

            nt_mask = torch.ones(V, dtype=torch.bool, device=dev)
            nt_mask[ACT_ID] = False
            nt_mask[VOID_ID] = False

            # 2. Optional live full-state flip reference (for C2 first ref_full_flip_count plays!)
            ff_logits = None
            ff_probs = None
            ff_margins = None
            if upload_ref is not None and ref_full_flip_count > 0:
                ff_list = []
                for s in range(0, ref_full_flip_count, FWD_BS):
                    batch = prompts[s : s + FWD_BS]
                    e = s + len(batch)
                    b1_r = upload_ref[s:e, :, :D]
                    b2_r = upload_ref[s:e, :, D:]
                    with model.trace(batch) as tracer:
                        for p_idx in tracer.iter[:3]:
                            o11 = llm.layers[11].output
                            llm.layers[11].output = torch.cat(
                                [o11[:, :-1, :], b1_r[:, p_idx, :].unsqueeze(1).to(o11.device, o11.dtype)], dim=1
                            )
                            o17 = llm.layers[17].output
                            llm.layers[17].output = torch.cat(
                                [o17[:, :-1, :], b2_r[:, p_idx, :].unsqueeze(1).to(o17.device, o17.dtype)], dim=1
                            )
                        lg = model.output.logits[:, -1].detach().float().to(dev)
                    ff_list.append(lg)
                ff_logits = torch.cat(ff_list, dim=0)
                ff_probs = F.softmax(ff_logits, dim=-1)
                ff_margins = ff_logits[:, ACT_ID] - ff_logits[:, VOID_ID]

            def _dist_metrics(lg_ref: torch.Tensor, p_ref: torch.Tensor, lg_sp: torch.Tensor, p_sp: torch.Tensor) -> dict[str, list[float]]:
                full_tv = 0.5 * (p_ref - p_sp).abs().sum(dim=-1)
                kl = (p_ref * (torch.log(p_ref.clamp_min(1e-12)) - torch.log(p_sp.clamp_min(1e-12)))).sum(dim=-1)
                p_ref_nt = p_ref[:, nt_mask]
                p_sp_nt = p_sp[:, nt_mask]
                nt_tv = 0.5 * (p_ref_nt - p_sp_nt).abs().sum(dim=-1)
                p_ref_nt_c = p_ref_nt / p_ref_nt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                p_sp_nt_c = p_sp_nt / p_sp_nt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                nt_cond_tv = 0.5 * (p_ref_nt_c - p_sp_nt_c).abs().sum(dim=-1)
                nt_l2_rms = torch.sqrt(((lg_ref[:, nt_mask] - lg_sp[:, nt_mask]) ** 2).mean(dim=-1))
                return {
                    "full_tv": [round(float(x), 6) for x in full_tv.cpu().tolist()],
                    "kl": [round(float(x), 6) for x in kl.cpu().tolist()],
                    "nontarget_tv": [round(float(x), 6) for x in nt_tv.cpu().tolist()],
                    "nontarget_cond_tv": [round(float(x), 6) for x in nt_cond_tv.cpu().tolist()],
                    "nontarget_logit_rms": [round(float(x), 6) for x in nt_l2_rms.cpu().tolist()],
                }

            results = nnsight.save({})
            clean_info = nnsight.save({
                "clean_margins": [round(float(x), 6) for x in cl_margins.cpu().tolist()],
                "full_flip_margins": [round(float(x), 6) for x in ff_margins.cpu().tolist()] if ff_margins is not None else None,
            })

            for nm in arm_names:
                H_arm = upload_tensors[nm]
                pmask = masks_map.get(nm, [1, 1, 1])
                sp_list = []
                for s in range(0, N, FWD_BS):
                    batch = prompts[s : s + FWD_BS]
                    e = s + len(batch)
                    b1_r = H_arm[s:e, :, :D]
                    b2_r = H_arm[s:e, :, D:]
                    with model.trace(batch) as tracer:
                        for p_idx in tracer.iter[:3]:
                            if pmask[p_idx] == 1:
                                o11 = llm.layers[11].output
                                llm.layers[11].output = torch.cat(
                                    [o11[:, :-1, :], b1_r[:, p_idx, :].unsqueeze(1).to(o11.device, o11.dtype)], dim=1
                                )
                                o17 = llm.layers[17].output
                                llm.layers[17].output = torch.cat(
                                    [o17[:, :-1, :], b2_r[:, p_idx, :].unsqueeze(1).to(o17.device, o17.dtype)], dim=1
                                )
                        lg = model.output.logits[:, -1].detach().float().to(dev)
                    sp_list.append(lg)
                sp_logits = torch.cat(sp_list, dim=0)
                sp_probs = F.softmax(sp_logits, dim=-1)
                sp_margins = sp_logits[:, ACT_ID] - sp_logits[:, VOID_ID]

                vs_clean = _dist_metrics(cl_logits, cl_probs, sp_logits, sp_probs)
                arm_rec: dict[str, Any] = {
                    "margin_new": [round(float(x), 6) for x in sp_margins.cpu().tolist()],
                    "vs_clean": vs_clean,
                }
                if ff_logits is not None and ff_probs is not None and ref_full_flip_count > 0:
                    arm_rec["vs_full_flip"] = _dist_metrics(
                        ff_logits, ff_probs, sp_logits[:ref_full_flip_count], sp_probs[:ref_full_flip_count]
                    )
                results[nm] = arm_rec
        return dict(clean_info), dict(results)

    clean_info_d, results_d = _with_ndif_retry(_run_batch_session, f"splice_batch_{arm_names[0]}")
    el = round(time.perf_counter() - t_s, 2)
    print(f"  [NDIF] Batch {arm_names} ({len(prompts)} plays) DONE in {el}s", flush=True)
    return {"elapsed_s": el, "clean_info": clean_info_d, "arms": results_d}


# =============================================================================
# Stage 3 (C1): Live Recon Splice + Split-Conformal Uncertainty Coverage
# =============================================================================


def stage_c1(cache_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    harvest = torch.load(cache_dir / "fresh_inky_harvest.pt", map_location="cpu", weights_only=False)
    frozen = torch.load(cache_dir / "frozen_observers.pt", map_location="cpu", weights_only=False)
    mu_H, sc_H = frozen["mu_H"], frozen["sc_H"]
    observers = frozen["observers"]
    obs_meta = frozen["obs_meta"]

    c1_splits = ["cal_split", "eval_seen", "eval_unseen"]
    prompts: list[str] = []
    H_list: list[torch.Tensor] = []
    play_meta: list[dict[str, Any]] = []
    sp_ranges: dict[str, tuple[int, int]] = {}
    for sp in c1_splits:
        d = harvest["splits"][sp]
        s0 = len(prompts)
        prompts.extend([p["prompt"] for p in d["plays"]])
        play_meta.extend(d["plays"])
        H_list.append(torch.cat([d["B1"].float(), d["B2"].float()], dim=-1))
        sp_ranges[sp] = (s0, len(prompts))
    H_all = torch.cat(H_list, dim=0)  # [128, 3, 4608]
    Hn_all = (H_all - mu_H) / sc_H

    c1_arm_list = [
        "direct_margin_2B",
        "margin_plus_pca_256B",
        "pca_traj_256B",
        "pca_per_visit_256B",
        "dense_bae_256B",
        "per_visit_sae_256B",
        "vjp_sae_fullrank_256B",
        "vjp_sae_isoparam_shared_256B",
        "looped_bibae_252B",
        "looped_bibae_unsup_252B",
        "per_visit_sae_512B",
        "pca_per_visit_512B",
        "pca_traj_512B",
        "dense_bae_512B",
        "margin_plus_pca_512B",
    ]

    # Pre-compute exact frozen reconstructions & relative L2 errors on CPU
    H_hat_map: dict[str, torch.Tensor] = {}
    rel_err_map: dict[str, list[float]] = {}
    for nm in c1_arm_list:
        _, Hh_n, _ = apply_observer(observers[nm], Hn_all, quantize_fp16=True)
        H_hat = Hh_n * sc_H + mu_H
        H_hat_map[nm] = H_hat
        num = ((H_hat - H_all) ** 2).sum(dim=(1, 2)).sqrt()
        den = (H_all**2).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
        rel_err_map[nm] = [round(float(x), 6) for x in (num / den).tolist()]

    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    who_before = nnsight.whoami().get("runtime_limit")
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model

    raw_live: dict[str, Any] = {}
    clean_margins: list[float] = []
    # 3 arms per NDIF session (~10.1 MiB upload each)
    for i in range(0, len(c1_arm_list), 3):
        chunk = c1_arm_list[i : i + 3]
        print(f"[C1] Live NDIF recon splice batch {i // 3 + 1}: {chunk}...", flush=True)
        res = _remote_eval_splice_batch(model, llm, prompts, {nm: H_hat_map[nm] for nm in chunk})
        clean_margins = res["clean_info"]["clean_margins"]
        raw_live.update(res["arms"])
    who_after = nnsight.whoami().get("runtime_limit")

    # Compute split summaries + exact split-conformal coverage (alpha=0.10) calibrated STRICTLY on cal_split!
    alpha = 0.10
    cal_s, cal_e = sp_ranges["cal_split"]
    cal_roots = sorted({play_meta[i]["root_id"] for i in range(cal_s, cal_e)})

    arms_out: dict[str, Any] = {}
    for nm in c1_arm_list:
        lv = raw_live[nm]
        vc = lv["vs_clean"]
        rel_e = rel_err_map[nm]
        m_new = lv["margin_new"]

        # Play-level AND root-level split-conformal quantiles strictly from cal_split!
        cal_tv_plays = [vc["full_tv"][i] for i in range(cal_s, cal_e)]
        cal_err_plays = [rel_e[i] for i in range(cal_s, cal_e)]
        cal_scores_plays = sorted([t / max(r, 1e-6) for t, r in zip(cal_tv_plays, cal_err_plays)])
        n_cp = len(cal_scores_plays)
        idx_p = min(n_cp - 1, math.ceil((n_cp + 1) * (1.0 - alpha)) - 1)
        q_play_norm = float(cal_scores_plays[idx_p])
        q_play_const = float(sorted(cal_tv_plays)[idx_p])

        cal_root_scores, cal_root_tvs = [], []
        for rid in cal_roots:
            idxs = [i for i in range(cal_s, cal_e) if play_meta[i]["root_id"] == rid]
            rtv = float(np.mean([vc["full_tv"][i] for i in idxs]))
            rerr = float(np.mean([rel_e[i] for i in idxs]))
            cal_root_tvs.append(rtv)
            cal_root_scores.append(rtv / max(rerr, 1e-6))
        cal_root_scores.sort()
        cal_root_tvs.sort()
        n_cr = len(cal_root_scores)
        idx_r = min(n_cr - 1, math.ceil((n_cr + 1) * (1.0 - alpha)) - 1)
        q_root_norm = float(cal_root_scores[idx_r])
        q_root_const = float(cal_root_tvs[idx_r])

        sp_summaries: dict[str, Any] = {}
        for sp in c1_splits:
            s0, s1 = sp_ranges[sp]
            tvs = vc["full_tv"][s0:s1]
            nt_tvs = vc["nontarget_tv"][s0:s1]
            nt_ctvs = vc["nontarget_cond_tv"][s0:s1]
            nt_lrms = vc["nontarget_logit_rms"][s0:s1]
            kls = vc["kl"][s0:s1]
            errs = rel_e[s0:s1]
            dms = [abs(m_new[i] - clean_margins[i]) for i in range(s0, s1)]
            pres = [1.0 if ((m_new[i] > 0.0) == (clean_margins[i] > 0.0)) else 0.0 for i in range(s0, s1)]

            # Root-aggregated per-root receipts
            rids = []
            for i in range(s0, s1):
                if play_meta[i]["root_id"] not in rids:
                    rids.append(play_meta[i]["root_id"])
            per_root = []
            root_cov_norm_hits = 0
            root_cov_const_hits = 0
            root_bound_norm_vals = []
            for rid in rids:
                idxs = [i for i in range(s0, s1) if play_meta[i]["root_id"] == rid]
                rtv = float(np.mean([vc["full_tv"][i] for i in idxs]))
                r_nt = float(np.mean([vc["nontarget_tv"][i] for i in idxs]))
                r_err = float(np.mean([rel_e[i] for i in idxs]))
                ub_rn = q_root_norm * r_err
                hit_rn = int(rtv <= ub_rn + 1e-12)
                hit_rc = int(rtv <= q_root_const + 1e-12)
                root_cov_norm_hits += hit_rn
                root_cov_const_hits += hit_rc
                root_bound_norm_vals.append(ub_rn)
                per_root.append({
                    "root_id": rid,
                    "regime": play_meta[idxs[0]]["regime"],
                    "tv_mean": round(rtv, 6),
                    "nontarget_tv_mean": round(r_nt, 6),
                    "rel_l2_err": round(r_err, 6),
                    "conformal_ub_norm": round(ub_rn, 6),
                    "covered_norm": bool(hit_rn),
                })

            play_cov_norm_hits = sum(1 for t, r in zip(tvs, errs) if t <= q_play_norm * r + 1e-12)
            play_cov_const_hits = sum(1 for t in tvs if t <= q_play_const + 1e-12)

            sp_summaries[sp] = {
                "n_roots": len(rids),
                "n_plays": len(tvs),
                "tv_mean": round(float(np.mean(tvs)), 6),
                "tv_p95": round(float(np.percentile(tvs, 95)), 6),
                "nontarget_tv_mean": round(float(np.mean(nt_tvs)), 6),
                "nontarget_cond_tv_mean": round(float(np.mean(nt_ctvs)), 6),
                "nontarget_logit_rms_mean": round(float(np.mean(nt_lrms)), 6),
                "kl_mean": round(float(np.mean(kls)), 6),
                "abs_dmargin_mean": round(float(np.mean(dms)), 5),
                "verdict_preservation": round(float(np.mean(pres)), 5),
                "rel_l2_err_mean": round(float(np.mean(errs)), 5),
                "split_conformal_alpha010": {
                    "root_level_norm_coverage": round(root_cov_norm_hits / len(rids), 5),
                    "root_level_norm_ci95": list(_clopper_pearson(root_cov_norm_hits, len(rids))),
                    "root_level_norm_mean_ub": round(float(np.mean(root_bound_norm_vals)), 6),
                    "root_level_const_coverage": round(root_cov_const_hits / len(rids), 5),
                    "play_level_norm_coverage": round(play_cov_norm_hits / len(tvs), 5),
                    "play_level_norm_ci95": list(_clopper_pearson(play_cov_norm_hits, len(tvs))),
                    "play_level_const_coverage": round(play_cov_const_hits / len(tvs), 5),
                },
                "per_root": per_root,
            }

        arms_out[nm] = {
            **obs_meta[nm],
            "wire_bytes": obs_meta[nm]["actual_wire_bytes"],
            "cal_quantiles_alpha010": {
                "q_root_norm": round(q_root_norm, 6),
                "q_root_const": round(q_root_const, 6),
                "q_play_norm": round(q_play_norm, 6),
                "q_play_const": round(q_play_const, 6),
            },
            **sp_summaries,
        }

    # Paired root contrasts on C1 TV (eval_seen AND eval_unseen, Holm-Bonferroni)
    c1_pairs = [
        ("pca_traj_256B_vs_per_visit_sae_256B", "pca_traj_256B", "per_visit_sae_256B"),
        ("dense_bae_256B_vs_pca_traj_256B", "dense_bae_256B", "pca_traj_256B"),
        ("margin_plus_pca_256B_vs_pca_traj_256B", "margin_plus_pca_256B", "pca_traj_256B"),
        ("looped_bibae_252B_vs_pca_traj_256B", "looped_bibae_252B", "pca_traj_256B"),
        ("looped_bibae_252B_vs_vjp_sae_fullrank_256B", "looped_bibae_252B", "vjp_sae_fullrank_256B"),
        ("looped_bibae_252B_vs_margin_plus_pca_256B", "looped_bibae_252B", "margin_plus_pca_256B"),
        ("pca_per_visit_512B_vs_per_visit_sae_512B", "pca_per_visit_512B", "per_visit_sae_512B"),
    ]
    contrasts: dict[str, Any] = {}
    for sp in ("eval_seen", "eval_unseen"):
        sp_c = {}
        for lbl, a, b in c1_pairs:
            va = [r["tv_mean"] for r in arms_out[a][sp]["per_root"]]
            vb = [r["tv_mean"] for r in arms_out[b][sp]["per_root"]]
            sp_c[lbl] = paired_root_stats(va, vb)
        hp = holm_bonferroni({k: v["wilcoxon_p"] for k, v in sp_c.items()})
        for k in sp_c:
            sp_c[k]["holm_p"] = hp[k]
        contrasts[sp] = sp_c

    receipt = {
        "schema": "bae-harden-01-part-c1-ndif-live-recon-coverage-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "live_transformer_forward_splices": True,
        "test_time_backward_used": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ndif_runtime_before": who_before,
        "ndif_runtime_after": who_after,
        "arms": arms_out,
        "paired_root_contrasts_tv": contrasts,
    }
    out_p = RECEIPTS_DIR / "part_c_ndif_live_c1_recon_and_coverage.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C1] Wrote {out_p.name} in {receipt['elapsed_s']}s", flush=True)
    return receipt


# =============================================================================
# Stage 4 (C2 + C3 + C4): Live Counterfactual Flips, Paraphrases & Decoys!
# =============================================================================


def _build_intervention_dataset(harvest: dict[str, Any]) -> dict[str, Any]:
    """Assemble the 112 directed live intervention tasks (C2 seen/unseen, C3 seen/unseen para, C4 decoys)."""
    def _split_by_kind(sp_name: str) -> dict[str, tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor]]:
        d = harvest["splits"][sp_name]
        H = torch.cat([d["B1"].float(), d["B2"].float()], dim=-1)
        m = d["margins"].float()
        out = {}
        for pk in ("orig", "polarity_flip", "paraphrase"):
            idxs = [i for i, p in enumerate(d["plays"]) if p["play_kind"] == pk]
            if idxs:
                out[pk] = ([d["plays"][i] for i in idxs], H[idxs], m[idxs])
        return out

    ev_s = _split_by_kind("eval_seen")
    ev_u = _split_by_kind("eval_unseen")
    dec = _split_by_kind("eval_decoys")["orig"]

    prompts: list[str] = []
    meta: list[dict[str, Any]] = []
    H_src_l: list[torch.Tensor] = []
    H_tgt_l: list[torch.Tensor] = []
    H_apply_l: list[torch.Tensor] = []  # base state to which delta is added!
    H_full_flip_l: list[torch.Tensor] = []

    # C2_seen_flip: 16 roots x 2 directions = 32 plays (0..31)
    for r_i in range(16):
        p_o, H_o, m_o = ev_s["orig"][0][r_i], ev_s["orig"][1][r_i], float(ev_s["orig"][2][r_i])
        p_f, H_f, m_f = ev_s["polarity_flip"][0][r_i], ev_s["polarity_flip"][1][r_i], float(ev_s["polarity_flip"][2][r_i])
        # orig -> flip
        prompts.append(p_o["prompt"])
        H_src_l.append(H_o); H_tgt_l.append(H_f); H_apply_l.append(H_o); H_full_flip_l.append(H_f)
        meta.append({"task": "C2_seen_flip", "root_id": p_o["root_id"], "regime": p_o["regime"], "dir": "orig->flip",
                     "src_gt": p_o["gt_label"], "tgt_gt": p_f["gt_label"], "src_clean_m": m_o, "tgt_clean_m": m_f})
        # flip -> orig
        prompts.append(p_f["prompt"])
        H_src_l.append(H_f); H_tgt_l.append(H_o); H_apply_l.append(H_f); H_full_flip_l.append(H_o)
        meta.append({"task": "C2_seen_flip", "root_id": p_o["root_id"], "regime": p_o["regime"], "dir": "flip->orig",
                     "src_gt": p_f["gt_label"], "tgt_gt": p_o["gt_label"], "src_clean_m": m_f, "tgt_clean_m": m_o})

    # C2_unseen_flip: 16 roots x 2 directions = 32 plays (32..63)
    for r_i in range(16):
        p_o, H_o, m_o = ev_u["orig"][0][r_i], ev_u["orig"][1][r_i], float(ev_u["orig"][2][r_i])
        p_f, H_f, m_f = ev_u["polarity_flip"][0][r_i], ev_u["polarity_flip"][1][r_i], float(ev_u["polarity_flip"][2][r_i])
        prompts.append(p_o["prompt"])
        H_src_l.append(H_o); H_tgt_l.append(H_f); H_apply_l.append(H_o); H_full_flip_l.append(H_f)
        meta.append({"task": "C2_unseen_flip", "root_id": p_o["root_id"], "regime": p_o["regime"], "dir": "orig->flip",
                     "src_gt": p_o["gt_label"], "tgt_gt": p_f["gt_label"], "src_clean_m": m_o, "tgt_clean_m": m_f})
        prompts.append(p_f["prompt"])
        H_src_l.append(H_f); H_tgt_l.append(H_o); H_apply_l.append(H_f); H_full_flip_l.append(H_o)
        meta.append({"task": "C2_unseen_flip", "root_id": p_o["root_id"], "regime": p_o["regime"], "dir": "flip->orig",
                     "src_gt": p_f["gt_label"], "tgt_gt": p_o["gt_label"], "src_clean_m": m_f, "tgt_clean_m": m_o})

    # C3_seen_paraphrase: 16 roots, orig -> paraphrase (TRUE label UNCHANGED!) (64..79)
    for r_i in range(16):
        p_o, H_o, m_o = ev_s["orig"][0][r_i], ev_s["orig"][1][r_i], float(ev_s["orig"][2][r_i])
        p_p, H_p, m_p = ev_s["paraphrase"][0][r_i], ev_s["paraphrase"][1][r_i], float(ev_s["paraphrase"][2][r_i])
        prompts.append(p_o["prompt"])
        H_src_l.append(H_o); H_tgt_l.append(H_p); H_apply_l.append(H_o)
        meta.append({"task": "C3_seen_paraphrase", "root_id": p_o["root_id"], "regime": p_o["regime"], "dir": "orig->para",
                     "src_gt": p_o["gt_label"], "tgt_gt": p_p["gt_label"], "src_clean_m": m_o, "tgt_clean_m": m_p})

    # C3_unseen_paraphrase: 16 roots, orig -> paraphrase (TRUE label UNCHANGED!) (80..95)
    for r_i in range(16):
        p_o, H_o, m_o = ev_u["orig"][0][r_i], ev_u["orig"][1][r_i], float(ev_u["orig"][2][r_i])
        p_p, H_p, m_p = ev_u["paraphrase"][0][r_i], ev_u["paraphrase"][1][r_i], float(ev_u["paraphrase"][2][r_i])
        prompts.append(p_o["prompt"])
        H_src_l.append(H_o); H_tgt_l.append(H_p); H_apply_l.append(H_o)
        meta.append({"task": "C3_unseen_paraphrase", "root_id": p_o["root_id"], "regime": p_o["regime"], "dir": "orig->para",
                     "src_gt": p_o["gt_label"], "tgt_gt": p_p["gt_label"], "src_clean_m": m_o, "tgt_clean_m": m_p})

    # C4_decoys: 16 unrelated Pool-C decoys receiving the seen-rule polarity flip delta pointing OPPOSITE decoy's GT! (96..111)
    for r_i in range(16):
        p_d, H_d, m_d = dec[0][r_i], dec[1][r_i], float(dec[2][r_i])
        p_o, H_o = ev_s["orig"][0][r_i], ev_s["orig"][1][r_i]
        p_f, H_f = ev_s["polarity_flip"][0][r_i], ev_s["polarity_flip"][1][r_i]
        # Align donor direction so donor delta pushes OPPOSITE to decoy's ground truth (worst-case spurious flip test!)
        if p_o["gt_label"] == p_d["gt_label"]:
            hs, ht = H_o, H_f
        else:
            hs, ht = H_f, H_o
        prompts.append(p_d["prompt"])
        H_src_l.append(hs); H_tgt_l.append(ht); H_apply_l.append(H_d)
        meta.append({"task": "C4_decoys", "root_id": p_d["root_id"], "donor_root_id": p_o["root_id"],
                     "regime": p_d["regime"], "dir": "donor_flip_onto_decoy",
                     "src_gt": p_d["gt_label"], "tgt_gt": p_d["gt_label"], "src_clean_m": m_d, "tgt_clean_m": m_d})

    return {
        "prompts": prompts,
        "meta": meta,
        "H_src": torch.stack(H_src_l, dim=0),            # [112, 3, 4608]
        "H_tgt": torch.stack(H_tgt_l, dim=0),            # [112, 3, 4608]
        "H_apply": torch.stack(H_apply_l, dim=0),        # [112, 3, 4608]
        "H_full_flip": torch.stack(H_full_flip_l, dim=0),  # [64, 3, 4608] (C2 only)
    }


def stage_c234(cache_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    harvest = torch.load(cache_dir / "fresh_inky_harvest.pt", map_location="cpu", weights_only=False)
    frozen = torch.load(cache_dir / "frozen_observers.pt", map_location="cpu", weights_only=False)
    mu_H, sc_H, sc_L = frozen["mu_H"], frozen["sc_H"], frozen["sc_L"]
    observers = frozen["observers"]
    obs_meta = frozen["obs_meta"]

    ds = _build_intervention_dataset(harvest)
    Hn_src = (ds["H_src"] - mu_H) / sc_H
    Hn_tgt = (ds["H_tgt"] - mu_H) / sc_H
    H_apply = ds["H_apply"]

    # Build exact intervention splice tensors for EVERY adversarial arm (both k=8 and full_code where applicable!)
    # Format: (arm_key, observer_name, k_swap)
    specs: list[tuple[str, str | None, int | None]] = [
        ("full_state_swap_ceiling", None, None),
        ("direct_margin_2B__full", "direct_margin_2B", None),
        ("direct_adjoint_2B__full", "direct_adjoint_2B", None),
        ("margin_plus_pca_256B__k8", "margin_plus_pca_256B", 8),
        ("margin_plus_pca_256B__full", "margin_plus_pca_256B", None),
        ("looped_bibae_252B__k8", "looped_bibae_252B", 8),
        ("looped_bibae_252B__full", "looped_bibae_252B", None),
        ("looped_bibae_nolt_252B__k8", "looped_bibae_nolt_252B", 8),
        ("looped_bibae_unsup_252B__k8", "looped_bibae_unsup_252B", 8),
        ("vjp_sae_fullrank_256B__k8", "vjp_sae_fullrank_256B", 8),
        ("vjp_sae_fullrank_256B__full", "vjp_sae_fullrank_256B", None),
        ("vjp_sae_isoparam_shared_256B__k8", "vjp_sae_isoparam_shared_256B", 8),
        ("vjp_sae_fullrank_eqactive126_504B__k8", "vjp_sae_fullrank_eqactive126_504B", 8),
        ("per_visit_sae_256B__k8", "per_visit_sae_256B", 8),
        ("pca_traj_256B__k8", "pca_traj_256B", 8),
        ("dense_bae_256B__k8", "dense_bae_256B", 8),
        ("sham_shuffled_visit_bibae_252B__k8", "sham_shuffled_visit_bibae_252B", 8),
        ("sham_label_perm_bibae_252B__k8", "sham_label_perm_bibae_252B", 8),
        ("sham_label_perm_margin_pca_256B__k8", "sham_label_perm_margin_pca_256B", 8),
    ]

    H_splice_map: dict[str, torch.Tensor] = {}
    pass_energy_map: dict[str, dict[str, list[float]]] = {}
    for arm_key, obs_nm, k_sw in specs:
        if obs_nm is None:
            dH = ds["H_tgt"] - ds["H_src"]
        else:
            dH, _, _ = build_counterfactual_swap_delta(observers[obs_nm], Hn_src, Hn_tgt, sc_H, sc_L, k_swap=k_sw)
        H_splice_map[arm_key] = H_apply + dH
        # Record pass-by-pass swap delta energy fractions on C2_seen (0:32) and C2_unseen (32:64)!
        pe_s = [float((dH[:32, pi, :] ** 2).sum().item()) for pi in range(3)]
        pe_u = [float((dH[32:64, pi, :] ** 2).sum().item()) for pi in range(3)]
        pass_energy_map[arm_key] = {
            "seen_flip_pass_energy_fracs": [round(x / (sum(pe_s) + 1e-12), 4) for x in pe_s],
            "unseen_flip_pass_energy_fracs": [round(x / (sum(pe_u) + 1e-12), 4) for x in pe_u],
        }

    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    who_before = nnsight.whoami().get("runtime_limit")
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model

    raw_live: dict[str, Any] = {}
    clean_margins: list[float] = []
    full_flip_margins: list[float] = []

    arm_keys = [s[0] for s in specs]
    # 3 arms per session (~9 MB upload + 1.7 MB ref_full_flip = ~10.7 MB per session!)
    for i in range(0, len(arm_keys), 3):
        chunk = arm_keys[i : i + 3]
        print(f"[C234] Live NDIF intervention batch {i // 3 + 1}: {chunk}...", flush=True)
        res = _remote_eval_splice_batch(
            model, llm, ds["prompts"], {k: H_splice_map[k] for k in chunk},
            ref_full_flip_H=ds["H_full_flip"], ref_full_flip_count=64,
        )
        clean_margins = res["clean_info"]["clean_margins"]
        full_flip_margins = res["clean_info"]["full_flip_margins"]
        raw_live.update(res["arms"])
    who_after = nnsight.whoami().get("runtime_limit")

    # Score C2 (seen & unseen), C3 (seen & unseen paraphrases), and C4 (decoys) with COMPLETE raw per-root receipts!
    meta = ds["meta"]
    arms_scored: dict[str, Any] = {}
    for arm_key, obs_nm, k_sw in specs:
        lv = raw_live[arm_key]
        m_new = lv["margin_new"]
        vc = lv["vs_clean"]
        vf = lv["vs_full_flip"]

        def _score_c2(start_i: int, end_i: int) -> dict[str, Any]:
            per_root = []
            tv_ff_l, nt_ff_l, nt_lrms_ff_l, nerr_l, rec_l, flip_l, abs_dm_l = [], [], [], [], [], [], []
            for r_i in range(start_i, end_i, 2):
                r_tv, r_nt, r_nerr, r_rec, r_fl, r_dm = [], [], [], [], [], []
                for idx in (r_i, r_i + 1):
                    m0 = clean_margins[idx]
                    mf = full_flip_margins[idx]
                    mn = m_new[idx]
                    sgn = 1.0 if (mf - m0) >= 0.0 else -1.0
                    denom_full = max(abs(mf - m0), 0.25)
                    nerr = abs(mn - mf) / denom_full
                    rec = (sgn * (mn - m0)) / denom_full
                    # True semantic flip: clean prediction matched src_gt or differed from tgt_gt, and new pred matches partner clean pred!
                    p0 = 1 if m0 > 0.0 else 0
                    pf = 1 if mf > 0.0 else 0
                    pn = 1 if mn > 0.0 else 0
                    fl = 1.0 if (pn == pf and p0 != pf) else 0.0
                    r_tv.append(vf["full_tv"][idx])
                    r_nt.append(vf["nontarget_tv"][idx])
                    r_nerr.append(nerr)
                    r_rec.append(rec)
                    r_fl.append(fl)
                    r_dm.append(abs(mn - m0))
                    tv_ff_l.append(vf["full_tv"][idx])
                    nt_ff_l.append(vf["nontarget_tv"][idx])
                    nt_lrms_ff_l.append(vf["nontarget_logit_rms"][idx])
                    nerr_l.append(nerr)
                    rec_l.append(rec)
                    flip_l.append(fl)
                    abs_dm_l.append(abs(mn - m0))
                per_root.append({
                    "root_id": meta[r_i]["root_id"],
                    "regime": meta[r_i]["regime"],
                    "tv_vs_full_flip": round(float(np.mean(r_tv)), 6),
                    "nontarget_tv_vs_full_flip": round(float(np.mean(r_nt)), 6),
                    "norm_live_intervention_error": round(float(np.mean(r_nerr)), 6),
                    "margin_recovery_vs_full_flip": round(float(np.mean(r_rec)), 6),
                    "verdict_flip": round(float(np.mean(r_fl)), 4),
                    "abs_dmargin": round(float(np.mean(r_dm)), 5),
                })
            return {
                "n_roots": len(per_root),
                "n_directed_plays": end_i - start_i,
                "full_vocab_tv_vs_full_flip_mean": round(float(np.mean(tv_ff_l)), 6),
                "nontarget_tv_vs_full_flip_mean": round(float(np.mean(nt_ff_l)), 6),
                "nontarget_logit_rms_vs_full_flip_mean": round(float(np.mean(nt_lrms_ff_l)), 6),
                "norm_live_intervention_error_mean": round(float(np.mean(nerr_l)), 5),
                "margin_recovery_vs_full_flip_mean": round(float(np.mean(rec_l)), 5),
                "verdict_flip_rate": round(float(np.mean(flip_l)), 5),
                "mean_abs_dmargin": round(float(np.mean(abs_dm_l)), 5),
                "per_root": per_root,
            }

        def _score_null_perturbation(start_i: int, end_i: int) -> dict[str, Any]:
            per_root = []
            tv_l, nt_l, nt_lrms_l, dm_l, sp_fl_l = [], [], [], [], []
            for idx in range(start_i, end_i):
                m0 = clean_margins[idx]
                mn = m_new[idx]
                fl = 1.0 if ((mn > 0.0) != (m0 > 0.0)) else 0.0
                dm = abs(mn - m0)
                tv_l.append(vc["full_tv"][idx])
                nt_l.append(vc["nontarget_tv"][idx])
                nt_lrms_l.append(vc["nontarget_logit_rms"][idx])
                dm_l.append(dm)
                sp_fl_l.append(fl)
                per_root.append({
                    "root_id": meta[idx]["root_id"],
                    "regime": meta[idx]["regime"],
                    "tv_vs_clean": round(vc["full_tv"][idx], 6),
                    "nontarget_tv_vs_clean": round(vc["nontarget_tv"][idx], 6),
                    "nontarget_logit_rms_vs_clean": round(vc["nontarget_logit_rms"][idx], 6),
                    "abs_dmargin": round(dm, 5),
                    "spurious_verdict_flip": bool(fl > 0.5),
                })
            return {
                "n_roots": len(per_root),
                "spurious_verdict_flip_rate": round(float(np.mean(sp_fl_l)), 5),
                "mean_abs_dmargin": round(float(np.mean(dm_l)), 5),
                "full_vocab_tv_vs_clean_mean": round(float(np.mean(tv_l)), 6),
                "nontarget_tv_vs_clean_mean": round(float(np.mean(nt_l)), 6),
                "nontarget_logit_rms_vs_clean_mean": round(float(np.mean(nt_lrms_l)), 6),
                "per_root": per_root,
            }

        c2_seen = _score_c2(0, 32)
        c2_unseen = _score_c2(32, 64)
        c3_seen = _score_null_perturbation(64, 80)
        c3_unseen = _score_null_perturbation(80, 96)
        c4_decoy = _score_null_perturbation(96, 112)

        # False causal attribution ratios: spurious shift / true polarity-flip shift!
        fa_para_seen = round(c3_seen["mean_abs_dmargin"] / max(c2_seen["mean_abs_dmargin"], 1e-4), 4)
        fa_para_unseen = round(c3_unseen["mean_abs_dmargin"] / max(c2_unseen["mean_abs_dmargin"], 1e-4), 4)
        fa_decoy = round(c4_decoy["mean_abs_dmargin"] / max(c2_seen["mean_abs_dmargin"], 1e-4), 4)

        arms_scored[arm_key] = {
            "observer_name": obs_nm or "full_state_ceiling",
            "k_swap": k_sw if k_sw is not None else "full",
            "wire_bytes": obs_meta[obs_nm]["actual_wire_bytes"] if obs_nm else 27648,
            "active_dims": obs_meta[obs_nm]["active_dims"] if obs_nm else 13824,
            "params": obs_meta[obs_nm]["params"] if obs_nm else 0,
            **pass_energy_map[arm_key],
            "C2_seen_flip": c2_seen,
            "C2_unseen_flip": c2_unseen,
            "C3_seen_paraphrase": c3_seen,
            "C3_unseen_paraphrase": c3_unseen,
            "C4_decoys": c4_decoy,
            "false_causal_attribution_ratios": {
                "seen_para_over_flip_dm": fa_para_seen,
                "unseen_para_over_flip_dm": fa_para_unseen,
                "decoy_over_seen_flip_dm": fa_decoy,
            },
        }

    # Paired root statistical contrasts (Holm-Bonferroni) on C2_seen & C2_unseen (norm_err, tv_vs_full_flip, verdict_flip)
    contrast_pairs = [
        ("bibae_k8_vs_direct_margin_2B", "looped_bibae_252B__k8", "direct_margin_2B__full"),
        ("bibae_k8_vs_margin_plus_pca_k8", "looped_bibae_252B__k8", "margin_plus_pca_256B__k8"),
        ("bibae_k8_vs_margin_plus_pca_full", "looped_bibae_252B__k8", "margin_plus_pca_256B__full"),
        ("bibae_k8_vs_vjp_sae_fullrank_k8", "looped_bibae_252B__k8", "vjp_sae_fullrank_256B__k8"),
        ("bibae_k8_vs_vjp_sae_isoparam_k8", "looped_bibae_252B__k8", "vjp_sae_isoparam_shared_256B__k8"),
        ("bibae_k8_vs_vjp_sae_eqactive126_k8", "looped_bibae_252B__k8", "vjp_sae_fullrank_eqactive126_504B__k8"),
        ("bibae_k8_vs_bibae_nolt_k8", "looped_bibae_252B__k8", "looped_bibae_nolt_252B__k8"),
        ("bibae_k8_vs_per_visit_sae_k8", "looped_bibae_252B__k8", "per_visit_sae_256B__k8"),
        ("bibae_k8_vs_sham_shuffled_visit", "looped_bibae_252B__k8", "sham_shuffled_visit_bibae_252B__k8"),
        ("bibae_k8_vs_sham_label_perm", "looped_bibae_252B__k8", "sham_label_perm_bibae_252B__k8"),
        ("bibae_full_vs_margin_plus_pca_full", "looped_bibae_252B__full", "margin_plus_pca_256B__full"),
        ("bibae_full_vs_vjp_sae_fullrank_full", "looped_bibae_252B__full", "vjp_sae_fullrank_256B__full"),
    ]
    paired_contrasts: dict[str, Any] = {}
    for split_key in ("C2_seen_flip", "C2_unseen_flip"):
        paired_contrasts[split_key] = {}
        for metric_key in ("norm_live_intervention_error", "tv_vs_full_flip", "verdict_flip"):
            m_c = {}
            for lbl, a, b in contrast_pairs:
                va = [r[metric_key] for r in arms_scored[a][split_key]["per_root"]]
                vb = [r[metric_key] for r in arms_scored[b][split_key]["per_root"]]
                m_c[lbl] = paired_root_stats(va, vb)
            hp = holm_bonferroni({k: v["wilcoxon_p"] for k, v in m_c.items()})
            for k in m_c:
                m_c[k]["holm_p"] = hp[k]
            paired_contrasts[split_key][metric_key] = m_c

    receipt = {
        "schema": "bae-harden-01-part-c234-ndif-live-interventions-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "live_transformer_forward_splices": True,
        "test_time_backward_used": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ndif_runtime_before": who_before,
        "ndif_runtime_after": who_after,
        "arms": arms_scored,
        "paired_root_contrasts": paired_contrasts,
    }
    out_p = RECEIPTS_DIR / "part_c_ndif_live_c2_c3_c4_interventions.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C234] Wrote {out_p.name} in {receipt['elapsed_s']}s", flush=True)
    return receipt


# =============================================================================
# Stage 5 (C5): Live Multi-Pass Recurrent Transition Dissection!
# =============================================================================


def stage_c5(cache_dir: Path) -> dict[str, Any]:
    """Splice ONLY selected passes (Pass 0, Pass 1, Pass 0+1, Pass 2, All 3) on C2 seen+unseen flips."""
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    harvest = torch.load(cache_dir / "fresh_inky_harvest.pt", map_location="cpu", weights_only=False)
    frozen = torch.load(cache_dir / "frozen_observers.pt", map_location="cpu", weights_only=False)
    mu_H, sc_H, sc_L = frozen["mu_H"], frozen["sc_H"], frozen["sc_L"]
    observers = frozen["observers"]

    ds = _build_intervention_dataset(harvest)
    prompts_64 = ds["prompts"][:64]
    meta_64 = ds["meta"][:64]
    H_src_64 = ds["H_src"][:64]
    H_tgt_64 = ds["H_tgt"][:64]
    H_app_64 = ds["H_apply"][:64]
    H_ff_64 = ds["H_full_flip"]
    Hn_src_64 = (H_src_64 - mu_H) / sc_H
    Hn_tgt_64 = (H_tgt_64 - mu_H) / sc_H

    base_deltas = {
        "full_state": H_tgt_64 - H_src_64,
        "looped_bibae_k8": build_counterfactual_swap_delta(observers["looped_bibae_252B"], Hn_src_64, Hn_tgt_64, sc_H, sc_L, k_swap=8)[0],
        "margin_plus_pca_k8": build_counterfactual_swap_delta(observers["margin_plus_pca_256B"], Hn_src_64, Hn_tgt_64, sc_H, sc_L, k_swap=8)[0],
        "vjp_sae_isoparam_k8": build_counterfactual_swap_delta(observers["vjp_sae_isoparam_shared_256B"], Hn_src_64, Hn_tgt_64, sc_H, sc_L, k_swap=8)[0],
        "direct_margin_2B": build_counterfactual_swap_delta(observers["direct_margin_2B"], Hn_src_64, Hn_tgt_64, sc_H, sc_L, k_swap=None)[0],
    }

    configs: list[tuple[str, str, list[int]]] = [
        ("full_state__pass0_only", "full_state", [1, 0, 0]),
        ("full_state__pass1_only", "full_state", [0, 1, 0]),
        ("full_state__pass01_only", "full_state", [1, 1, 0]),
        ("full_state__pass2_only", "full_state", [0, 0, 1]),
        ("full_state__all3", "full_state", [1, 1, 1]),
        ("looped_bibae_k8__pass01_only", "looped_bibae_k8", [1, 1, 0]),
        ("looped_bibae_k8__pass2_only", "looped_bibae_k8", [0, 0, 1]),
        ("looped_bibae_k8__all3", "looped_bibae_k8", [1, 1, 1]),
        ("margin_plus_pca_k8__pass01_only", "margin_plus_pca_k8", [1, 1, 0]),
        ("margin_plus_pca_k8__pass2_only", "margin_plus_pca_k8", [0, 0, 1]),
        ("vjp_sae_isoparam_k8__pass01_only", "vjp_sae_isoparam_k8", [1, 1, 0]),
        ("vjp_sae_isoparam_k8__pass2_only", "vjp_sae_isoparam_k8", [0, 0, 1]),
        ("direct_margin_2B__pass01_only", "direct_margin_2B", [1, 1, 0]),
        ("direct_margin_2B__pass2_only", "direct_margin_2B", [0, 0, 1]),
    ]

    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    who_before = nnsight.whoami().get("runtime_limit")
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model

    raw_live: dict[str, Any] = {}
    clean_margins: list[float] = []
    full_flip_margins: list[float] = []
    # 5 arms per session (64 plays x 1.68 MiB = ~8.4 MiB per session!)
    for i in range(0, len(configs), 5):
        chunk = configs[i : i + 5]
        h_map = {k: H_app_64 + base_deltas[bname] for k, bname, _ in chunk}
        pm_map = {k: pm for k, _, pm in chunk}
        print(f"[C5] Live NDIF pass-dissection batch {i // 5 + 1}: {[c[0] for c in chunk]}...", flush=True)
        res = _remote_eval_splice_batch(
            model, llm, prompts_64, h_map,
            ref_full_flip_H=H_ff_64, ref_full_flip_count=64, pass_masks=pm_map,
        )
        clean_margins = res["clean_info"]["clean_margins"]
        full_flip_margins = res["clean_info"]["full_flip_margins"]
        raw_live.update(res["arms"])
    who_after = nnsight.whoami().get("runtime_limit")

    dissection_out: dict[str, Any] = {}
    for cfg_key, bname, pmask in configs:
        lv = raw_live[cfg_key]
        m_new = lv["margin_new"]
        vf = lv["vs_full_flip"]
        sp_res = {}
        for sp_lbl, s0, s1 in (("seen_flip", 0, 32), ("unseen_flip", 32, 64)):
            rec_l, flip_l, nerr_l, tv_l = [], [], [], []
            for idx in range(s0, s1):
                m0, mf, mn = clean_margins[idx], full_flip_margins[idx], m_new[idx]
                sgn = 1.0 if (mf - m0) >= 0.0 else -1.0
                denom = max(abs(mf - m0), 0.25)
                rec_l.append((sgn * (mn - m0)) / denom)
                nerr_l.append(abs(mn - mf) / denom)
                flip_l.append(1.0 if ((mn > 0.0) == (mf > 0.0) and (m0 > 0.0) != (mf > 0.0)) else 0.0)
                tv_l.append(vf["full_tv"][idx])
            sp_res[sp_lbl] = {
                "verdict_flip_rate": round(float(np.mean(flip_l)), 5),
                "margin_recovery_vs_full_flip": round(float(np.mean(rec_l)), 5),
                "norm_live_intervention_error": round(float(np.mean(nerr_l)), 5),
                "tv_vs_full_flip": round(float(np.mean(tv_l)), 6),
            }
        dissection_out[cfg_key] = {"base_arm": bname, "pass_mask": pmask, **sp_res}

    receipt = {
        "schema": "bae-harden-01-part-c5-ndif-live-pass-dissection-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "live_transformer_forward_splices": True,
        "test_time_backward_used": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ndif_runtime_before": who_before,
        "ndif_runtime_after": who_after,
        "dissection": dissection_out,
    }
    out_p = RECEIPTS_DIR / "part_c_ndif_live_c5_pass_dissection.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C5] Wrote {out_p.name} in {receipt['elapsed_s']}s", flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="BAE-HARDEN-01 Part C: Fresh NDIF Live Qualification.")
    parser.add_argument(
        "--stage",
        choices=["harvest", "freeze", "c1", "c234", "c5", "all"],
        required=True,
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    if args.stage in ("harvest", "all"):
        stage_harvest(args.cache_dir)
    if args.stage in ("freeze", "all"):
        stage_freeze(args.cache_dir)
    if args.stage in ("c1", "all"):
        stage_c1(args.cache_dir)
    if args.stage in ("c234", "all"):
        stage_c234(args.cache_dir)
    if args.stage in ("c5", "all"):
        stage_c5(args.cache_dir)


if __name__ == "__main__":
    main()
