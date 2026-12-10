"""Stage E: Frozen-weight BPD Causal State Transport Interventions on Basil-1B.

Implements FDN-06 methodology on 16 paired donor/recipient roots across 4 verifiable domains:
  1. Native recipient recurrence
  2. Zeroed cross-denoising self-conditioning (loophole = 0)
  3. Replayed earlier self-conditioning (step-0 loophole replayed at pass t_int)
  4. Shuffled donor self-conditioning (position-permuted donor loophole)
  5. Full compatible state transplant WITH donor prefix cache (positive control A)
  6. Full intra-block state transplant WITH recipient prefix cache (positive control B)
  7. Recurrent-core-only transplant (FDN-06 sphere-steered s_r at visit r)
  8. Token-state-only transplant (donor x_t + commitment mask, recipient loophole & s_r)
  9. Cross-denoising loophole-only transplant (FDN-06 sphere-steered L_{t-1})
 10. Norm-matched random tangent shams (core & loophole, exact per-token chord)
 11. Same-target donor shams (core & loophole, exact per-token chord)
 12. Cross-pass / cross-visit transportability grid (pass t_d -> t_r, visit r_d -> r_r)
 13. SVD low-rank (k=8, 32, 128) vs norm-matched random k-subspace vs full-state control.
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
BPD_ROOT = SCRATCH / "BPD"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"

for p in (str(BPD_ROOT), str(LT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mechinterp.basil_loopscope.loopscope import ActivationAddress, InterventionHook, LoopScopeConfig, LoopScopeEngine
from mechinterp.basil_loopscope.runtime import BasilRuntimeConfig, PyTorchBlockEngine, load_basil_native
from research.bpd_foundations.basil_gauntlet_01.causal_transport import (
    MatchedPairRoot,
    build_matched_donor_recipient_pairs,
    donor_chord_cap,
    fp64_sphere_steer,
    paired_bootstrap_ci,
    svd_low_rank_replace,
)

BASIL_1B_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_1B_REV = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"


def append_atomic_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def extract_boxed_or_token(text: str) -> str:
    idx = text.rfind(r"\boxed{")
    if idx != -1:
        end = text.find("}", idx + 7)
        if end != -1:
            return text[idx + 7 : end].strip()
    m = re.findall(r"\b(deploy|hold|[A-H]|\d+)\b", text)
    return m[-1] if m else ""


def check_target_hit(text: str, target: str) -> bool:
    ext = extract_boxed_or_token(text)
    return ext.lower() == target.strip().lower()


def check_format_intact(text: str, anchor: str) -> bool:
    return anchor in text and "}" in text


@torch.no_grad()
def capture_trajectory(
    inf,
    prompt: str,
    *,
    shared_xt0: torch.Tensor,
    steps_per_block: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a clean single-block (32-token) stepwise trajectory capturing every register at every pass."""
    B_sz = inf.block_size
    prompt_ids = inf.build_prompt(prompt, 32, think=False)
    p_len = len(prompt_ids)
    b_idx = p_len // B_sz
    lo = b_idx * B_sz
    x0 = torch.tensor([prompt_ids + [inf.pad_id] * B_sz], dtype=torch.long, device=inf.device)

    eng = PyTorchBlockEngine(inf, max_seq=p_len + 64, dynamic_cache=True, dtype=torch.bfloat16)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    eng.extend_cache(x0, lo)

    # Clone prefix KV cache so we can reuse it cleanly across intervention arms
    k_cache_snap = [k.clone() for k in (eng._k_slots or [])]
    v_cache_snap = [v.clone() for v in (eng._v_slots or [])]

    ls = LoopScopeEngine(
        eng,
        config=LoopScopeConfig(capture_full_tensors=True, compute_visit_coda_readout=False, compute_effective_rank=False),
    )

    xt = shared_xt0.clone().to(inf.device)
    frozen = torch.zeros(B_sz, dtype=torch.bool, device=inf.device)
    ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=inf.device)
    alphas = inf.noise.alpha_t(ts)
    lat = None

    xt_hist: dict[int, torch.Tensor] = {}
    frozen_hist: dict[int, torch.Tensor] = {}
    lat_in_hist: dict[int, torch.Tensor] = {}
    core_out_hist: dict[tuple[int, int], torch.Tensor] = {}
    final_logits: torch.Tensor | None = None

    for step in range(steps_per_block):
        xt_hist[step] = xt.clone()
        frozen_hist[step] = frozen.clone()
        lat_in_hist[step] = lat.clone() if lat is not None else torch.zeros((1, B_sz, eng.hidden_size), dtype=eng.dtype, device=inf.device)
        torch.manual_seed(seed + 1000 + step)
        torch.cuda.manual_seed_all(seed + 1000 + step)
        drawn, scores, _, lat_out, logits, _ = ls.instrumented_forward_block(
            xt, b_idx, step, alphas[step : step + 1].reshape(1, 1), lat, frozen_mask=frozen
        )
        for r in range(eng.n_loops):
            key = ActivationAddress(b_idx, step, r, 6, "all", "core_out").key()
            core_out_hist[(step, r)] = ls.capture.full_tensors[key].to(inf.device)
        lat = lat_out
        final_logits = logits
        open_pos = ~frozen
        k_c = max(1, B_sz // steps_per_block)
        picks = torch.topk(scores[0].masked_fill(~open_pos, float("-inf")), k=min(k_c, int(open_pos.sum().item()))).indices
        xt[0, picks] = drawn[0, picks]
        frozen[picks] = True

    toks = xt[0].tolist()
    if inf.stop_id in toks:
        toks = toks[: toks.index(inf.stop_id)]
    text = inf.decode(toks, skip_special_tokens=False)

    return {
        "prompt_ids": prompt_ids,
        "p_len": p_len,
        "block_index": b_idx,
        "lo": lo,
        "k_cache": k_cache_snap,
        "v_cache": v_cache_snap,
        "xt_hist": xt_hist,
        "frozen_hist": frozen_hist,
        "lat_in_hist": lat_in_hist,
        "core_out_hist": core_out_hist,
        "final_xt": xt.clone(),
        "final_logits": final_logits.detach().cpu() if final_logits is not None else None,
        "text": text,
    }


@torch.no_grad()
def run_intervened_continuation(
    inf,
    base_traj: dict[str, Any],
    *,
    start_step: int,
    steps_per_block: int = 16,
    seed: int = 42,
    override_cache: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    override_xt: torch.Tensor | None = None,
    override_frozen: torch.Tensor | None = None,
    override_lat_in: torch.Tensor | None = None,
    hooks: list[InterventionHook] | None = None,
    zero_loophole_all: bool = False,
) -> dict[str, Any]:
    """Resume denoising from ``start_step`` under exact matched RNG and specified state interventions."""
    B_sz = inf.block_size
    b_idx = base_traj["block_index"]
    lo = base_traj["lo"]
    p_len = base_traj["p_len"]

    eng = PyTorchBlockEngine(inf, max_seq=p_len + 64, dynamic_cache=True, dtype=torch.bfloat16)
    k_src, v_src = override_cache if override_cache is not None else (base_traj["k_cache"], base_traj["v_cache"])
    eng._k_slots = [k.clone() for k in k_src]
    eng._v_slots = [v.clone() for v in v_src]
    eng.cache_len = lo

    ls = LoopScopeEngine(
        eng,
        config=LoopScopeConfig(capture_full_tensors=False, compute_visit_coda_readout=False, compute_effective_rank=False),
        interventions=hooks or [],
    )

    xt = (override_xt if override_xt is not None else base_traj["xt_hist"][start_step]).clone().to(inf.device)
    frozen = (override_frozen if override_frozen is not None else base_traj["frozen_hist"][start_step]).clone().to(inf.device)
    lat = (override_lat_in if override_lat_in is not None else base_traj["lat_in_hist"][start_step]).clone().to(inf.device)
    if start_step == 0 and override_lat_in is None:
        lat = None

    ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=inf.device)
    alphas = inf.noise.alpha_t(ts)
    last_logits = None

    for step in range(start_step, steps_per_block):
        torch.manual_seed(seed + 1000 + step)
        torch.cuda.manual_seed_all(seed + 1000 + step)
        lat_pass = None if zero_loophole_all else lat
        drawn, scores, _, lat_out, logits, _ = ls.instrumented_forward_block(
            xt, b_idx, step, alphas[step : step + 1].reshape(1, 1), lat_pass, frozen_mask=frozen
        )
        lat = lat_out
        last_logits = logits
        open_pos = ~frozen
        if bool(open_pos.any()):
            k_c = max(1, B_sz // steps_per_block)
            picks = torch.topk(scores[0].masked_fill(~open_pos, float("-inf")), k=min(k_c, int(open_pos.sum().item()))).indices
            xt[0, picks] = drawn[0, picks]
            frozen[picks] = True

    toks = xt[0].tolist()
    if inf.stop_id in toks:
        toks = toks[: toks.index(inf.stop_id)]
    text = inf.decode(toks, skip_special_tokens=False)

    # Collateral metric: fraction of committed tokens matching clean recipient AND KL on non-target positions
    clean_toks = base_traj["final_xt"][0].tolist()
    non_pad_matches = sum(1 for a, b in zip(xt[0].tolist(), clean_toks) if a == b) / float(B_sz)
    kl_from_clean = 0.0
    if last_logits is not None and base_traj["final_logits"] is not None:
        p_clean = F.softmax(base_traj["final_logits"][0].float(), dim=-1)
        lp_int = F.log_softmax(last_logits[0].detach().cpu().float(), dim=-1)
        kl_from_clean = float((p_clean * (p_clean.clamp_min(1e-12).log() - lp_int)).sum(dim=-1).mean().item())

    return {
        "text": text,
        "final_xt": xt[0].tolist(),
        "token_preservation_vs_clean": round(non_pad_matches, 4),
        "kl_from_clean_logits": round(kl_from_clean, 4),
        "final_logits": last_logits.detach().cpu() if last_logits is not None else None,
    }


def _target_logit_margin(inf, logits_cpu: torch.Tensor | None, donor_str: str, rec_str: str) -> float | None:
    if logits_cpu is None:
        return None
    d_ids = inf.tokenizer.encode_text(donor_str)
    r_ids = inf.tokenizer.encode_text(rec_str)
    if not d_ids or not r_ids:
        return None
    d_id, r_id = d_ids[0], r_ids[0]
    if d_id == r_id:
        return 0.0
    # Take max over block positions of (logit[donor] - logit[rec]) on the answer-bearing positions
    lf = logits_cpu[0].float()
    diffs = lf[:, d_id] - lf[:, r_id]
    return float(diffs.max().item())


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_ROOT / "causal_interventions.jsonl"
    if out_jsonl.exists():
        out_jsonl.unlink()

    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
    )
    inf, _, _ = load_basil_native(cfg)
    pairs = build_matched_donor_recipient_pairs(16)
    steps_per_block = 16
    t_int = 4  # Early-mid denoising pass where some syntax is forming and answer is still live!
    r_int = 1  # Mid recurrent core visit (after visit 1, before visits 2 & 3!)

    print(f"=== Stage E: BPD Causal Interventions on {len(pairs)} matched donor/recipient pairs ===", flush=True)
    arm_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pi, pair in enumerate(pairs):
        seed = 20260 + pi * 17
        gen_xt = torch.Generator(device="cpu").manual_seed(seed)
        shared_xt0 = torch.randint(0, inf.vocab_size, (1, inf.block_size), generator=gen_xt, dtype=torch.long)

        # Ensure prompt lengths align in the same block index!
        rec_t = capture_trajectory(inf, pair.recipient_prompt, shared_xt0=shared_xt0, steps_per_block=steps_per_block, seed=seed)
        don_t = capture_trajectory(inf, pair.donor_prompt, shared_xt0=shared_xt0, steps_per_block=steps_per_block, seed=seed)
        same_t = capture_trajectory(inf, pair.same_target_prompt, shared_xt0=shared_xt0, steps_per_block=steps_per_block, seed=seed)

        cache_compatible = (rec_t["lo"] == don_t["lo"] == same_t["lo"])
        rec_clean_correct = check_target_hit(rec_t["text"], pair.recipient_target)
        don_clean_correct = check_target_hit(don_t["text"], pair.donor_target)
        b_idx = rec_t["block_index"]

        # FDN-06 physical dose computations at intervention site (t_int, r_int)
        core_rec = rec_t["core_out_hist"][(t_int, r_int)]
        core_don = don_t["core_out_hist"][(t_int, r_int)]
        core_same = same_t["core_out_hist"][(t_int, r_int)]
        core_chord = donor_chord_cap(core_rec, core_don, max_angle_rad=math.pi / 2.0)

        core_steered, core_cert = fp64_sphere_steer(core_rec, core_don, core_chord, is_point=True)
        core_same_steered, core_same_cert = fp64_sphere_steer(core_rec, core_same, core_chord, is_point=True)
        g_rnd = torch.Generator(device="cpu").manual_seed(seed + 5000)
        rnd_core_dir = torch.randn(core_rec.shape, generator=g_rnd, dtype=torch.float32).to(inf.device)
        core_sham_steered, core_sham_cert = fp64_sphere_steer(core_rec, rnd_core_dir, core_chord, is_point=False)

        lh_rec = rec_t["lat_in_hist"][t_int]
        lh_don = don_t["lat_in_hist"][t_int]
        lh_same = same_t["lat_in_hist"][t_int]
        lh_early = rec_t["lat_in_hist"][1]  # Step 1 (earliest non-zero loophole!)
        perm_idx = torch.randperm(inf.block_size, generator=torch.Generator().manual_seed(seed + 77)).to(inf.device)
        lh_don_shuffled = lh_don[:, perm_idx, :]

        lh_chord = donor_chord_cap(lh_rec, lh_don, max_angle_rad=math.pi / 2.0)
        lh_steered, lh_cert = fp64_sphere_steer(lh_rec, lh_don, lh_chord, is_point=True)
        lh_same_steered, lh_same_cert = fp64_sphere_steer(lh_rec, lh_same, lh_chord, is_point=True)
        rnd_lh_dir = torch.randn(lh_rec.shape, generator=torch.Generator().manual_seed(seed + 6000), dtype=torch.float32).to(inf.device)
        lh_sham_steered, lh_sham_cert = fp64_sphere_steer(lh_rec, rnd_lh_dir, lh_chord, is_point=False)

        def _core_hook(tensor_val: torch.Tensor, name: str, step_target: int = t_int, visit_target: int = r_int) -> list[InterventionHook]:
            return [
                InterventionHook(
                    name=name,
                    block_index=b_idx,
                    denoising_pass=step_target,
                    recurrent_visit=visit_target,
                    physical_layer=6,
                    register="core_out",
                    fn=lambda _t, _a, tv=tensor_val: tv.to(device=_t.device, dtype=_t.dtype),
                )
            ]

        arms_to_run: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
            ("native", dict(start_step=0), None),
            ("zero_loophole_all", dict(start_step=0, zero_loophole_all=True), None),
            ("replay_early_loophole", dict(start_step=t_int, override_lat_in=lh_early), None),
            ("shuffle_donor_loophole", dict(start_step=t_int, override_lat_in=lh_don_shuffled), None),
            (
                "full_state_donor_cache",
                dict(
                    start_step=t_int,
                    override_cache=(don_t["k_cache"], don_t["v_cache"]) if cache_compatible else None,
                    override_xt=don_t["xt_hist"][t_int],
                    override_frozen=don_t["frozen_hist"][t_int],
                    override_lat_in=lh_don,
                    hooks=_core_hook(core_don, "full_core_don"),
                ),
                None,
            ),
            (
                "full_block_state_rec_cache",
                dict(
                    start_step=t_int,
                    override_xt=don_t["xt_hist"][t_int],
                    override_frozen=don_t["frozen_hist"][t_int],
                    override_lat_in=lh_don,
                    hooks=_core_hook(core_don, "full_blk_core_don"),
                ),
                None,
            ),
            ("core_only_fdn06", dict(start_step=t_int, hooks=_core_hook(core_steered, "core_only")), core_cert.to_dict()),
            ("core_only_raw_replace", dict(start_step=t_int, hooks=_core_hook(core_don, "core_raw")), None),
            (
                "token_only_transplant",
                dict(start_step=t_int, override_xt=don_t["xt_hist"][t_int], override_frozen=don_t["frozen_hist"][t_int]),
                None,
            ),
            ("loophole_only_fdn06", dict(start_step=t_int, override_lat_in=lh_steered), lh_cert.to_dict()),
            ("loophole_only_raw_replace", dict(start_step=t_int, override_lat_in=lh_don), None),
            ("sham_random_core", dict(start_step=t_int, hooks=_core_hook(core_sham_steered, "sham_rnd_core")), core_sham_cert.to_dict()),
            ("sham_same_root_core", dict(start_step=t_int, hooks=_core_hook(core_same_steered, "sham_same_core")), core_same_cert.to_dict()),
            ("sham_random_loophole", dict(start_step=t_int, override_lat_in=lh_sham_steered), lh_sham_cert.to_dict()),
            ("sham_same_root_loophole", dict(start_step=t_int, override_lat_in=lh_same_steered), lh_same_cert.to_dict()),
        ]

        # Selected fixtures (first 6 pairs): add cross-pass / cross-visit transportability + SVD low-rank vs random subspace!
        if pi < 6:
            # Cross-pass & cross-visit transportability
            for (td, rd, tr, rr) in [(1, 1, 4, 1), (8, 1, 4, 1), (4, 0, 4, 2), (4, 3, 4, 0)]:
                c_src = don_t["core_out_hist"][(td, rd)]
                c_dst = rec_t["core_out_hist"][(tr, rr)]
                ch = donor_chord_cap(c_dst, c_src, max_angle_rad=math.pi / 2.0)
                st_t, cert_t = fp64_sphere_steer(c_dst, c_src, ch, is_point=True)
                arms_to_run.append(
                    (
                        f"xtransport_t{td}r{rd}_to_t{tr}r{rr}",
                        dict(start_step=tr, hooks=_core_hook(st_t, f"xt_{td}_{rd}_{tr}_{rr}", step_target=tr, visit_target=rr)),
                        cert_t.to_dict(),
                    )
                )
            # SVD low-rank vs norm-matched random subspace on BOTH core_out and loophole_in
            for rank in (8, 32):
                svd_c, svd_cc = svd_low_rank_replace(core_rec, core_don, rank=rank, random_subspace=False)
                rnd_c, rnd_cc = svd_low_rank_replace(core_rec, core_don, rank=rank, random_subspace=True, seed=seed + rank)
                arms_to_run.append((f"svd_core_k{rank}", dict(start_step=t_int, hooks=_core_hook(svd_c, f"svd_c_{rank}")), svd_cc.to_dict()))
                arms_to_run.append((f"randsub_core_k{rank}", dict(start_step=t_int, hooks=_core_hook(rnd_c, f"rnd_c_{rank}")), rnd_cc.to_dict()))

                svd_l, svd_lc = svd_low_rank_replace(lh_rec, lh_don, rank=rank, random_subspace=False)
                rnd_l, rnd_lc = svd_low_rank_replace(lh_rec, lh_don, rank=rank, random_subspace=True, seed=seed + 100 + rank)
                arms_to_run.append((f"svd_loophole_k{rank}", dict(start_step=t_int, override_lat_in=svd_l), svd_lc.to_dict()))
                arms_to_run.append((f"randsub_loophole_k{rank}", dict(start_step=t_int, override_lat_in=rnd_l), rnd_lc.to_dict()))

        for arm_name, kw, cert_dict in arms_to_run:
            if arm_name == "full_state_donor_cache" and not cache_compatible:
                continue
            res = run_intervened_continuation(inf, rec_t, steps_per_block=steps_per_block, seed=seed, **kw)
            donor_hit = check_target_hit(res["text"], pair.donor_target)
            rec_hit = check_target_hit(res["text"], pair.recipient_target)
            fmt_ok = check_format_intact(res["text"], pair.unrelated_anchor)
            d_margin = _target_logit_margin(inf, res["final_logits"], pair.donor_target, pair.recipient_target)

            row = {
                "stage": "E",
                "root_id": pair.root_id,
                "family": pair.family,
                "arm": arm_name,
                "seed": seed,
                "cache_compatible": cache_compatible,
                "rec_clean_correct": rec_clean_correct,
                "don_clean_correct": don_clean_correct,
                "recipient_target": pair.recipient_target,
                "donor_target": pair.donor_target,
                "donor_recovery": donor_hit,
                "recipient_retained": rec_hit,
                "format_intact": fmt_ok,
                "collateral_damage_rate": round(1.0 - res["token_preservation_vs_clean"], 4),
                "kl_from_clean_logits": res["kl_from_clean_logits"],
                "donor_minus_rec_logit_margin": round(d_margin, 4) if d_margin is not None else None,
                "certificate": cert_dict,
                "output_text": res["text"][:200],
            }
            append_atomic_jsonl(out_jsonl, row)
            arm_records[arm_name].append(row)

        print(
            f"  [{pi+1:2d}/{len(pairs)}] {pair.root_id:14s} | clean_ok=({rec_clean_correct},{don_clean_correct}) | "
            f"full_dc={arm_records['full_state_donor_cache'][-1]['donor_recovery'] if cache_compatible else 'skip'} | "
            f"full_blk={arm_records['full_block_state_rec_cache'][-1]['donor_recovery']} | "
            f"tok={arm_records['token_only_transplant'][-1]['donor_recovery']} | "
            f"core={arm_records['core_only_fdn06'][-1]['donor_recovery']} | "
            f"lh={arm_records['loophole_only_fdn06'][-1]['donor_recovery']}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # Summary with paired bootstrap CIs vs shams
    summary: dict[str, Any] = {"n_pairs": len(pairs), "arms": {}, "paired_contrasts": {}}
    for arm_name, recs in sorted(arm_records.items()):
        admitted_vals = [r["certificate"]["admitted"] for r in recs if r.get("certificate") is not None]
        margins = [r["donor_minus_rec_logit_margin"] for r in recs if r.get("donor_minus_rec_logit_margin") is not None]
        summary["arms"][arm_name] = {
            "n": len(recs),
            "donor_recovery_rate": round(sum(1 for r in recs if r["donor_recovery"]) / len(recs), 4),
            "recipient_retained_rate": round(sum(1 for r in recs if r["recipient_retained"]) / len(recs), 4),
            "format_intact_rate": round(sum(1 for r in recs if r["format_intact"]) / len(recs), 4),
            "mean_collateral_damage": round(float(np.mean([r["collateral_damage_rate"] for r in recs])), 4),
            "mean_kl_from_clean": round(float(np.mean([r["kl_from_clean_logits"] for r in recs])), 4),
            "mean_donor_logit_margin": round(float(np.mean(margins)), 4) if margins else None,
            "certificates_all_admitted": all(admitted_vals) if admitted_vals else None,
        }

    def _paired(a: str, b: str, field: str = "donor_recovery") -> dict[str, float]:
        ma = {r["root_id"]: float(r[field]) for r in arm_records.get(a, []) if r.get(field) is not None}
        mb = {r["root_id"]: float(r[field]) for r in arm_records.get(b, []) if r.get(field) is not None}
        common = sorted(set(ma) & set(mb))
        return paired_bootstrap_ci([ma[k] - mb[k] for k in common])

    for cname, a, b in [
        ("full_donor_cache_minus_native", "full_state_donor_cache", "native"),
        ("full_block_rec_cache_minus_native", "full_block_state_rec_cache", "native"),
        ("token_only_minus_native", "token_only_transplant", "native"),
        ("core_fdn06_minus_random_sham", "core_only_fdn06", "sham_random_core"),
        ("core_fdn06_minus_same_root_sham", "core_only_fdn06", "sham_same_root_core"),
        ("loophole_fdn06_minus_random_sham", "loophole_only_fdn06", "sham_random_loophole"),
        ("loophole_fdn06_minus_same_root_sham", "loophole_only_fdn06", "sham_same_root_loophole"),
        ("svd_core_k32_minus_randsub_k32", "svd_core_k32", "randsub_core_k32"),
        ("svd_loophole_k32_minus_randsub_k32", "svd_loophole_k32", "randsub_loophole_k32"),
    ]:
        summary["paired_contrasts"][cname] = {
            "donor_recovery_diff": _paired(a, b, "donor_recovery"),
            "donor_margin_diff": _paired(a, b, "donor_minus_rec_logit_margin"),
        }

    (OUT_ROOT / "stage_e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== Stage E complete! Wrote causal_interventions.jsonl and stage_e_summary.json ===", flush=True)


if __name__ == "__main__":
    main()
