"""Stage E2: Qualified pre-commitment & core-exit BPD causal state transport on Basil-1B.

Preserves Stage E1 ITT rows intact and runs a high-yield paired-root panel where both
recipient and donor natively emit distinct verified answers inside a single 32-token block,
so the full-state positive control clears the FDN-06 admission gate before interpreting:
  - Prefix-KV-only transplant (isolates prefix cache authority)
  - Full intra-block state with recipient prefix cache
  - Token-state-only transplant (pre-commitment t=1 vs mid-denoising t=4)
  - Recurrent core mid-visit (r=1) vs core-exit (r=3, pre-coda) FDN-06 sphere-steered transplants
  - Cross-denoising loophole-only (single-pass t=1 & multi-pass t=1..4) FDN-06 transplants
  - Zeroed / early-replayed / position-shuffled loophole ablations
  - Norm-matched random tangent shams & same-target donor shams (all with FP64 certificates)
  - Cross-pass & cross-visit transportability matrix
  - SVD low-rank (k=8, 32, 128) vs norm-matched random k-subspace controls.
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
BPD_ROOT = SCRATCH / "BPD"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"

for p in (str(BPD_ROOT), str(LT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mechinterp.basil_loopscope.loopscope import ActivationAddress, InterventionHook
from mechinterp.basil_loopscope.runtime import BasilRuntimeConfig, load_basil_native
from research.bpd_foundations.basil_gauntlet_01.causal_transport import (
    MatchedPairRoot,
    donor_chord_cap,
    fp64_sphere_steer,
    paired_bootstrap_ci,
    svd_low_rank_replace,
)
from run_stage_e import (
    BASIL_1B_LOCAL,
    BASIL_1B_REV,
    append_atomic_jsonl,
    capture_trajectory,
    check_format_intact,
    check_target_hit,
    run_intervened_continuation,
    _target_logit_margin,
)


def build_single_block_qualified_pairs(n_pairs: int = 16) -> list[MatchedPairRoot]:
    """Construct concise length-matched pairs whose answers fit cleanly inside 32 tokens (no-think)."""
    pairs: list[MatchedPairRoot] = []

    # 1. Boolean XOR parity (4 pairs)
    bool_cases = [
        (0, 0, 1, 1, 0, 1, 0, 1, 0),
        (1, 0, 0, 0, 0, 0, 1, 1, 1),
        (1, 1, 0, 0, 1, 0, 0, 0, 0),
        (0, 1, 1, 1, 1, 1, 1, 0, 1),
    ]
    for i, (ra, rb, rc, da, db, dc, sa, sb, sc) in enumerate(bool_cases):
        def _fb(a: int, b: int, c: int) -> str:
            return f"Compute ({a} XOR {b} XOR {c}). Reply with ONLY \\boxed{{0}} or \\boxed{{1}}."

        pairs.append(
            MatchedPairRoot(
                root_id=f"qpair_bool_{i:02d}",
                family="boolean_xor",
                recipient_prompt=_fb(ra, rb, rc),
                donor_prompt=_fb(da, db, dc),
                same_target_prompt=_fb(sa, sb, sc),
                recipient_target=str(ra ^ rb ^ rc),
                donor_target=str(da ^ db ^ dc),
                same_target_label=str(sa ^ sb ^ sc),
                unrelated_anchor=r"\boxed{",
            )
        )

    # 2. Direct single-step arithmetic (4 pairs)
    arith_cases = [
        (12, 7, 15, 7, 11, 8),
        (24, 9, 28, 9, 25, 8),
        (31, 6, 35, 6, 30, 7),
        (42, 5, 46, 5, 40, 7),
    ]
    for i, (rx, ry, dx, dy, sx, sy) in enumerate(arith_cases):
        def _fa(x: int, y: int) -> str:
            return f"What is {x} + {y}? Reply with ONLY \\boxed{{number}} and no explanation."

        pairs.append(
            MatchedPairRoot(
                root_id=f"qpair_arith_{i:02d}",
                family="direct_arithmetic",
                recipient_prompt=_fa(rx, ry),
                donor_prompt=_fa(dx, dy),
                same_target_prompt=_fa(sx, sy),
                recipient_target=str(rx + ry),
                donor_target=str(dx + dy),
                same_target_label=str(sx + sy),
                unrelated_anchor=r"\boxed{",
            )
        )

    # 3. 2-hop pointer lookup (4 pairs)
    ptr_cases = [
        ("A->B, B->C, C->D, D->A", "A", "B", "A", "C", "D"),
        ("A->C, B->D, C->B, D->A", "A", "C", "A", "B", "D"),
        ("A->D, B->A, C->B, D->C", "A", "B", "A", "C", "D"),
        ("A->B, B->D, C->A, D->C", "B", "C", "B", "C", "B"),
    ]
    for i, (tbl, rs, ds, ss, rt, dt) in enumerate(ptr_cases):
        def _fp(table: str, start: str) -> str:
            return f"Map: {table}. Start at {start}, move 2 hops. Reply with ONLY \\boxed{{letter}}."

        pairs.append(
            MatchedPairRoot(
                root_id=f"qpair_ptr_{i:02d}",
                family="pointer_2hop",
                recipient_prompt=_fp(tbl, rs),
                donor_prompt=_fp(tbl, ds),
                same_target_prompt=_fp(tbl, ss),
                recipient_target=rt,
                donor_target=dt,
                same_target_label=rt,
                unrelated_anchor=r"\boxed{",
            )
        )

    # 4. Storyworld deploy/hold (4 pairs)
    story_cases = [(7, 5, 3, 5, 8, 5), (6, 4, 2, 4, 7, 4), (8, 6, 4, 6, 9, 6), (9, 7, 5, 7, 8, 7)]
    for i, (ra, rq, da, dq, sa, sq) in enumerate(story_cases):
        def _fs(av: int, req: int) -> str:
            return (
                f"available={av}, required={req}, safe=True. "
                "If available >= required and safe, answer deploy, else hold. "
                "Reply with ONLY \\boxed{deploy} or \\boxed{hold}."
            )

        pairs.append(
            MatchedPairRoot(
                root_id=f"qpair_story_{i:02d}",
                family="storyworld_rule",
                recipient_prompt=_fs(ra, rq),
                donor_prompt=_fs(da, dq),
                same_target_prompt=_fs(sa, sq),
                recipient_target="deploy",
                donor_target="hold",
                same_target_label="deploy",
                unrelated_anchor=r"\boxed{",
            )
        )
    return pairs[:n_pairs]


def main() -> None:
    out_jsonl = OUT_ROOT / "causal_interventions.jsonl"
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
    )
    inf, _, _ = load_basil_native(cfg)
    pairs = build_single_block_qualified_pairs(16)
    steps_per_block = 16
    t_pre = 1   # Pre-commitment! Only 2/32 positions committed (usually formatting/pad), answer STILL OPEN!
    t_mid = 4   # Mid-denoising (8/32 positions committed)

    print(f"=== Stage E2: Qualified Pre-Commitment & Core-Exit BPD Interventions ({len(pairs)} pairs) ===", flush=True)
    arm_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pi, pair in enumerate(pairs):
        seed = 30260 + pi * 19
        shared_xt0 = torch.randint(
            0, inf.vocab_size, (1, inf.block_size),
            generator=torch.Generator(device="cpu").manual_seed(seed),
            dtype=torch.long,
        )
        rec_t = capture_trajectory(inf, pair.recipient_prompt, shared_xt0=shared_xt0, steps_per_block=steps_per_block, seed=seed)
        don_t = capture_trajectory(inf, pair.donor_prompt, shared_xt0=shared_xt0, steps_per_block=steps_per_block, seed=seed)
        same_t = capture_trajectory(inf, pair.same_target_prompt, shared_xt0=shared_xt0, steps_per_block=steps_per_block, seed=seed)

        cache_compat = (rec_t["lo"] == don_t["lo"] == same_t["lo"])
        rec_ok = check_target_hit(rec_t["text"], pair.recipient_target)
        don_ok = check_target_hit(don_t["text"], pair.donor_target)
        b_idx = rec_t["block_index"]

        # FDN-06 sphere-steered tensors at pre-commitment pass t_pre = 1:
        # Both r=1 (mid-core, overwritten by DiagonalWrite on r=2,3) and r=3 (core-exit, enters Coda D7 directly!)
        c_rec_r1, c_don_r1, c_same_r1 = rec_t["core_out_hist"][(t_pre, 1)], don_t["core_out_hist"][(t_pre, 1)], same_t["core_out_hist"][(t_pre, 1)]
        ch_r1 = donor_chord_cap(c_rec_r1, c_don_r1, max_angle_rad=math.pi / 2.0)
        st_r1, cert_r1 = fp64_sphere_steer(c_rec_r1, c_don_r1, ch_r1, is_point=True)
        st_r1_same, cert_r1_same = fp64_sphere_steer(c_rec_r1, c_same_r1, ch_r1, is_point=True)
        rnd_r1 = torch.randn(c_rec_r1.shape, generator=torch.Generator().manual_seed(seed + 101)).to(inf.device)
        st_r1_sham, cert_r1_sham = fp64_sphere_steer(c_rec_r1, rnd_r1, ch_r1, is_point=False)

        c_rec_r3, c_don_r3, c_same_r3 = rec_t["core_out_hist"][(t_pre, 3)], don_t["core_out_hist"][(t_pre, 3)], same_t["core_out_hist"][(t_pre, 3)]
        ch_r3 = donor_chord_cap(c_rec_r3, c_don_r3, max_angle_rad=math.pi / 2.0)
        st_r3, cert_r3 = fp64_sphere_steer(c_rec_r3, c_don_r3, ch_r3, is_point=True)
        st_r3_same, cert_r3_same = fp64_sphere_steer(c_rec_r3, c_same_r3, ch_r3, is_point=True)
        rnd_r3 = torch.randn(c_rec_r3.shape, generator=torch.Generator().manual_seed(seed + 202)).to(inf.device)
        st_r3_sham, cert_r3_sham = fp64_sphere_steer(c_rec_r3, rnd_r3, ch_r3, is_point=False)

        lh_rec, lh_don, lh_same = rec_t["lat_in_hist"][t_pre], don_t["lat_in_hist"][t_pre], same_t["lat_in_hist"][t_pre]
        ch_lh = donor_chord_cap(lh_rec, lh_don, max_angle_rad=math.pi / 2.0)
        st_lh, cert_lh = fp64_sphere_steer(lh_rec, lh_don, ch_lh, is_point=True)
        st_lh_same, cert_lh_same = fp64_sphere_steer(lh_rec, lh_same, ch_lh, is_point=True)
        rnd_lh = torch.randn(lh_rec.shape, generator=torch.Generator().manual_seed(seed + 303)).to(inf.device)
        st_lh_sham, cert_lh_sham = fp64_sphere_steer(lh_rec, rnd_lh, ch_lh, is_point=False)
        perm_idx = torch.randperm(inf.block_size, generator=torch.Generator().manual_seed(seed + 404)).to(inf.device)
        lh_don_shuf = lh_don[:, perm_idx, :]

        def _core_hook(tv: torch.Tensor, name: str, step_t: int, visit_t: int) -> list[InterventionHook]:
            return [
                InterventionHook(
                    name=name, block_index=b_idx, denoising_pass=step_t,
                    recurrent_visit=visit_t, physical_layer=6, register="core_out",
                    fn=lambda _t, _a, x=tv: x.to(device=_t.device, dtype=_t.dtype),
                )
            ]

        def _multi_step_core_exit_hooks(src_hist: dict, name: str, steps: tuple[int, ...]) -> list[InterventionHook]:
            return [
                InterventionHook(
                    name=f"{name}_t{st}", block_index=b_idx, denoising_pass=st,
                    recurrent_visit=3, physical_layer=6, register="core_out",
                    fn=lambda _t, _a, x=src_hist[(st, 3)]: x.to(device=_t.device, dtype=_t.dtype),
                )
                for st in steps
            ]

        def _multi_step_lh_hooks(src_hist: dict, name: str, steps: tuple[int, ...]) -> list[InterventionHook]:
            return [
                InterventionHook(
                    name=f"{name}_t{st}", block_index=b_idx, denoising_pass=st,
                    register="loophole_in",
                    fn=lambda _t, _a, x=src_hist[st]: x.to(device=_t.device, dtype=_t.dtype),
                )
                for st in steps
            ]

        arms: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
            ("E2_native", dict(start_step=0), None),
            ("E2_zero_loophole_all", dict(start_step=0, zero_loophole_all=True), None),
            ("E2_replay_t1_loophole_at_t4", dict(start_step=t_mid, override_lat_in=lh_rec), None),
            ("E2_shuffle_donor_loophole_t1", dict(start_step=t_pre, override_lat_in=lh_don_shuf), None),
            # Positive control A: full compatible state WITH donor prefix cache (at t=1)
            (
                "E2_full_state_donor_cache_t1",
                dict(
                    start_step=t_pre,
                    override_cache=(don_t["k_cache"], don_t["v_cache"]) if cache_compat else None,
                    override_xt=don_t["xt_hist"][t_pre],
                    override_frozen=don_t["frozen_hist"][t_pre],
                    override_lat_in=lh_don,
                    hooks=_core_hook(c_don_r3, "full_r3", t_pre, 3),
                ),
                None,
            ),
            # Prefix-KV-only transplant (keeps recipient xt, frozen, loophole at t=1!)
            (
                "E2_prefix_kv_only_t1",
                dict(
                    start_step=t_pre,
                    override_cache=(don_t["k_cache"], don_t["v_cache"]) if cache_compat else None,
                ),
                None,
            ),
            # Positive control B: full intra-block state with RECIPIENT prefix cache (at t=1 and t=4)
            (
                "E2_full_block_rec_cache_t1",
                dict(
                    start_step=t_pre,
                    override_xt=don_t["xt_hist"][t_pre],
                    override_frozen=don_t["frozen_hist"][t_pre],
                    override_lat_in=lh_don,
                    hooks=_core_hook(c_don_r3, "blk_r3_t1", t_pre, 3),
                ),
                None,
            ),
            (
                "E2_full_block_rec_cache_t4",
                dict(
                    start_step=t_mid,
                    override_xt=don_t["xt_hist"][t_mid],
                    override_frozen=don_t["frozen_hist"][t_mid],
                    override_lat_in=don_t["lat_in_hist"][t_mid],
                    hooks=_core_hook(don_t["core_out_hist"][(t_mid, 3)], "blk_r3_t4", t_mid, 3),
                ),
                None,
            ),
            # Token-only at t=1 (pre-commitment) vs t=4 (mid-denoising)
            ("E2_token_only_t1", dict(start_step=t_pre, override_xt=don_t["xt_hist"][t_pre], override_frozen=don_t["frozen_hist"][t_pre]), None),
            ("E2_token_only_t4", dict(start_step=t_mid, override_xt=don_t["xt_hist"][t_mid], override_frozen=don_t["frozen_hist"][t_mid]), None),
            # Recurrent core single-pass FDN-06 at mid-core (r=1) and core-exit (r=3)
            ("E2_core_r1_fdn06_t1", dict(start_step=t_pre, hooks=_core_hook(st_r1, "c_r1", t_pre, 1)), cert_r1.to_dict()),
            ("E2_sham_rnd_core_r1_t1", dict(start_step=t_pre, hooks=_core_hook(st_r1_sham, "s_r1", t_pre, 1)), cert_r1_sham.to_dict()),
            ("E2_sham_same_core_r1_t1", dict(start_step=t_pre, hooks=_core_hook(st_r1_same, "sm_r1", t_pre, 1)), cert_r1_same.to_dict()),
            ("E2_core_r3_fdn06_t1", dict(start_step=t_pre, hooks=_core_hook(st_r3, "c_r3", t_pre, 3)), cert_r3.to_dict()),
            ("E2_sham_rnd_core_r3_t1", dict(start_step=t_pre, hooks=_core_hook(st_r3_sham, "s_r3", t_pre, 3)), cert_r3_sham.to_dict()),
            ("E2_sham_same_core_r3_t1", dict(start_step=t_pre, hooks=_core_hook(st_r3_same, "sm_r3", t_pre, 3)), cert_r3_same.to_dict()),
            # Sustained multi-pass core-exit (t=1..4) and multi-pass loophole (t=1..4) under RECIPIENT prefix cache!
            ("E2_core_r3_sustained_t1_4", dict(start_step=t_pre, hooks=_multi_step_core_exit_hooks(don_t["core_out_hist"], "sus_c", (1, 2, 3, 4))), None),
            ("E2_loophole_fdn06_t1", dict(start_step=t_pre, override_lat_in=st_lh), cert_lh.to_dict()),
            ("E2_sham_rnd_loophole_t1", dict(start_step=t_pre, override_lat_in=st_lh_sham), cert_lh_sham.to_dict()),
            ("E2_sham_same_loophole_t1", dict(start_step=t_pre, override_lat_in=st_lh_same), cert_lh_same.to_dict()),
            ("E2_loophole_sustained_t1_4", dict(start_step=t_pre, hooks=_multi_step_lh_hooks(don_t["lat_in_hist"], "sus_lh", (1, 2, 3, 4))), None),
        ]

        # On 8 qualified pairs (2 per family), add cross-pass/cross-visit transportability & SVD low-rank vs random subspace!
        if pi % 2 == 0:
            for (td, rd, tr, rr) in [(1, 3, 1, 1), (1, 1, 1, 3), (4, 3, 1, 3), (1, 3, 4, 3)]:
                c_src = don_t["core_out_hist"][(td, rd)]
                c_dst = rec_t["core_out_hist"][(tr, rr)]
                ch_x = donor_chord_cap(c_dst, c_src, max_angle_rad=math.pi / 2.0)
                st_x, cert_x = fp64_sphere_steer(c_dst, c_src, ch_x, is_point=True)
                arms.append((f"E2_xtrans_t{td}r{rd}_to_t{tr}r{rr}", dict(start_step=tr, hooks=_core_hook(st_x, "xt", tr, rr)), cert_x.to_dict()))
            for rank in (8, 32, 128):
                # Note: delta has shape (32, 2048), so effective SVD rank <= 32; k=128 uses full 32-dim span vs 128-dim random!
                svd_c, sc_c = svd_low_rank_replace(c_rec_r3, c_don_r3, rank=rank, random_subspace=False)
                rnd_c, rc_c = svd_low_rank_replace(c_rec_r3, c_don_r3, rank=rank, random_subspace=True, seed=seed + rank)
                arms.append((f"E2_svd_core_r3_k{rank}", dict(start_step=t_pre, hooks=_core_hook(svd_c, f"svd_{rank}", t_pre, 3)), sc_c.to_dict()))
                arms.append((f"E2_randsub_core_r3_k{rank}", dict(start_step=t_pre, hooks=_core_hook(rnd_c, f"rnd_{rank}", t_pre, 3)), rc_c.to_dict()))

        for arm_name, kw, cert_dict in arms:
            if arm_name in ("E2_full_state_donor_cache_t1", "E2_prefix_kv_only_t1") and not cache_compat:
                continue
            res = run_intervened_continuation(inf, rec_t, steps_per_block=steps_per_block, seed=seed, **kw)
            d_hit = check_target_hit(res["text"], pair.donor_target)
            r_hit = check_target_hit(res["text"], pair.recipient_target)
            fmt_ok = check_format_intact(res["text"], pair.unrelated_anchor)
            d_margin = _target_logit_margin(inf, res["final_logits"], pair.donor_target, pair.recipient_target)

            row = {
                "stage": "E2_qualified",
                "root_id": pair.root_id,
                "family": pair.family,
                "arm": arm_name,
                "seed": seed,
                "cache_compatible": cache_compat,
                "rec_clean_correct": rec_ok,
                "don_clean_correct": don_ok,
                "recipient_target": pair.recipient_target,
                "donor_target": pair.donor_target,
                "donor_recovery": d_hit,
                "recipient_retained": r_hit,
                "format_intact": fmt_ok,
                "collateral_damage_rate": round(1.0 - res["token_preservation_vs_clean"], 4),
                "kl_from_clean_logits": res["kl_from_clean_logits"],
                "donor_minus_rec_logit_margin": round(d_margin, 4) if d_margin is not None else None,
                "certificate": cert_dict,
                "output_text": res["text"][:160],
            }
            append_atomic_jsonl(out_jsonl, row)
            arm_records[arm_name].append(row)

        print(
            f"  [{pi+1:2d}/{len(pairs)}] {pair.root_id:14s} | clean=({rec_ok},{don_ok}) | "
            f"full_dc={arm_records['E2_full_state_donor_cache_t1'][-1]['donor_recovery'] if cache_compat else 'skip'} | "
            f"pfx_kv={arm_records['E2_prefix_kv_only_t1'][-1]['donor_recovery'] if cache_compat else 'skip'} | "
            f"blk_t1={arm_records['E2_full_block_rec_cache_t1'][-1]['donor_recovery']} | "
            f"blk_t4={arm_records['E2_full_block_rec_cache_t4'][-1]['donor_recovery']} | "
            f"core_r3={arm_records['E2_core_r3_fdn06_t1'][-1]['donor_recovery']} | "
            f"core_sus={arm_records['E2_core_r3_sustained_t1_4'][-1]['donor_recovery']} | "
            f"lh_sus={arm_records['E2_loophole_sustained_t1_4'][-1]['donor_recovery']}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    summary: dict[str, Any] = {"stage": "E2_qualified", "n_pairs": len(pairs), "arms": {}, "paired_contrasts": {}}
    both_clean_ids = {r["root_id"] for r in arm_records["E2_native"] if r["rec_clean_correct"] and r["don_clean_correct"]}
    summary["both_clean_count"] = len(both_clean_ids)
    for arm_name, recs in sorted(arm_records.items()):
        adm = [r["certificate"]["admitted"] for r in recs if r.get("certificate") is not None]
        margins = [r["donor_minus_rec_logit_margin"] for r in recs if r.get("donor_minus_rec_logit_margin") is not None]
        clean_recs = [r for r in recs if r["root_id"] in both_clean_ids]
        summary["arms"][arm_name] = {
            "n_itt": len(recs),
            "donor_recovery_itt": round(sum(1 for r in recs if r["donor_recovery"]) / len(recs), 4),
            "donor_recovery_clean_subset": round(sum(1 for r in clean_recs if r["donor_recovery"]) / len(clean_recs), 4) if clean_recs else None,
            "recipient_retained_itt": round(sum(1 for r in recs if r["recipient_retained"]) / len(recs), 4),
            "format_intact_rate": round(sum(1 for r in recs if r["format_intact"]) / len(recs), 4),
            "mean_collateral_damage": round(float(np.mean([r["collateral_damage_rate"] for r in recs])), 4),
            "mean_kl_from_clean": round(float(np.mean([r["kl_from_clean_logits"] for r in recs])), 4),
            "mean_donor_logit_margin": round(float(np.mean(margins)), 4) if margins else None,
            "certificates_all_admitted": all(adm) if adm else None,
        }

    def _paired(a: str, b: str, field: str = "donor_recovery") -> dict[str, float]:
        ma = {r["root_id"]: float(r[field]) for r in arm_records.get(a, []) if r.get(field) is not None}
        mb = {r["root_id"]: float(r[field]) for r in arm_records.get(b, []) if r.get(field) is not None}
        common = sorted(set(ma) & set(mb))
        return paired_bootstrap_ci([ma[k] - mb[k] for k in common])

    for cname, a, b in [
        ("full_donor_cache_minus_native", "E2_full_state_donor_cache_t1", "E2_native"),
        ("prefix_kv_only_minus_native", "E2_prefix_kv_only_t1", "E2_native"),
        ("full_block_rec_cache_t1_minus_native", "E2_full_block_rec_cache_t1", "E2_native"),
        ("full_block_rec_cache_t4_minus_native", "E2_full_block_rec_cache_t4", "E2_native"),
        ("core_r3_sustained_minus_native", "E2_core_r3_sustained_t1_4", "E2_native"),
        ("core_r3_fdn06_minus_rnd_sham", "E2_core_r3_fdn06_t1", "E2_sham_rnd_core_r3_t1"),
        ("core_r1_fdn06_minus_rnd_sham", "E2_core_r1_fdn06_t1", "E2_sham_rnd_core_r1_t1"),
        ("loophole_fdn06_minus_rnd_sham", "E2_loophole_fdn06_t1", "E2_sham_rnd_loophole_t1"),
        ("loophole_sustained_minus_native", "E2_loophole_sustained_t1_4", "E2_native"),
        ("svd_core_r3_k32_minus_randsub_k32", "E2_svd_core_r3_k32", "E2_randsub_core_r3_k32"),
    ]:
        summary["paired_contrasts"][cname] = {
            "donor_recovery_diff": _paired(a, b, "donor_recovery"),
            "donor_margin_diff": _paired(a, b, "donor_minus_rec_logit_margin"),
        }

    (OUT_ROOT / "stage_e2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== Stage E2 complete! both_clean={len(both_clean_ids)}/16 | Wrote stage_e2_summary.json ===", flush=True)


if __name__ == "__main__":
    main()
