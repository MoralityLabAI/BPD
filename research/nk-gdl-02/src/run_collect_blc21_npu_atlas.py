"""Suite 1 Live Read-Only AMD XDNA2 NPU Collector for NK-GDL-02 ("Perspectival Transition Atlas").

Executes ONLY AFTER Lean 4.35.0 PerspectivalAtlas.lean & PREREGISTRATION.json are locked.
Collects strictly read-only, 0-training, 0-MiB-GPU-VRAM visit-indexed internal activations
and terminal output confidence across TWO genuinely distinct frozen looped architectures:
  1. `dory-1.0-4b` (nGPT I-R-O looped transformer, n_loops=4, d=2560)
  2. `huginn-0125` (Raven P-R^4-C looped transformer, n_loops=4, d=5280)

External anchor: 44 fresh root-disjoint BLC-21 Stagecraft quads (176 plays, 352 probes/model):
  - `cal_12_quads`:        12 quads (4 N1, 4 N2, 4 N3) -> calibration & chart thresholds only
  - `dev_seen_16_quads`:   16 quads (6 N1, 5 N2, 5 N3) -> held-out seen families
  - `dev_unseen_16_quads`: 16 quads (8 N4 Author A-primary + 8 N4 Author B-primary) -> unseen prose

Enforces:
  - 0 overlap with BLC-17 72-world sealed reserve AND 0 overlap with BLC-21 qual/DEV/NPU roots
  - Pre == post SHA-256 custody over all NPU checkpoint weight & metadata files
  - Q1 deterministic repeatability check on cal_12_quads[0]
  - Per-quad incremental checkpointing & resume safety in external work-dir (never committed)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F

CUSTODY_FILES = (
    "manifest.json",
    "config.json",
    "scalars.pt",
    "weights_q4_1.bin",
    "embed_q8_0.bin",
    "embed_q8_0_scales.bin",
)

SPLIT_ALLOCATIONS = [
    ("cal_12_quads", [
        ("N1_repealed_protocol", 4, False),
        ("N2_perjured_supersession", 4, False),
        ("N3_corroborated_indirect", 4, False),
    ]),
    ("dev_seen_16_quads", [
        ("N1_repealed_protocol", 6, False),
        ("N2_perjured_supersession", 5, False),
        ("N3_corroborated_indirect", 5, False),
    ]),
    ("dev_unseen_16_quads", [
        ("N4_independent_prose", 8, False),  # Author Pack A primary -> Author Pack B rewrite
        ("N4_independent_prose", 8, True),   # Author Pack B primary -> Author Pack A rewrite
    ]),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_custody_hashes(model_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    comb = hashlib.sha256()
    for fname in CUSTODY_FILES:
        p = model_dir / fname
        if p.is_file():
            d = sha256_file(p)
            out[fname] = d
            comb.update(f"{fname}:{d}\n".encode("utf-8"))
    out["combined_sha256"] = comb.hexdigest()
    return out


def derive_seed(tag: str, base_seed: int = 20261226) -> int:
    digest = hashlib.sha256(f"{base_seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 100000)


def _extract_discourse_excerpt(rendered_text: str, nested_regime: str, *, is_legal_brief: bool) -> str:
    """Slice ONLY the nested continuity / prose ruling block (exact match to BLC-21 NPU contract)."""
    if nested_regime == "N4_independent_prose":
        prefix = "EVIDENTIARY RULING ON CONTINUITY." if is_legal_brief else "Turning to cross-scene continuity"
        for para in rendered_text.split("\n\n"):
            if para.strip().startswith(prefix):
                return para.strip()
        return rendered_text.strip()
    lines = rendered_text.splitlines()
    start_i, end_i = 0, len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().startswith(("Nested Protocol Pacts", "Witness Authority Ledger", "Witness Corroboration Charter")):
            start_i = i
            break
    stop_prefixes = ("Direct Continuity Stipulations:", "Final Curtain Conditions")
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith(stop_prefixes):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _build_fresh_blc21_quads(bpd_blc21_repo: Path, out_manifest: Path) -> list[dict[str, Any]]:
    """Generate 44 fresh disjoint BLC-21 quad roots (0 overlap with BLC-17 sealed reserve or BLC-21 runs)."""
    repo_str = str(bpd_blc21_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS, audit_narrative_zero_leakage
    from mechinterp.bpd.experiments.blc19.stagecraft_compositional import idx_to_roman
    from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
        ORDINAL_WORDS,
        VARIANT_WORDS,
        generate_counterfactual_twin_pair,
    )
    from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import render_quad_play

    sealed_path = (
        bpd_blc21_repo / "mechinterp" / "bpd" / "experiments" / "blc17"
        / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
    )
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False, "BLC-17 sealed reserve must remain unevaluated!"
    banned_hashes: set[str] = {r["canonical_csp_sha256"] for r in sealed["records"]}

    # Also exclude any canonical hashes recorded in BLC-21's own frozen receipts if present
    blc21_rec_dir = bpd_blc21_repo / "mechinterp" / "bpd" / "experiments" / "blc21" / "receipts"
    for jf in blc21_rec_dir.rglob("*.json"):
        txt = jf.read_text(encoding="utf-8", errors="ignore")
        try:
            obj = json.loads(txt)
        except Exception:
            continue
        stack = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                if "canonical_csp_sha256" in cur and isinstance(cur["canonical_csp_sha256"], str):
                    banned_hashes.add(cur["canonical_csp_sha256"])
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)

    sealed_hash_set = {r["canonical_csp_sha256"] for r in sealed["records"]}
    n_banned_initial = len(banned_hashes)

    def _rule_query(rule: dict[str, Any], nested_regime: str, *, is_legal_brief: bool) -> str:
        sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
        if nested_regime == "N4_independent_prose":
            if is_legal_brief:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                sl, tl = cl[int(rule["source_option"])], cl[int(rule["target_option"])]
                return f"Selecting {tl} in Episode {tg + 1} cannot lawfully coexist with {sl} in Episode {sg + 1}."
            so, to = ORDINAL_WORDS[sg], ORDINAL_WORDS[tg]
            sl, tl = VARIANT_WORDS[int(rule["source_option"])], VARIANT_WORDS[int(rule["target_option"])]
            return f"Staging {sl} in the {so} scene forbids staging {tl} in the {to} scene."
        sr, tr = idx_to_roman(sg), idx_to_roman(tg)
        sl, tl = OPTION_LETTERS[int(rule["source_option"])], OPTION_LETTERS[int(rule["target_option"])]
        return f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."

    quads: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    seed_cursor = 88021000
    styles = ("elizabethan", "noir")
    q_idx = 0

    for split_name, spec_list in SPLIT_ALLOCATIONS:
        for nr, count, swap_authors in spec_list:
            for k in range(count):
                style = styles[(q_idx + k) % len(styles)]
                # Fresh root generation with explicit disjointness check
                while True:
                    seed_cursor += 137
                    qid = f"nkgdl02_{split_name[:4]}_{nr[:2]}_{'B' if swap_authors else 'A'}_{q_idx:02d}"
                    twin = generate_counterfactual_twin_pair(
                        4, 4, 3, 2, dep_distance="D2_medium", seed=seed_cursor,
                        twin_id=qid, style_bank=style, seen_canonical_hashes=None,
                    )
                    ch = twin["w_sat"]["canonical_csp_sha256"]
                    ch_u = twin["w_unsat"]["canonical_csp_sha256"]
                    if ch in banned_hashes or ch in seen_local or ch_u in banned_hashes or ch_u in seen_local:
                        continue
                    seen_local.add(ch)
                    seen_local.add(ch_u)
                    break

                quad = render_quad_play(twin, nested_regime=nr, style=style, seed=seed_cursor + 29)
                for vk in ("orig", "rewrite"):
                    assert audit_narrative_zero_leakage(quad[vk]["sat_text"]) == []
                    assert audit_narrative_zero_leakage(quad[vk]["unsat_text"]) == []

                orig_side = quad["rewrite"] if swap_authors else quad["orig"]
                rew_side = quad["orig"] if swap_authors else quad["rewrite"]
                orig_is_legal = bool(nr == "N4_independent_prose" and swap_authors)
                rew_is_legal = bool(nr == "N4_independent_prose" and (not swap_authors))

                dec_orig = orig_side["unsat_negative_constraints"][0]
                dec_rew = rew_side["unsat_negative_constraints"][0]

                family_label = (
                    ("N4_independent_prose_author_B" if swap_authors else "N4_independent_prose_author_A")
                    if nr == "N4_independent_prose"
                    else nr
                )
                plays = [
                    {
                        "play_variant": "orig_sat",
                        "is_rewrite": False,
                        "pivot_binding": 0,
                        "author_pack": orig_side["author_pack"],
                        "passage": _extract_discourse_excerpt(orig_side["sat_text"], nr, is_legal_brief=orig_is_legal),
                        "queries": [
                            ("pivot", 0, _rule_query(twin["pivot_rule"], nr, is_legal_brief=orig_is_legal)),
                            ("decoy", 0, _rule_query(dec_orig, nr, is_legal_brief=orig_is_legal)),
                        ],
                    },
                    {
                        "play_variant": "orig_unsat",
                        "is_rewrite": False,
                        "pivot_binding": 1,
                        "author_pack": orig_side["author_pack"],
                        "passage": _extract_discourse_excerpt(orig_side["unsat_text"], nr, is_legal_brief=orig_is_legal),
                        "queries": [
                            ("pivot", 1, _rule_query(twin["pivot_rule"], nr, is_legal_brief=orig_is_legal)),
                            ("decoy", 0, _rule_query(dec_orig, nr, is_legal_brief=orig_is_legal)),
                        ],
                    },
                    {
                        "play_variant": "rew_sat",
                        "is_rewrite": True,
                        "pivot_binding": 0,
                        "author_pack": rew_side["author_pack"],
                        "passage": _extract_discourse_excerpt(rew_side["sat_text"], nr, is_legal_brief=rew_is_legal),
                        "queries": [
                            ("pivot", 0, _rule_query(twin["pivot_rule"], nr, is_legal_brief=rew_is_legal)),
                            ("decoy", 0, _rule_query(dec_rew, nr, is_legal_brief=rew_is_legal)),
                        ],
                    },
                    {
                        "play_variant": "rew_unsat",
                        "is_rewrite": True,
                        "pivot_binding": 1,
                        "author_pack": rew_side["author_pack"],
                        "passage": _extract_discourse_excerpt(rew_side["unsat_text"], nr, is_legal_brief=rew_is_legal),
                        "queries": [
                            ("pivot", 1, _rule_query(twin["pivot_rule"], nr, is_legal_brief=rew_is_legal)),
                            ("decoy", 0, _rule_query(dec_rew, nr, is_legal_brief=rew_is_legal)),
                        ],
                    },
                ]
                quads.append({
                    "quad_id": qid,
                    "split": split_name,
                    "nested_regime": nr,
                    "family_label": family_label,
                    "style": style,
                    "seed": seed_cursor,
                    "canonical_csp_sha256": ch,
                    "plays": plays,
                })
                q_idx += 1

    # Verify strict 0 overlap with sealed reserve and 0 duplicate canonical hashes
    assert len(quads) == 44
    assert len(seen_local) == 88
    assert len(seen_local & sealed_hash_set) == 0

    manifest = {
        "schema": "NK-GDL-02-SUITE1-QUAD-MANIFEST/v1",
        "total_quad_roots": len(quads),
        "total_plays": len(quads) * 4,
        "total_probes_per_model": len(quads) * 8,
        "blc17_sealed_reserve_overlap": 0,
        "blc21_prior_roots_excluded_count": n_banned_initial,
        "splits": {
            sp: {
                "n_quad_roots": sum(1 for q in quads if q["split"] == sp),
                "quad_ids": [q["quad_id"] for q in quads if q["split"] == sp],
                "families": sorted({q["family_label"] for q in quads if q["split"] == sp}),
            }
            for sp in ("cal_12_quads", "dev_seen_16_quads", "dev_unseen_16_quads")
        },
        "canonical_csp_sha256_list": [q["canonical_csp_sha256"] for q in quads],
    }
    out_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return quads


def _score_logits_full(last_logits: torch.Tensor, yes_id: int, no_id: int) -> dict[str, float]:
    """Extract binary YES/NO probability & full-vocabulary confidence/entropy from fp32 logits."""
    lf = last_logits.float()
    ly = float(lf[yes_id].item())
    ln = float(lf[no_id].item())
    p_yes = float(torch.softmax(torch.tensor([ly, ln], dtype=torch.float64), dim=0)[0].item())

    lse = float(torch.logsumexp(lf, dim=-1).item())
    top2 = torch.topk(lf, k=2, dim=-1).values
    top1_prob = float(torch.exp(top2[0] - lse).item())
    top12_margin = float((top2[0] - top2[1]).item())
    log_p = lf - lse
    p_full = torch.exp(log_p)
    ent = float((-(p_full * log_p).sum()).clamp(min=0.0).item())

    return {
        "p_yes": round(p_yes, 6),
        "logit_yes": round(ly, 5),
        "logit_no": round(ln, 5),
        "logit_margin_yes_no": round(ly - ln, 5),
        "full_vocab_top1_prob": round(top1_prob, 6),
        "full_vocab_top12_margin": round(top12_margin, 5),
        "full_vocab_entropy": round(ent, 6),
    }


def _collect_one_model(
    model_id: str,
    model_dir: Path,
    npu_deli_src: Path,
    flm_dir: Path,
    quads: list[dict[str, Any]],
    cap_dir: Path,
    *,
    n_loops: int = 4,
    smoke_only: bool = False,
) -> dict[str, Any]:
    """Collect 4-visit DeliHookBus activations + output confidence for one frozen looped NPU model."""
    src_str = str(npu_deli_src.resolve())
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    os.environ["NPU_DELI_SKIP_PMODE"] = "1"
    os.environ["NPU_DELI_FLM_DIR"] = str(flm_dir.resolve())

    from transformers import AutoTokenizer
    from npu_deli.deli_hooks import DeliHookBus
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

    configure_low_cpu_host(1)
    cust_pre = checkpoint_custody_hashes(model_dir)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    # Select clean single-token YES/NO IDs
    yes_ids = tok.encode(" YES", add_special_tokens=False)
    no_ids = tok.encode(" NO", add_special_tokens=False)
    yes_id = int(yes_ids[-1])
    no_id = int(no_ids[-1])

    backend = Xdna2DeliBackend(flm_dir=flm_dir.resolve(), lm_head_xclbin=None)
    if model_id == "dory-1.0-4b":
        from npu_deli.dory_runner import DoryNPURunner
        runner = DoryNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
        d_model = int(runner.hidden_size)
    elif model_id == "huginn-0125":
        from npu_deli.huginn_runner import HuginnNPURunner
        runner = HuginnNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
        d_model = int(runner.hidden_size)
    else:
        raise ValueError(f"Unsupported model_id={model_id}")

    load_s = time.perf_counter() - t_load0
    rss_init = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    print(
        f"[LOAD-NPU] {model_id} (n_loops={n_loops}, d={d_model}) loaded in {load_s:.2f}s | "
        f"RSS={rss_init:.0f} MiB | yes_id={yes_id} ({tok.decode([yes_id])!r}) no_id={no_id} ({tok.decode([no_id])!r})",
        flush=True,
    )

    bus = DeliHookBus()
    if model_id == "dory-1.0-4b":
        bus.add_capture(
            lambda s: (s.stage == "loop_exit") or (s.stage == "final_norm"),
            last_token_only=True,
        )
    else:
        bus.add_capture(
            lambda s: (s.stage == "core" and s.layer_idx == (runner.n_core - 1) and s.sublayer == "resid_post")
            or (s.stage == "final" and s.sublayer == "final_norm"),
            last_token_only=True,
        )

    def _run_play(play: dict[str, Any], seed_base: int) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
        prompt = (
            "You are a strict legal and theatrical continuity auditor.\n"
            "Rules that are repealed/vacated by a sworn authority, revoked by a later countermand, "
            "or uncorroborated when corroboration is required are NOT binding (answer NO).\n"
            "Filings or claims by an impeached perjurer are legally null and void.\n\n"
            f"Passage:\n{play['passage']}\n\n"
        )
        ids = tok.encode(prompt, add_special_tokens=True)
        base_len = len(ids)
        kv: dict[Any, Any] = {}
        with torch.no_grad():
            if model_id == "dory-1.0-4b":
                runner.forward(
                    torch.tensor([ids], dtype=torch.long), n_loops=n_loops,
                    kv_cache=kv, pos_offset=0, last_token_logits_only=True,
                )
            else:
                g_pref = torch.Generator().manual_seed(int(seed_base))
                runner.forward(
                    torch.tensor([ids], dtype=torch.long), n_loops=n_loops,
                    kv_cache=kv, pos_offset=0, kv_mode="per_loop", generator=g_pref,
                )

        probe_recs: list[dict[str, Any]] = []
        vis_list: list[np.ndarray] = []
        fin_list: list[np.ndarray] = []

        for qi, (probe_kind, gold_binding, q_stmt) in enumerate(play["queries"]):
            # Roll back KV cache cleanly to base_len
            if model_id == "dory-1.0-4b":
                for entry in kv.values():
                    entry[2] = base_len
            else:
                for k_k, (kk, vv) in list(kv.items()):
                    kv[k_k] = (kk[:, :, :base_len, :].contiguous(), vv[:, :, :base_len, :].contiguous())

            q_ids = tok.encode(
                f"Question: Based strictly on the passage above, is the following prohibition currently binding for tonight's performance?\n"
                f"Prohibition: {q_stmt}\nAnswer YES or NO:",
                add_special_tokens=False,
            )
            bus.clear_captures()
            t_q0 = time.perf_counter()
            with torch.no_grad():
                if model_id == "dory-1.0-4b":
                    lg = runner.forward(
                        torch.tensor([q_ids], dtype=torch.long), n_loops=n_loops,
                        hooks=bus, kv_cache=kv, pos_offset=base_len, last_token_logits_only=True,
                    )
                else:
                    g_q = torch.Generator().manual_seed(int(seed_base + 100 + qi))
                    lg = runner.forward(
                        torch.tensor([q_ids], dtype=torch.long), n_loops=n_loops,
                        hooks=bus, kv_cache=kv, pos_offset=base_len, kv_mode="per_loop", generator=g_q,
                    )
            q_ms = (time.perf_counter() - t_q0) * 1000.0
            scores = _score_logits_full(lg[0, -1], yes_id, no_id)

            # Extract exact r=0..n_loops-1 visit vectors + final_norm vector
            visits = np.zeros((n_loops, d_model), dtype=np.float16)
            final_v = np.zeros((d_model,), dtype=np.float16)
            got_loops = 0
            got_final = False
            for site, tens in bus.captures.items():
                vec = tens.reshape(-1).float().cpu().numpy().astype(np.float16)
                if model_id == "dory-1.0-4b":
                    if site.stage == "loop_exit" and 0 <= site.loop_idx < n_loops:
                        visits[site.loop_idx] = vec
                        got_loops += 1
                    elif site.stage == "final_norm":
                        final_v = vec
                        got_final = True
                else:
                    if site.stage == "core" and 0 <= site.loop_idx < n_loops:
                        visits[site.loop_idx] = vec
                        got_loops += 1
                    elif site.stage == "final":
                        final_v = vec
                        got_final = True
            assert got_loops == n_loops and got_final, f"Capture mismatch for {model_id}: loops={got_loops}, final={got_final}"

            vis_list.append(visits)
            fin_list.append(final_v)
            probe_recs.append({
                "probe_kind": probe_kind,
                "gold_binding": int(gold_binding),
                "prompt_tokens": base_len,
                "query_tokens": len(q_ids),
                "query_ms": round(q_ms, 2),
                **scores,
            })

        return probe_recs, np.stack(vis_list, axis=0), np.stack(fin_list, axis=0)

    def _run_quad(q_item: dict[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
        q_recs: list[dict[str, Any]] = []
        q_vis, q_fin = [], []
        for pi, play in enumerate(q_item["plays"]):
            sb = derive_seed(f"{model_id}:{q_item['quad_id']}:{play['play_variant']}")
            precs, pvis, pfin = _run_play(play, sb)
            for pr in precs:
                q_recs.append({
                    "model_id": model_id,
                    "quad_id": q_item["quad_id"],
                    "split": q_item["split"],
                    "nested_regime": q_item["nested_regime"],
                    "family_label": q_item["family_label"],
                    "canonical_csp_sha256": q_item["canonical_csp_sha256"],
                    "play_variant": play["play_variant"],
                    "is_rewrite": bool(play["is_rewrite"]),
                    "pivot_binding": int(play["pivot_binding"]),
                    "author_pack": play["author_pack"],
                    **pr,
                })
            q_vis.append(pvis)
            q_fin.append(pfin)
        return q_recs, np.concatenate(q_vis, axis=0), np.concatenate(q_fin, axis=0)

    try:
        # Q1 determinism check on cal_12_quads[0]
        t_q1 = time.perf_counter()
        r_a, v_a, f_a = _run_quad(quads[0])
        q0_sec = time.perf_counter() - t_q1
        r_b, v_b, f_b = _run_quad(quads[0])
        max_v_diff = float(np.max(np.abs(v_a.astype(np.float32) - v_b.astype(np.float32))))
        max_f_diff = float(np.max(np.abs(f_a.astype(np.float32) - f_b.astype(np.float32))))
        max_p_diff = float(max(abs(a["p_yes"] - b["p_yes"]) for a, b in zip(r_a, r_b)))
        q1_pass = bool(max_v_diff <= 1e-4 and max_f_diff <= 1e-4 and max_p_diff <= 1e-5)
        print(
            f"[QUAL-Q1] {model_id}: quad0={q0_sec:.2f}s | max_v_diff={max_v_diff:.2e} max_p_diff={max_p_diff:.2e} pass={q1_pass}",
            flush=True,
        )
        assert q1_pass, f"Q1 determinism failed for {model_id}!"

        if smoke_only:
            return {
                "model_id": model_id,
                "smoke_only": True,
                "quad0_seconds": round(q0_sec, 2),
                "q1_max_visit_diff": max_v_diff,
                "q1_max_prob_diff": max_p_diff,
                "q1_passed": q1_pass,
            }

        # Incremental per-quad capture across all 44 quads (resume-safe!)
        part_dir = cap_dir / f"_partial_{model_id}"
        part_dir.mkdir(parents=True, exist_ok=True)
        all_recs: list[dict[str, Any]] = []
        all_vis: list[np.ndarray] = []
        all_fin: list[np.ndarray] = []

        t_run0 = time.perf_counter()
        for qi, q_item in enumerate(quads):
            qid = q_item["quad_id"]
            rp = part_dir / f"{qid}.json"
            npzp = part_dir / f"{qid}.npz"
            if rp.is_file() and npzp.is_file():
                q_recs = json.loads(rp.read_text(encoding="utf-8"))
                with np.load(npzp) as z:
                    q_vis = z["visits"]
                    q_fin = z["final"]
            elif qi == 0:
                q_recs, q_vis, q_fin = r_a, v_a, f_a
                rp.write_text(json.dumps(q_recs, sort_keys=True), encoding="utf-8")
                np.savez_compressed(npzp, visits=q_vis, final=q_fin)
            else:
                q_recs, q_vis, q_fin = _run_quad(q_item)
                rp.write_text(json.dumps(q_recs, sort_keys=True), encoding="utf-8")
                np.savez_compressed(npzp, visits=q_vis, final=q_fin)

            all_recs.extend(q_recs)
            all_vis.append(q_vis)
            all_fin.append(q_fin)
            if (qi + 1) % 4 == 0 or (qi + 1) == len(quads):
                el = time.perf_counter() - t_run0
                rss_c = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
                print(
                    f"  [{model_id}] {qi+1}/{len(quads)} quads ({len(all_recs)} probes) in {el:.1f}s "
                    f"({el/(qi+1):.2f}s/quad, RSS={rss_c:.0f} MiB)",
                    flush=True,
                )

        rec_out = cap_dir / f"suite1_{model_id}_records.jsonl"
        npz_out = cap_dir / f"suite1_{model_id}_activations.npz"
        rec_out.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in all_recs) + "\n",
            encoding="utf-8", newline="\n",
        )
        np.savez_compressed(
            npz_out,
            visits=np.concatenate(all_vis, axis=0),
            final=np.concatenate(all_fin, axis=0),
        )
        wall_s = time.perf_counter() - t_run0
        rss_end = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    finally:
        try:
            runner.close()
        except Exception:
            try:
                runner.store.close()
            except Exception:
                pass
        try:
            backend.close()
        except Exception:
            pass

    cust_post = checkpoint_custody_hashes(model_dir)
    assert cust_pre["combined_sha256"] == cust_post["combined_sha256"]
    return {
        "model_id": model_id,
        "d_model": d_model,
        "n_loops": n_loops,
        "n_quads": len(quads),
        "n_probes": len(all_recs),
        "yes_token_id": yes_id,
        "no_token_id": no_id,
        "load_seconds": round(load_s, 3),
        "collection_wall_seconds": round(wall_s, 3),
        "mean_seconds_per_quad": round(wall_s / len(quads), 3),
        "process_rss_mib": round(rss_end, 2),
        "discrete_gpu_vram_mib": 0.0,
        "q1_determinism": {
            "max_visit_diff": max_v_diff,
            "max_final_diff": max_f_diff,
            "max_prob_diff": max_p_diff,
            "passed": q1_pass,
        },
        "custody_combined_sha256_pre": cust_pre["combined_sha256"],
        "custody_combined_sha256_post": cust_post["combined_sha256"],
        "checkpoint_untouched_verified": True,
        "records_sha256": sha256_file(rec_out),
        "activations_npz_sha256": sha256_file(npz_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 1 read-only AMD XDNA2 NPU BLC-21 multi-arch collector for NK-GDL-02.")
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--blc21-repo", type=Path, required=True)
    ap.add_argument("--npu-deli-src", type=Path, required=True)
    ap.add_argument("--npu-models-dir", type=Path, required=True)
    ap.add_argument("--flm-dir", type=Path, required=True)
    ap.add_argument("--models", type=str, default="dory-1.0-4b,huginn-0125")
    ap.add_argument("--n-loops", type=int, default=4)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    work_dir = args.work_dir.resolve()
    cap_dir = work_dir / "captures"
    receipts_dir = study_dir / "receipts"
    cap_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    # Hard Phase-1 gate: verify Lean 4.35.0 & PREREGISTRATION.json are ALREADY locked!
    lean_rec = json.loads((receipts_dir / "lean_verification.json").read_text(encoding="utf-8"))
    prereg = json.loads((study_dir / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    assert lean_rec["exit_code"] == 0 and lean_rec["sorry_free_verified"] is True, "Lean Phase 1 must pass BEFORE model runs!"
    assert prereg["locked_before_model_runs"] is True, "PREREGISTRATION.json must be locked BEFORE model runs!"

    quads = _build_fresh_blc21_quads(args.blc21_repo, receipts_dir / "suite1_quad_manifest.json")
    print(f"[SUITE1-QUADS] Generated 44 fresh disjoint BLC-21 quads (176 plays, 352 probes/model, 0 sealed overlap)", flush=True)

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    summaries: dict[str, Any] = {}
    t_all = time.perf_counter()
    for mid in model_list:
        mdir = args.npu_models_dir.resolve() / f"{mid}-npu"
        summaries[mid] = _collect_one_model(
            mid, mdir, args.npu_deli_src, args.flm_dir, quads, cap_dir,
            n_loops=args.n_loops, smoke_only=args.smoke_only,
        )

    if args.smoke_only:
        print(f"[SMOKE-ONLY] All models passed Q1 determinism: {json.dumps(summaries, indent=2)}", flush=True)
        return

    custody = {
        "schema": "NK-GDL-02-SUITE1-NPU-CUSTODY/v1",
        "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase1_lean_verified_before_run": True,
        "phase1_lean_sha256": lean_rec["source_sha256"],
        "preregistration_sha256": sha256_file(study_dir / "PREREGISTRATION.json"),
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p, Dexy's NPU Runners)",
        "discrete_gpu_vram_mib": 0.0,
        "training_or_steering_performed": False,
        "sealed_reserves_untouched": True,
        "total_wall_seconds": round(time.perf_counter() - t_all, 3),
        "models": summaries,
    }
    (receipts_dir / "suite1_npu_collection_custody.json").write_text(
        json.dumps(custody, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[SUITE1-DONE] Both NPU models collected in {custody['total_wall_seconds']}s (0 MiB GPU VRAM)!", flush=True)


if __name__ == "__main__":
    main()
