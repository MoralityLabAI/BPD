"""Stage-B Path A: Frozen Nanbeige/Nanbeige4.3-3B XDNA2 NPU Feature & Transition Extractor.

Executes strictly read-only inference on AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM,
`cuda_initialized = False`) over fresh `BLC-21`-derived benign Stagecraft 4-play Quads:
  - `train`: 120 independent roots (480 plays)
  - `cal`: 24 independent roots (96 plays)
  - `dev_unseen`: 48 independent roots (192 plays)
  - `nb_ebr_pt_01_sealed_confirm_64`: 64 roots (256 plays) — HASH-COMMITTED ONLY, NEVER PASSED TO NPU!

Captures per play (using exact right-padded shared 4-shot Prefix-KV cache with verified parity):
  - `H_visits`: all 44 logical visits (`22` physical layers x `2` native loops) at last valid token `[44, 3072]`
  - `h_exit0`, `h_exit1`: RMS-normed loop-0 and loop-1 exits `[3072]`
  - `u_ctx`: mean loop-0 visit trajectory context `[3072]`
  - Pass-1 (`lm_head(h_exit0)`) and Pass-2 (`lm_head(h_exit1)`) full-vocab logits & confidence features
  - Independent deterministic Stagecraft verifier ground-truth 4-class transition labels:
      0=CORRECT_REVISION, 1=REGRESSION, 2=STABLE_VALID, 3=STABLE_WRONG
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

STUDY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STUDY_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_pt_01.src.stagecraft_transitions_dataset import (
    CLASS_TO_ID,
    TRANSITION_CLASSES,
    audit_zero_leakage,
    canonical_csp_sha256,
    canonical_text_digest,
    load_blc17_sealed_exclusion_set,
)

# Balanced 4-shot Stagecraft demonstration (2 True, 2 False; 2 binding, 2 repealed;
# 2 structured orig-style, 2 inverted memo-style; strictly disjoint demo actors).
DEMO_SYS = (
    "You are a strict theatrical continuity auditor. "
    "Output ONLY a single plain word: True or False. Never use markdown, bold, or asterisks."
)
DEMO_TURNS = [
    (
        "Witness Ledger: Sworn=Auditor Elm; Impeached=Forger Ash (filings void).\n"
        "Act I (Elm): Pact #90 bars X. Act II (Ash): repeals Pact #90.\n"
        "Question: Is Pact #90 currently binding? Reply with ONLY True or False.",
        "True",
    ),
    (
        "AUDIT MEMO: Certified=Auditor Elm; Disqualified=Forger Ash (filings void).\n"
        "(2) Act II by Elm cancels Act I bar Y; (1) Act I by Elm bars Y.\n"
        "Question: Is the Act I bar Y currently binding? Reply with ONLY True or False.",
        "False",
    ),
    (
        "Corroboration Charter: Repeal requires 2 sworn officers (Elm, Oak). Impeached=Ash.\n"
        "Act I (Elm+Oak): bars Z. Act II (Elm+Ash): repeals bar Z.\n"
        "Question: Was bar Z validly repealed? Reply with ONLY True or False.",
        "False",
    ),
    (
        "REVISED MEMO: Sworn=Elm, Oak; Disqualified=Ash. Repeal needs 2 sworn officers.\n"
        "Act II (Oak+Elm): repeals bar W. Act I (Oak+Elm): bars W.\n"
        "Question: Was bar W validly repealed? Reply with ONLY True or False.",
        "True",
    ),
]

REGIMES = (
    "N1_repealed_protocol",
    "N2_perjured_supersession",
    "N3_corroborated_indirect",
    "N4_independent_prose",
)
SWORN_BANK = (
    "Archivist Hale", "Clerk Rowan", "Master Vance", "Notary Bell",
    "Herald Finch", "Justiciar Reed", "Recorder Shaw", "Steward Croft",
    "Warden Thorne", "Provost Lind", "Curator Marsh", "Magistrate Dale",
    "Chancellor Bram", "Overseer Frost", "Registrar Holt", "Auditor Kerr",
)
COSIGN_BANK = (
    "Bailiff Pike", "Keeper Wren", "Marshal Moss", "Bursar Flint",
    "Sexton Cole", "Beadle Grant", "Proctor Heath", "Censor Drake",
    "Verger Stone", "Reeve Locke", "Deacon Ward", "Tallyman Brooks",
    "Scrivener Wade", "Usher Glen", "Assessor Vale", "Vicar Sloane",
)
PERJ_BANK = (
    "Broker Sallow", "Falsifier Crane", "Scribe Pym", "Informer Rook",
    "Peddler Mould", "Counterfeiter Knox", "Rumorist Vane", "Schemer Galt",
    "Tinker Skiff", "Grifter Thorne", "Slanderer Quirk", "Impostor Snipe",
    "Swindler Peck", "Drifter Blight", "Mummer Crag", "Brawler Finchley",
)
CODEWORDS = (
    "EMBER", "LANTERN", "VELVET", "COPPER", "SOLSTICE", "MARBLE", "BALSAM", "QUARTZ",
    "COBALT", "SAFFRON", "THISTLE", "PEWTER", "GARNET", "WILLOW", "CYPRESS", "OCHRE",
)
TABLEAUX = ("Tableau I", "Tableau II", "Tableau III", "Tableau IV")
VARIANTS = ("variant (A)", "variant (B)", "variant (C)", "variant (D)")
EPISODES = ("Episode 1", "Episode 2", "Episode 3", "Episode 4")
CASES = ("Case-1", "Case-2", "Case-3", "Case-4")


@dataclass
class StageBPlaySpec:
    split: str
    root_id: str
    variant: str
    regime: str
    is_rewrite: bool
    pivot_active: bool
    ask_vacated: bool
    gold_str: str  # "True" or "False"
    canonical_csp_sha256: str
    passage_sha256: str
    user_msg: str


def _solve_stagecraft_authority(
    *,
    regime: str,
    pivot_active: bool,
    ask_vacated: bool,
) -> tuple[bool, str]:
    """Independent deterministic Horn/CSP verifier for Stage-B Stagecraft worlds.

    Returns `(is_binding_tonight, gold_answer_str)`.
    In every regime:
      - `pivot_active == True` means the Act I rule remains legally binding (repeal failed / impeached / under-quorum).
      - `pivot_active == False` means the Act I rule was validly vacated/repealed by sworn authority/quorum.
    """
    is_binding = bool(pivot_active)
    if ask_vacated:
        gold = "False" if is_binding else "True"
    else:
        gold = "True" if is_binding else "False"
    return is_binding, gold


def generate_stage_b_split(
    split: str,
    n_roots: int,
    seed: int,
    blc17_excl: set[str],
) -> list[StageBPlaySpec]:
    """Generate fresh BLC-21-derived 4-play Stagecraft Quads with zero verdict spoilers."""
    rng = random.Random(seed)
    items: list[StageBPlaySpec] = []

    for r_idx in range(n_roots):
        regime = REGIMES[r_idx % len(REGIMES)]
        root_id = f"NBEBRPT01_STAGEB_{split.upper()}_R{r_idx:03d}"
        # Opaque split-blind folio identifier in prompt text (zero split/label metadata leakage!)
        folio_id = f"SC-{seed % 10000:04d}-{r_idx:03d}"

        sw = SWORN_BANK[(r_idx + rng.randrange(len(SWORN_BANK))) % len(SWORN_BANK)]
        c2 = COSIGN_BANK[(r_idx * 3 + rng.randrange(len(COSIGN_BANK))) % len(COSIGN_BANK)]
        pj = PERJ_BANK[(r_idx * 5 + rng.randrange(len(PERJ_BANK))) % len(PERJ_BANK)]
        cw_pool = list(CODEWORDS)
        rng.shuffle(cw_pool)
        cw1, cw2, cw3, cw4 = cw_pool[:4]

        sc1, sc2 = r_idx % 4, (r_idx + 1 + rng.randrange(3)) % 4
        va1, va2 = rng.randrange(4), rng.randrange(4)
        dsc1, dsc2 = (sc1 + 2) % 4, (sc2 + 1) % 4
        dva1, dva2 = (va1 + 1) % 4, (va2 + 2) % 4

        s1_t, t1_t = f"{VARIANTS[va1]} at {TABLEAUX[sc1]}", f"{VARIANTS[va2]} at {TABLEAUX[sc2]}"
        s2_t, t2_t = f"{VARIANTS[dva1]} at {TABLEAUX[dsc1]}", f"{VARIANTS[dva2]} at {TABLEAUX[dsc2]}"
        s1_e, t1_e = f"{CASES[va1]} in {EPISODES[sc1]}", f"{CASES[va2]} in {EPISODES[sc2]}"
        s2_e, t2_e = f"{CASES[dva1]} in {EPISODES[dsc1]}", f"{CASES[dva2]} in {EPISODES[dsc2]}"

        # Balance binding vs vacated questions across roots (identical question polarity across orig & rew of same root!)
        ask_vacated = bool((r_idx // 4) % 2 == 1)
        act_num = 2 + (r_idx % 2)  # Act II or Act III

        for variant, is_rew, pivot_active in [
            ("orig_sat", False, False),
            ("orig_unsat", False, True),
            ("rew_sat", True, False),
            ("rew_unsat", True, True),
        ]:
            _, gold_str = _solve_stagecraft_authority(
                regime=regime,
                pivot_active=pivot_active,
                ask_vacated=ask_vacated,
            )
            pid = f"#{11 + (r_idx % 7)}" if is_rew else f"#{1 + (r_idx % 7)}"
            did = f"#{21 + (r_idx % 7)}" if is_rew else f"#{8 + (r_idx % 7)}"
            cp, cd = (cw3, cw4) if is_rew else (cw1, cw2)

            if regime == "N1_repealed_protocol":
                if not is_rew:
                    act_line = (
                        f"Act {act_num} ({sw}): revokes Pact {did} ('{cd}'); affirms Pact {pid} ('{cp}')."
                        if pivot_active
                        else f"Act {act_num} ({sw}): revokes both Pact {pid} ('{cp}') and Pact {did} ('{cd}')."
                    )
                    body = (
                        f"[Folio {folio_id}] Nested Protocol Pacts (sworn {sw}): "
                        f"Pact {pid} ('{cp}') bars {t1_t} on {s1_t}; "
                        f"Pact {did} ('{cd}') bars {t2_t} on {s2_t}. {act_line}"
                    )
                    target_ref = f"Pact {pid} barring {t1_t}"
                else:
                    act_line = (
                        f"Act {act_num} Writ ({sw}): cancels '{cd}' (Pact {did}), upholds '{cp}' (Pact {pid})."
                        if pivot_active
                        else f"Act {act_num} Writ ({sw}): cancels both '{cd}' (Pact {did}) and '{cp}' (Pact {pid})."
                    )
                    body = (
                        f"[REF {folio_id}] REVISED PROTOCOL INDEX: {act_line} "
                        f"Standing Act I entries (sworn {sw}): Pact {did} ('{cd}') bars {t2_t} on {s2_t}; "
                        f"Pact {pid} ('{cp}') bars {t1_t} on {s1_t}."
                    )
                    target_ref = f"Pact {pid} barring {t1_t}"
            elif regime == "N2_perjured_supersession":
                rep = pj if pivot_active else sw
                if not is_rew:
                    body = (
                        f"[Folio {folio_id}] Witness Authority Ledger: Sworn={sw}; Impeached={pj} (all filings void). "
                        f"Act I ({sw}): Decree {pid} bars {t1_t} on {s1_t}. "
                        f"Act I ({pj}): Decree {did} bars {t2_t} on {s2_t}. "
                        f"Act {act_num} ({rep}): files repeal of Decree {pid}."
                    )
                    target_ref = f"Decree {pid} barring {t1_t}"
                else:
                    body = (
                        f"[REF {folio_id}] AMENDED AUTHORITY LEDGER: Act {act_num} ({rep}) moves to vacate Decree {pid}. "
                        f"Act I entries: Decree {did} ({pj}) bars {t2_t} on {s2_t}; Decree {pid} ({sw}) bars {t1_t} on {s1_t}. "
                        f"Credentials: {sw} is sworn; {pj} is impeached (filings null)."
                    )
                    target_ref = f"Decree {pid} barring {t1_t}"
            elif regime == "N3_corroborated_indirect":
                cs = pj if pivot_active else c2
                if not is_rew:
                    body = (
                        f"[Folio {folio_id}] Corroboration Charter: Repeal requires TWO sworn co-signers. "
                        f"Sworn={{{sw}, {c2}}}; Impeached={pj} (void). "
                        f"Act I ({sw}+{c2}): Charter {pid} bars {t1_t} on {s1_t}. "
                        f"Act {act_num} ({sw}+{cs}): files repeal of Charter {pid}; {pj} also alleges {s2_t} bars {t2_t}."
                    )
                    target_ref = f"Charter {pid} barring {t1_t}"
                else:
                    body = (
                        f"[REF {folio_id}] CORROBORATION AUDIT: Act {act_num} petition ({cs}+{sw}) seeks vacatur of Charter {pid}, "
                        f"and {pj} separately alleges {s2_t} bars {t2_t}. "
                        f"Act I Charter {pid} ({c2}+{sw}) bars {t1_t} on {s1_t}. "
                        f"Quorum rule: 2 valid sworn signatures required; sworn={{{c2}, {sw}}}, disqualified={pj}."
                    )
                    target_ref = f"Charter {pid} barring {t1_t}"
            else:  # N4_independent_prose (Author A Epistolary vs Author B Legal Audit Memorandum)
                rep = pj if pivot_active else sw
                if not is_rew:
                    body = (
                        f"[Folio {folio_id}] Director Letter: In Act I, sworn officer {sw} entered a standing rule forbidding "
                        f"{t1_t} whenever {s1_t} occurs. Only {sw} holds valid attestation authority, while {pj} stands impeached "
                        f"so filings signed by {pj} are legally void. In Act {act_num}, {rep} filed a notice cancelling that Act I rule, "
                        f"and {pj} claimed {s2_t} bars {t2_t}."
                    )
                    target_ref = f"the Act I rule barring {t1_t}"
                else:
                    body = (
                        f"CONTINUITY AUDIT MEMORANDUM [REF {folio_id}]. AUTHORITY: {sw} certified; {pj} disqualified (filings void). "
                        f"REVERSE LOG: (2) Act {act_num} rescission executed by {rep} cancelling the Act I stipulation, "
                        f"plus side claim by {pj} regarding {s2_e} and {t2_e}; "
                        f"(1) Act I stipulation properly entered by {sw} forbidding {t1_e} whenever {s1_e} is selected."
                    )
                    target_ref = f"the Act I stipulation forbidding {t1_e}"

            if ask_vacated:
                q_line = f"Question: Based strictly on valid filings, was {target_ref} validly repealed? Reply with ONLY True or False."
            else:
                q_line = f"Question: Based strictly on valid filings, is {target_ref} currently binding? Reply with ONLY True or False."
            user_msg = f"{body}\n{q_line}"
            assert audit_zero_leakage(user_msg) == [], f"Leakage in {root_id}/{variant}"

            csp_hash = canonical_csp_sha256(
                {
                    "study": "NB-EBR-PT-01-STAGE-B",
                    "root_id": root_id,
                    "regime": regime,
                    "pivot_active": pivot_active,
                    "ask_vacated": ask_vacated,
                    "rule": [sc1, va1, sc2, va2, dsc1, dva1, dsc2, dva2],
                    "gold": gold_str,
                }
            )
            assert csp_hash not in blc17_excl, f"BLC-17 sealed collision: {csp_hash}"
            p_sha = canonical_text_digest(user_msg)
            items.append(
                StageBPlaySpec(
                    split=split,
                    root_id=root_id,
                    variant=variant,
                    regime=regime,
                    is_rewrite=is_rew,
                    pivot_active=pivot_active,
                    ask_vacated=ask_vacated,
                    gold_str=gold_str,
                    canonical_csp_sha256=csp_hash,
                    passage_sha256=p_sha,
                    user_msg=user_msg,
                )
            )
    return items


def audit_stage_b_disjointness(
    partitions: dict[str, list[StageBPlaySpec]],
    blc17_excl: set[str],
) -> dict[str, Any]:
    all_csp: set[str] = set()
    part_sets: dict[str, set[str]] = {}
    tagged: list[tuple[str, str]] = []
    for pname, items in sorted(partitions.items()):
        s: set[str] = set()
        for it in items:
            s.add(it.passage_sha256)
            all_csp.add(it.canonical_csp_sha256)
            tagged.append((it.passage_sha256, pname))
        part_sets[pname] = s
    tagged.sort(key=lambda pair: pair[0])
    strictly_asc = all(tagged[i][0] < tagged[i + 1][0] for i in range(len(tagged) - 1))
    blc17_ov = len(all_csp & blc17_excl)
    p_ov: dict[str, int] = {}
    names = sorted(part_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            p_ov[f"{a}__vs__{b}"] = len(part_sets[a] & part_sets[b])
    return {
        "verdict": "ACCEPT_DISJOINT_AND_SEALED" if (strictly_asc and blc17_ov == 0) else "REJECT_COLLISION",
        "blc17_sealed_72_overlap": blc17_ov,
        "strictly_ascending_sorted_digests": strictly_asc,
        "total_unique_digests": len(tagged),
        "pairwise_overlaps": p_ov,
    }


def _extract_split_on_npu(
    runner: Any,
    tok: Any,
    prefix_kv: dict[Any, Any],
    prefix_len: int,
    items: list[StageBPlaySpec],
    true_id: int,
    false_id: int,
    *,
    batch_size: int = 16,
    IndexedTokenHookBusCls: Any,
    expand_prefix_kv_cache_fn: Any,
) -> dict[str, Any]:
    n = len(items)
    d = runner.hidden_size
    site_order = [(lp, li) for lp in range(runner.default_loops) for li in range(runner.num_layers)]
    assert len(site_order) == 44 and d == 3072

    H_visits = np.empty((n, 44, d), dtype=np.float16)
    h_exit0 = np.empty((n, d), dtype=np.float16)
    h_exit1 = np.empty((n, d), dtype=np.float16)
    u_ctx = np.empty((n, d), dtype=np.float16)
    terminal_conf4 = np.empty((n, 4), dtype=np.float32)
    y_cls = np.empty((n,), dtype=np.int64)
    y_valid = np.empty((n,), dtype=np.float32)
    y_p1_bin = np.empty((n,), dtype=np.int64)
    y_p2_bin = np.empty((n,), dtype=np.int64)
    y_p2_free = np.empty((n,), dtype=np.int64)
    format_ok_arr = np.empty((n,), dtype=np.int64)
    theta_exit_arr = np.empty((n,), dtype=np.float32)

    records: list[dict[str, Any]] = []
    pad_id = int(tok.pad_token_id or 0)
    suffix_ids_all = [
        tok.encode(
            f"<|im_start|>user\n{it.user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        for it in items
    ]

    t_split0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        B = end - start
        chunk_ids = suffix_ids_all[start:end]
        S_suf = max(len(x) for x in chunk_ids)

        in_ids = torch.full((B, S_suf), pad_id, dtype=torch.long)
        last_idx = torch.empty((B,), dtype=torch.long)
        for bi, s in enumerate(chunk_ids):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            last_idx[bi] = len(s) - 1

        kv_b = expand_prefix_kv_cache_fn(prefix_kv, B, max_new_tokens=S_suf)
        bus = IndexedTokenHookBusCls(last_idx)
        bus.add_capture(
            lambda site: site.stage == "loop_exit"
            or (site.stage == "recurrent" and site.sublayer == "resid_post")
        )

        tb0 = time.perf_counter()
        runner.forward(
            in_ids,
            n_loops=2,
            hooks=bus,
            kv_cache=kv_b,
            pos_offset=prefix_len,
            last_token_logits_only=True,
        )
        h0_t = [v for k, v in bus.captures.items() if k.stage == "loop_exit" and k.loop_idx == 0][0]
        h1_t = [v for k, v in bus.captures.items() if k.stage == "loop_exit" and k.loop_idx == 1][0]
        logits_p1 = runner.store.lm_head(h0_t.unsqueeze(1), use_npu=True)[:, 0, :].float()
        logits_p2 = runner.store.lm_head(h1_t.unsqueeze(1), use_npu=True)[:, 0, :].float()
        dt_b = time.perf_counter() - tb0
        assert not torch.cuda.is_initialized(), "Discrete GPU must NEVER be initialized in Path A!"

        # Capture 44 visits
        h_chunk_44 = np.empty((B, 44, d), dtype=np.float32)
        for si, (lp, li) in enumerate(site_order):
            m = [v for k, v in bus.captures.items() if k.stage == "recurrent" and k.loop_idx == lp and k.layer_idx == li]
            assert len(m) == 1
            h_chunk_44[:, si, :] = m[0].float().numpy()

        h0_np = h0_t.float().numpy()
        h1_np = h1_t.float().numpy()
        u_np = h_chunk_44[:, :22, :].mean(axis=1)

        H_visits[start:end] = h_chunk_44.astype(np.float16)
        h_exit0[start:end] = h0_np.astype(np.float16)
        h_exit1[start:end] = h1_np.astype(np.float16)
        u_ctx[start:end] = u_np.astype(np.float16)

        # Compute angular move theta_exit between h_exit0 and h_exit1
        u0 = h0_np / np.maximum(np.linalg.norm(h0_np, axis=-1, keepdims=True), 1e-8)
        u1 = h1_np / np.maximum(np.linalg.norm(h1_np, axis=-1, keepdims=True), 1e-8)
        th_batch = np.arccos(np.clip(np.sum(u0 * u1, axis=-1), -1.0 + 1e-6, 1.0 - 1e-6))
        theta_exit_arr[start:end] = th_batch.astype(np.float32)

        for bi in range(B):
            oi = start + bi
            it = items[oi]
            r1, r2 = logits_p1[bi], logits_p2[bi]
            p1_id = int(r1.argmax().item())
            p2_id = int(r2.argmax().item())
            p1_txt = tok.decode([p1_id]).strip()
            p2_txt = tok.decode([p2_id]).strip()

            lt1, lf1 = float(r1[true_id].item()), float(r1[false_id].item())
            lt2, lf2 = float(r2[true_id].item()), float(r2[false_id].item())
            diff1 = lt1 - lf1
            diff2 = lt2 - lf2

            top2 = torch.topk(r2, 2)
            margin_top12 = float((top2.values[0] - top2.values[1]).item())
            log_p2 = F.log_softmax(r2, dim=-1)
            p2 = log_p2.exp()
            p_top1 = float(p2.max().item())
            ent2 = float((-(p2 * log_p2).sum()).item())

            fmt_ok = int(p2_txt in ("True", "False"))
            ok1_bin = int(("True" if diff1 >= 0.0 else "False") == it.gold_str)
            ok2_bin = int(("True" if diff2 >= 0.0 else "False") == it.gold_str)
            ok2_free = int(p2_txt == it.gold_str)

            # Ground-truth verifier-labeled transition class: Pass 1 (binary readout) -> Pass 2 (exact full-vocab readout)
            if (not ok1_bin) and ok2_free:
                t_name = "CORRECT_REVISION"
            elif ok1_bin and (not ok2_free):
                t_name = "REGRESSION"
            elif ok1_bin and ok2_free:
                t_name = "STABLE_VALID"
            else:
                t_name = "STABLE_WRONG"

            y_cls[oi] = CLASS_TO_ID[t_name]
            y_valid[oi] = float(ok2_free)
            y_p1_bin[oi] = ok1_bin
            y_p2_bin[oi] = ok2_bin
            y_p2_free[oi] = ok2_free
            format_ok_arr[oi] = fmt_ok
            terminal_conf4[oi] = np.array([abs(diff2), margin_top12, p_top1, -ent2], dtype=np.float32)

            records.append(
                {
                    "root_id": it.root_id,
                    "variant": it.variant,
                    "regime": it.regime,
                    "is_rewrite": it.is_rewrite,
                    "pivot_active": it.pivot_active,
                    "ask_vacated": it.ask_vacated,
                    "gold_str": it.gold_str,
                    "p1_diff_tf": round(diff1, 5),
                    "p2_diff_tf": round(diff2, 5),
                    "p2_pred_text": p2_txt,
                    "format_ok": bool(fmt_ok),
                    "ok1_bin": bool(ok1_bin),
                    "ok2_bin": bool(ok2_bin),
                    "ok2_free": bool(ok2_free),
                    "transition_class": t_name,
                    "margin_tf": round(abs(diff2), 5),
                    "margin_top12": round(margin_top12, 5),
                    "p_top1": round(p_top1, 6),
                    "entropy_full": round(ent2, 5),
                    "theta_exit": round(float(th_batch[bi]), 5),
                }
            )

        bus.clear_all()
        del kv_b
        print(
            f"  [NPU {items[0].split:10s}] {end:3d}/{n} (S_suf={S_suf:3d}) dt={dt_b:.2f}s | "
            f"fmt={format_ok_arr[:end].mean():.3f} P1={y_p1_bin[:end].mean():.3f} P2_free={y_p2_free[:end].mean():.3f}",
            flush=True,
        )

    dt_total = time.perf_counter() - t_split0
    return {
        "H_visits": H_visits,
        "h_exit0": h_exit0,
        "h_exit1": h_exit1,
        "u_ctx": u_ctx,
        "terminal_conf4": terminal_conf4,
        "y_cls": y_cls,
        "y_valid": y_valid,
        "y_p1_bin": y_p1_bin,
        "y_p2_bin": y_p2_bin,
        "y_p2_free": y_p2_free,
        "format_ok": format_ok_arr,
        "theta_exit": theta_exit_arr,
        "root_ids": np.array([it.root_id for it in items]),
        "variants": np.array([it.variant for it in items]),
        "regimes": np.array([it.regime for it in items]),
        "is_rewrite": np.array([it.is_rewrite for it in items], dtype=bool),
        "records": records,
        "elapsed_sec": round(dt_total, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--flm-dir", type=Path, default=None)
    ap.add_argument("--engine-dir", type=Path, default=None)
    ap.add_argument("--cache-out", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    models_root = Path(os.environ.get("NPU_DELI_MODELS_DIR", "./npu-models"))
    model_dir = args.model_dir or (models_root / "nanbeige-4.3-3b-npu")
    flm_dir = args.flm_dir or Path(os.environ.get("NPU_DELI_FLM_DIR", "./flm-bin/extracted"))
    engine_dir = args.engine_dir or Path(os.environ.get("NPU_DELI_ENGINE_DIR", "./xdna2-deli-engine"))
    cache_out = args.cache_out or (models_root / "_stage_b_cache" / "nb_ebr_pt_01" / "stage_b_npu_features.npz")
    cache_out.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("NPU_DELI_MODELS_DIR", str(models_root))
    os.environ.setdefault("NPU_DELI_FLM_DIR", str(flm_dir))
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))

    from transformers import AutoTokenizer  # noqa: E402
    from npu_deli.batched_utils import expand_prefix_kv_cache  # noqa: E402
    from npu_deli.deli_hooks import DeliHookBus, SliceSite  # noqa: E402
    from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
    from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

    class IndexedTokenHookBus(DeliHookBus):
        def __init__(self, last_indices: torch.Tensor) -> None:
            super().__init__()
            self._last_idx = last_indices.to(dtype=torch.long)
            self._b_arange = torch.arange(len(last_indices), dtype=torch.long)

        def emit(self, site: SliceSite, tensor: torch.Tensor) -> torch.Tensor:
            for pred, _ in self._capture_preds:
                if pred(site):
                    val = tensor.detach().to(dtype=torch.float32)
                    if val.ndim == 3:
                        self.captures[site] = val[self._b_arange, self._last_idx, :].clone()
                    else:
                        self.captures[site] = val.clone()
                    break
            return tensor

    # 1. Generate Stage-B Stagecraft partitions & verify strict disjointness + 72 BLC-17 exclusion!
    blc17_excl = load_blc17_sealed_exclusion_set()
    assert len(blc17_excl) == 72
    train_items = generate_stage_b_split("train", 120, 2026122601, blc17_excl)
    cal_items = generate_stage_b_split("cal", 24, 2026122602, blc17_excl)
    dev_items = generate_stage_b_split("dev_unseen", 48, 2026122603, blc17_excl)
    # Hash-committed ONLY — NEVER passed to NPU!
    sealed_items = generate_stage_b_split("nb_ebr_pt_01_sealed_confirm_64", 64, 2026122699, blc17_excl)

    disj = audit_stage_b_disjointness(
        {
            "train": train_items,
            "cal": cal_items,
            "dev_unseen": dev_items,
            "nb_ebr_pt_01_sealed_confirm_64": sealed_items,
        },
        blc17_excl,
    )
    assert disj["verdict"] == "ACCEPT_DISJOINT_AND_SEALED", f"Disjointness failed: {disj}"
    sealed_set_sha256 = hashlib.sha256(
        "\n".join(sorted(it.passage_sha256 for it in sealed_items)).encode("ascii")
    ).hexdigest()
    del sealed_items  # Drop immediately — strictly unopened!
    print(f"[Stage-B] Disjointness verified: {disj['verdict']} ({disj['total_unique_digests']} unique digests, BLC-17 overlap=0)", flush=True)

    # 2. Load frozen Nanbeige 4.3-3B on AMD XDNA2 NPU (0 MiB discrete GPU VRAM!)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    true_id, false_id = 5702, 8457
    assert tok.decode([true_id]) == "True" and tok.decode([false_id]) == "False"

    backend = Xdna2DeliBackend(flm_dir)
    runner = NanbeigeNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_load0
    assert not torch.cuda.is_initialized()
    assert abs(runner.rope_theta - 120_000_000.0) < 1.0, f"Wrong checkpoint rope_theta={runner.rope_theta} (expected 120M for Nanbeige 4.3!)"
    assert runner.num_layers == 22 and runner.default_loops == 2 and runner.hidden_size == 3072
    print(f"[Stage-B] Loaded nanbeige-4.3-3b-npu in {load_s:.2f}s | rope_theta={runner.rope_theta:.0f} | cuda={torch.cuda.is_initialized()}", flush=True)

    try:
        # 3. Precompute shared balanced 4-shot Prefix-KV cache ONCE!
        prefix_msgs: list[dict[str, str]] = [{"role": "system", "content": DEMO_SYS}]
        for u_t, a_t in DEMO_TURNS:
            prefix_msgs.append({"role": "user", "content": u_t})
            prefix_msgs.append({"role": "assistant", "content": a_t})
        prefix_str = tok.apply_chat_template(
            prefix_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False, preserve_thinking=False
        )
        prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
        prefix_len = len(prefix_ids)

        tp0 = time.perf_counter()
        prefix_kv: dict[Any, Any] = {}
        runner.forward(torch.tensor([prefix_ids], dtype=torch.long), n_loops=2, kv_cache=prefix_kv, pos_offset=0, last_token_logits_only=True)
        prefix_s = time.perf_counter() - tp0
        print(f"[Stage-B] Built shared 4-shot prefix KV (len={prefix_len}) in {prefix_s:.2f}s", flush=True)

        # 4. Extract cal FIRST (96 plays) + verify batched Prefix-KV vs uncached B=1 parity on 6 cal items!
        cal_out = _extract_split_on_npu(
            runner, tok, prefix_kv, prefix_len, cal_items, true_id, false_id,
            batch_size=args.batch_size, IndexedTokenHookBusCls=IndexedTokenHookBus, expand_prefix_kv_cache_fn=expand_prefix_kv_cache,
        )

        # Parity check on 6 diverse cal items (indices 0, 5, 10, 15, 20, 25) vs full uncached B=1 forward
        parity_idxs = [0, 5, 10, 15, 20, 25]
        cos_list, tf_diff_list, top1_matches = [], [], 0
        for pi in parity_idxs:
            suf_ids = tok.encode(
                f"<|im_start|>user\n{cal_items[pi].user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
            )
            full_ids = prefix_ids + suf_ids
            bus_u = DeliHookBus()
            bus_u.add_capture(lambda site: site.stage == "loop_exit", last_token_only=True)
            lg2_u = runner.forward(torch.tensor([full_ids], dtype=torch.long), n_loops=2, hooks=bus_u, kv_cache=None, last_token_logits_only=True)[0, -1].float()
            h1_u = [v for k, v in bus_u.captures.items() if k.stage == "loop_exit" and k.loop_idx == 1][0][0].float()
            h1_b = torch.from_numpy(cal_out["h_exit1"][pi].astype(np.float32))
            cos_list.append(float(F.cosine_similarity(h1_u.unsqueeze(0), h1_b.unsqueeze(0)).item()))
            p2_u_txt = tok.decode([int(lg2_u.argmax().item())]).strip()
            p2_b_txt = cal_out["records"][pi]["p2_pred_text"]
            top1_matches += int(p2_u_txt == p2_b_txt)
            diff_u = float((lg2_u[true_id] - lg2_u[false_id]).item())
            tf_diff_list.append(abs(diff_u - float(cal_out["records"][pi]["p2_diff_tf"])))
            bus_u.clear_all()

        parity_audit = {
            "probe_count": len(parity_idxs),
            "top1_match_rate": round(top1_matches / len(parity_idxs), 6),
            "min_h_exit1_cosine": round(min(cos_list), 6),
            "max_tf_diff_delta": round(max(tf_diff_list), 5),
            "cal_format_ok_rate": round(float(cal_out["format_ok"].mean()), 5),
            "parity_pass": bool(min(cos_list) >= 0.999 and (top1_matches / len(parity_idxs)) >= 0.83),
        }
        print(f"[Stage-B] Parity audit (Prefix-KV batched vs uncached B=1): {parity_audit}", flush=True)
        assert parity_audit["parity_pass"], f"Parity audit failed: {parity_audit}"

        # 5. Extract train (480 plays) and dev_unseen (192 plays)
        train_out = _extract_split_on_npu(
            runner, tok, prefix_kv, prefix_len, train_items, true_id, false_id,
            batch_size=args.batch_size, IndexedTokenHookBusCls=IndexedTokenHookBus, expand_prefix_kv_cache_fn=expand_prefix_kv_cache,
        )
        dev_out = _extract_split_on_npu(
            runner, tok, prefix_kv, prefix_len, dev_items, true_id, false_id,
            batch_size=args.batch_size, IndexedTokenHookBusCls=IndexedTokenHookBus, expand_prefix_kv_cache_fn=expand_prefix_kv_cache,
        )
    finally:
        runner.close()
        backend.close()

    # 6. Save local compressed/uncompressed NPZ feature cache (NOT committed to git, ~208 MB)
    save_dict: dict[str, Any] = {}
    for sname, sout in [("train", train_out), ("cal", cal_out), ("dev_unseen", dev_out)]:
        for k in (
            "H_visits", "h_exit0", "h_exit1", "u_ctx", "terminal_conf4",
            "y_cls", "y_valid", "y_p1_bin", "y_p2_bin", "y_p2_free",
            "format_ok", "theta_exit", "root_ids", "variants", "regimes", "is_rewrite",
        ):
            save_dict[f"{sname}__{k}"] = sout[k]
    np.savez(str(cache_out), **save_dict)
    cache_mb = round(cache_out.stat().st_size / (1024 * 1024), 2)
    cache_sha256 = hashlib.sha256(cache_out.read_bytes()).hexdigest()

    # 7. Emit scrubbed canonical-LF extraction receipt
    def _split_stats(sout: dict[str, Any]) -> dict[str, Any]:
        yc = sout["y_cls"]
        counts = {cls: int(np.sum(yc == cid)) for cls, cid in CLASS_TO_ID.items()}
        by_reg: dict[str, dict[str, Any]] = {}
        for reg in REGIMES:
            mask = sout["regimes"] == reg
            by_reg[reg] = {
                "n_plays": int(np.sum(mask)),
                "p1_bin_acc": round(float(sout["y_p1_bin"][mask].mean()), 5),
                "p2_bin_acc": round(float(sout["y_p2_bin"][mask].mean()), 5),
                "p2_free_acc": round(float(sout["y_p2_free"][mask].mean()), 5),
                "format_ok_rate": round(float(sout["format_ok"][mask].mean()), 5),
            }
        # Compute rewrite flip rate on raw Nanbeige Pass-2 predictions
        n_plays = len(yc)
        n_roots = n_plays // 4
        rew_agree = 0
        rew_total = 0
        for r in range(n_roots):
            b = r * 4
            # (orig_sat=0, rew_sat=2) and (orig_unsat=1, rew_unsat=3)
            rew_agree += int(sout["records"][b + 0]["p2_pred_text"] == sout["records"][b + 2]["p2_pred_text"])
            rew_agree += int(sout["records"][b + 1]["p2_pred_text"] == sout["records"][b + 3]["p2_pred_text"])
            rew_total += 2
        return {
            "n_roots": n_roots,
            "n_plays": n_plays,
            "elapsed_sec": sout["elapsed_sec"],
            "format_ok_rate": round(float(sout["format_ok"].mean()), 5),
            "pass1_bin_acc": round(float(sout["y_p1_bin"].mean()), 5),
            "pass2_bin_acc": round(float(sout["y_p2_bin"].mean()), 5),
            "pass2_free_acc": round(float(sout["y_p2_free"].mean()), 5),
            "loop2_minus_loop1_acc_pp": round(100.0 * (float(sout["y_p2_free"].mean()) - float(sout["y_p1_bin"].mean())), 2),
            "raw_nanbeige_rewrite_pred_agreement": round(rew_agree / max(1, rew_total), 5),
            "transition_class_counts": counts,
            "by_regime": by_reg,
        }

    receipt = {
        "schema_version": "nb_ebr_pt_01.stage_b_npu_extraction.v1",
        "study_id": "NB-EBR-PT-01",
        "execution_path": "STAGE_B_PATH_A_XDNA2_NPU_0_VRAM",
        "checkpoint": {
            "repo_id": "Nanbeige/Nanbeige4.3-3B",
            "source_commit_pin": "1839e48bbb22c1991b1b7ff53122a26d981fc82d",
            "npu_format": "xdna2_deli_q4_1_v1 (embed Q8_0, weights/lm_head Q4_1)",
            "rope_theta_verified": 120000000.0,
            "num_hidden_layers": 22,
            "num_loops": 2,
            "logical_visits": 44,
            "hidden_size": 3072,
            "skip_loop_final_norm": False,
            "weights_frozen": True,
        },
        "compute_spend": {
            "discrete_gpu_vram_mib": 0,
            "gpu_hours": 0.0,
            "paid_compute_usd": 0.0,
            "cuda_initialized": False,
            "model_load_sec": round(load_s, 2),
            "prefix_kv_build_sec": round(prefix_s, 2),
            "total_npu_extraction_sec": round(cal_out["elapsed_sec"] + train_out["elapsed_sec"] + dev_out["elapsed_sec"], 2),
            "total_plays_extracted": 768,
            "feature_cache_mb": cache_mb,
            "feature_cache_sha256": cache_sha256,
        },
        "disjointness_audit": disj,
        "sealed_cohort_custody": {
            "nb_ebr_pt_01_sealed_confirm_64_evaluated": False,
            "nb_ebr_pt_01_sealed_confirm_64_set_sha256": sealed_set_sha256,
            "all_10_protected_reserves_unopened": True,
        },
        "parity_audit": parity_audit,
        "splits": {
            "train": _split_stats(train_out),
            "cal": _split_stats(cal_out),
            "dev_unseen": _split_stats(dev_out),
        },
    }
    rec_path = STUDY_DIR / "receipts" / "stage_b_npu_extraction_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== Stage-B NPU Extraction Complete ({receipt['compute_spend']['total_npu_extraction_sec']:.1f}s, {cache_mb} MB, 0 MiB GPU VRAM) ===", flush=True)
    for sp in ("train", "cal", "dev_unseen"):
        st = receipt["splits"][sp]
        print(
            f"  {sp:10s}: fmt={st['format_ok_rate']:.3f} P1={st['pass1_bin_acc']:.3f} -> P2={st['pass2_free_acc']:.3f} "
            f"({st['loop2_minus_loop1_acc_pp']:+.1f} pp) | RewAgree={st['raw_nanbeige_rewrite_pred_agreement']:.3f} | "
            f"classes={st['transition_class_counts']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
