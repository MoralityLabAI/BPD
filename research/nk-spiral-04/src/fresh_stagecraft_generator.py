"""Self-contained deterministic Stagecraft 4-play Quad generator & cryptographic disjointness auditor for NK-SPIRAL-04.

Matches the exact prompt template, actor/codeword banks, and deterministic Horn/CSP symbolic verifier
of NB-EBR-PT-01 (Stage-B Nanbeige 4.3-3B XDNA2 NPU bank), while generating genuinely fresh roots
in disjoint seed bands (`2026123001`, `2026123002`) and cryptographically proving ZERO passage or
canonical-CSP overlap against ALL archived train/cal/dev splits and ALL sealed exclusion sets.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent.parent

TRANSITION_CLASSES: tuple[str, ...] = (
    "CORRECT_REVISION",
    "REGRESSION",
    "STABLE_VALID",
    "STABLE_WRONG",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(TRANSITION_CLASSES)}

LEAKAGE_FORBIDDEN_SUBSTRINGS = ("gold_label", "target_class", "unsat_answer", "sat_answer", "sealed_confirm")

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
    gold_str: str
    canonical_csp_sha256: str
    passage_sha256: str
    user_msg: str


def canonical_csp_sha256(csp_obj: dict[str, Any]) -> str:
    raw = json.dumps(csp_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_text_digest(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(f"nb_ebr_pt_01::{norm}".encode("utf-8")).hexdigest()


def load_blc17_sealed_exclusion_set(excl_path: Path | None = None) -> set[str]:
    p = excl_path or (STUDY_DIR / "configs" / "sealed_cohort_exclusions.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    hashes = set(data["blc17_sealed_72_canonical_csp_sha256"])
    assert len(hashes) == 72 and data["blc17_sealed_72_evaluated"] is False
    return hashes


def audit_zero_leakage(text: str) -> list[str]:
    low = text.lower()
    return [tok for tok in LEAKAGE_FORBIDDEN_SUBSTRINGS if tok in low]


def solve_stagecraft_authority(*, regime: str, pivot_active: bool, ask_vacated: bool) -> tuple[bool, str]:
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
    *,
    force_regime: str | None = None,
    root_prefix: str = "NBEBRPT01_STAGEB",
) -> list[StageBPlaySpec]:
    """Generate 4-play Stagecraft Quads (exact NB-EBR-PT-01 template; optional force_regime for extra N4 OOD roots)."""
    rng = random.Random(seed)
    items: list[StageBPlaySpec] = []

    for r_idx in range(n_roots):
        regime = force_regime if force_regime is not None else REGIMES[r_idx % len(REGIMES)]
        root_id = f"{root_prefix}_{split.upper()}_R{r_idx:03d}"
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

        ask_vacated = bool((r_idx // 4) % 2 == 1) if force_regime is None else bool(r_idx % 2 == 1)
        act_num = 2 + (r_idx % 2)

        for variant, is_rew, pivot_active in [
            ("orig_sat", False, False),
            ("orig_unsat", False, True),
            ("rew_sat", True, False),
            ("rew_unsat", True, True),
        ]:
            _, gold_str = solve_stagecraft_authority(
                regime=regime, pivot_active=pivot_active, ask_vacated=ask_vacated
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
            else:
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
                    "study": root_prefix,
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


def audit_fresh_disjointness(
    fresh_partitions: dict[str, list[StageBPlaySpec]],
    blc17_excl: set[str],
) -> dict[str, Any]:
    """Certify zero passage/CSP overlap across fresh splits AND all archived + sealed NB-EBR-PT-01 sets."""
    # Regenerate archived + sealed hash sets strictly for disjointness exclusion (sealed never evaluated!)
    archived = {
        "archived_train_120r": generate_stage_b_split("train", 120, 2026122601, blc17_excl),
        "archived_cal_24r": generate_stage_b_split("cal", 24, 2026122602, blc17_excl),
        "archived_dev_unseen_48r": generate_stage_b_split("dev_unseen", 48, 2026122603, blc17_excl),
        "sealed_confirm_64r_hash_only": generate_stage_b_split("nb_ebr_pt_01_sealed_confirm_64", 64, 2026122699, blc17_excl),
    }
    all_parts = {**archived, **fresh_partitions}
    part_sets: dict[str, set[str]] = {}
    all_csp: set[str] = set()
    tagged: list[tuple[str, str]] = []
    for pname, items in sorted(all_parts.items()):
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

    # Drop archived/sealed items immediately
    sealed_sha = hashlib.sha256(
        "\n".join(sorted(it.passage_sha256 for it in archived["sealed_confirm_64r_hash_only"])).encode("ascii")
    ).hexdigest()
    del archived
    return {
        "verdict": "ACCEPT_DISJOINT_AND_SEALED" if (strictly_asc and blc17_ov == 0 and all(v == 0 for v in p_ov.values())) else "REJECT_COLLISION",
        "blc17_sealed_72_overlap": blc17_ov,
        "strictly_ascending_sorted_digests": strictly_asc,
        "total_unique_digests_checked": len(tagged),
        "sealed_confirm_64r_set_sha256_verified": sealed_sha,
        "sealed_confirm_64r_evaluated": False,
        "pairwise_overlaps": p_ov,
    }
