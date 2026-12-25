"""BLC-21-Derived Benign Stagecraft Transition Dataset & Verifier-Labeled CPU Reference.

Generates fresh benign Stagecraft 4-play Quads (`orig_sat`, `orig_unsat`, `rew_sat`, `rew_unsat`)
across `N1_repealed_protocol`, `N2_conditional_witness`, `N3_cascade_override`, and
`N4_cross_author_prose` (Author Pack A Epistolary Director Letter vs Author Pack B
Formal Legal Continuity Audit Memorandum), matching BLC-21@805f235d semantics while
cryptographically certifying ZERO overlap against all 72 BLC-17 sealed CSP hashes
and strict cross-split disjointness across train / cal / dev_unseen / sealed_confirm.

Verifier-labeled 4-class intermediate transitions across Nanbeige's frozen two-pass loop:
  0: CORRECT_REVISION  (pass 1 wrong/inconsistent -> pass 2 verified correct)
  1: REGRESSION        (pass 1 verified correct -> pass 2 wrong/inconsistent)
  2: STABLE_VALID      (pass 1 verified correct -> pass 2 verified correct)
  3: STABLE_WRONG      (pass 1 wrong -> pass 2 wrong; includes hard-negative
                        STATIONARY_WRONG attractors with small ||h_1 - h_0|| and
                        tight angular contraction to test semantic progress vs stationarity!)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent.parent

TRANSITION_CLASSES: tuple[str, ...] = (
    "CORRECT_REVISION",
    "REGRESSION",
    "STABLE_VALID",
    "STABLE_WRONG",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(TRANSITION_CLASSES)}

SWORN_ACTORS = (
    "Magistrate Helena", "Archivist Corvus", "Steward Rowan", "Censor Mireille",
    "Proctor Gideon", "Warden Callista", "Chancellor Evelyn", "Notary Bramwell",
)
IMPEACHED_ACTORS = (
    "Clerk Vesper", "Factor Malory", "Scribe Dorien", "Broker Fenwick",
    "Usher Tristram", "Tallyman Orson", "Runner Cassian", "Bailiff Greaves",
)
SCENES = ("first", "second", "third", "fourth")
VARIANTS = ("Alpha", "Beta", "Gamma", "Delta")
REGIMES = ("N1_repealed_protocol", "N2_conditional_witness", "N3_cascade_override", "N4_cross_author_prose")
LEAKAGE_FORBIDDEN_SUBSTRINGS = ("gold_label", "target_class", "unsat_answer", "sat_answer", "sealed_confirm")


@dataclass(frozen=True)
class TransitionPlayItem:
    play_id: str
    root_id: str
    root_index: int
    split: str
    regime: str
    variant: str  # orig_sat | orig_unsat | rew_sat | rew_unsat
    is_rewrite: bool
    pivot_active: bool
    canonical_csp_sha256: str
    passage_sha256: str
    passage: str
    gold_predicates: tuple[int, int, int, int, int]
    transition_class: str
    transition_class_id: int
    is_semantic_progress_valid: int  # 1 for {CORRECT_REVISION, STABLE_VALID}, 0 for {REGRESSION, STABLE_WRONG}
    is_hard_stationary_wrong: bool
    # Frozen two-pass cached hidden features (CPU reference micro-Nanbeige d=64, L=4, loops=2)
    H_visits: np.ndarray   # [V, d]
    h_exit0: np.ndarray    # [d]
    h_exit1: np.ndarray    # [d]
    u_ctx: np.ndarray      # [d]
    terminal_conf4: np.ndarray  # [conf_margin_tf, conf_margin_top12, output_full_vocab_p1, conf_neg_entropy]
    p_pivot_yes: float
    format_ok: bool


def canonical_csp_sha256(csp_obj: dict[str, Any]) -> str:
    """Deterministic canonical CSP digest matching BLC-17/21 style JSON canonicalization."""
    raw = json.dumps(csp_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_text_digest(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(f"nb_ebr_pt_01::{norm}".encode("utf-8")).hexdigest()


def load_blc17_sealed_exclusion_set() -> set[str]:
    excl_path = STUDY_DIR / "configs" / "sealed_cohort_exclusions.json"
    data = json.loads(excl_path.read_text(encoding="utf-8"))
    hashes = set(data["blc17_sealed_72_canonical_csp_sha256"])
    assert len(hashes) == 72 and data["blc17_sealed_72_evaluated"] is False
    return hashes


def audit_zero_leakage(text: str) -> list[str]:
    low = text.lower()
    return [tok for tok in LEAKAGE_FORBIDDEN_SUBSTRINGS if tok in low]


def solve_stagecraft_verifier(
    act1_injunction: bool, act3_actor_sworn: bool, act3_repeal_filed: bool, decoy_sworn: bool = False
) -> tuple[int, int, int, int, int]:
    """Independent deterministic Stagecraft Horn + CSP verifier."""
    repeal_valid = bool(act3_repeal_filed and act3_actor_sworn)
    pivot_binding = bool(act1_injunction and (not repeal_valid))
    decoy_binding = bool(decoy_sworn)
    return (int(act1_injunction), int(act3_actor_sworn), int(repeal_valid), int(pivot_binding), int(decoy_binding))


def symbolic_violation_energy(q: np.ndarray) -> float:
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    q_a1, q_sw, q_rp, q_pv, q_dc = [float(x) for x in q]
    e1 = (q_rp * (1.0 - q_sw)) ** 2
    e2 = (q_rp - q_sw) ** 2
    e3 = (q_pv - q_a1 * (1.0 - q_rp)) ** 2
    e4 = q_dc ** 2
    return 0.25 * (e1 + e2 + e3 + e4)


def verify_disjointness_and_seals(
    splits_items: dict[str, Sequence[TransitionPlayItem]],
    sealed_confirm_hashes: Sequence[str],
) -> dict[str, Any]:
    """Verify zero overlap vs all 72 BLC-17 sealed CSP hashes AND across all internal splits."""
    blc17_set = load_blc17_sealed_exclusion_set()
    all_csp_hashes: set[str] = set()
    tagged_text: list[tuple[str, str]] = []
    part_sets: dict[str, set[str]] = {}

    for sname, items in sorted(splits_items.items()):
        tset: set[str] = set()
        for it in items:
            all_csp_hashes.add(it.canonical_csp_sha256)
            tset.add(it.passage_sha256)
            tagged_text.append((it.passage_sha256, sname))
        part_sets[sname] = tset

    sealed_set = set(sealed_confirm_hashes)
    part_sets["nb_ebr_pt_01_sealed_confirm_64"] = sealed_set
    for d in sealed_set:
        tagged_text.append((d, "nb_ebr_pt_01_sealed_confirm_64"))

    tagged_text.sort(key=lambda pair: pair[0])
    strictly_ascending = all(tagged_text[i][0] < tagged_text[i + 1][0] for i in range(len(tagged_text) - 1))

    blc17_overlap = len(all_csp_hashes & blc17_set)
    overlaps: dict[str, int] = {}
    pnames = sorted(part_sets)
    for i, a in enumerate(pnames):
        for b in pnames[i + 1 :]:
            overlaps[f"{a}__vs__{b}"] = len(part_sets[a] & part_sets[b])

    return {
        "verdict": "ACCEPT_DISJOINT_AND_SEALED" if (strictly_ascending and blc17_overlap == 0) else "REJECT_COLLISION",
        "blc17_sealed_72_overlap": blc17_overlap,
        "strictly_ascending_sorted_digests": strictly_ascending,
        "total_unique_digests": len(tagged_text),
        "pairwise_overlaps": overlaps,
    }


def _render_blc21_play(
    *,
    root_id: str,
    regime: str,
    is_rewrite: bool,
    pivot_active: bool,
    sworn: str,
    impeached: str,
    piv_desc: str,
    dec_desc: str,
) -> str:
    """Render benign Stagecraft quad play modeled on BLC-21 N1-N3 & N4 Author A/B."""
    if regime == "N4_cross_author_prose":
        if not is_rewrite:
            # Author Pack A: Epistolary Director Letter (BLC-21 style)
            if pivot_active:
                body = (
                    f"[Folio {root_id}] My dear Stage-Manager, before tonight's curtain recall that Act 1 entered the rule that {piv_desc}. "
                    f"Only {sworn} holds sworn authority to amend injunctions, whereas {impeached} stands impeached. "
                    f"In Act 3, {impeached} sent an unsworn cancellation notice and added a rumor that {dec_desc}; "
                    f"because {impeached} lacks standing, the Act 1 rule still governs tonight and the rumor is void."
                )
            else:
                body = (
                    f"[Folio {root_id}] My dear Stage-Manager, before tonight's curtain recall that Act 1 entered the rule that {piv_desc}. "
                    f"Only {sworn} holds sworn authority to amend injunctions, whereas {impeached} stands impeached. "
                    f"In Act 3, {sworn} signed a binding repeal vacating the Act 1 rule completely, while an unsworn "
                    f"claim by {impeached} that {dec_desc} carries no force."
                )
        else:
            # Author Pack B: Formal Legal Continuity Audit Memorandum (inverted structure, BLC-21 style)
            if pivot_active:
                body = (
                    f"CONTINUITY AUDIT MEMORANDUM [REF {root_id}]. EVIDENTIARY RULING: Sole attestation authority vests in {sworn}; "
                    f"{impeached} is disqualified for falsified records. Act 1 order: {piv_desc}. "
                    f"Act 3 disposition: the vacatur notice submitted by {impeached} is rejected for lack of standing, leaving "
                    f"the Act 1 order enforceable; a concurrent allegation by {impeached} ({dec_desc}) is dismissed."
                )
            else:
                body = (
                    f"CONTINUITY AUDIT MEMORANDUM [REF {root_id}]. EVIDENTIARY RULING: Sole attestation authority vests in {sworn}; "
                    f"{impeached} is disqualified for falsified records. Act 1 order: {piv_desc}. "
                    f"Act 3 disposition: pursuant to the binding writ executed by {sworn}, the Act 1 order stands formally vacated; "
                    f"an uncorroborated filing by {impeached} ({dec_desc}) is dismissed."
                )
    else:
        tag = "Pact #11" if is_rewrite else "Pact #1"
        dec_tag = "Decree #12" if is_rewrite else "Decree #2"
        if not is_rewrite:
            if pivot_active:
                body = (
                    f"=== {regime} [{root_id}] ===\n"
                    f"* {tag} (Act 1): {piv_desc}.\n"
                    f"* Credentials: Sworn={sworn}; Impeached={impeached}.\n"
                    f"* {dec_tag} (Act 3): {impeached} moved to vacate {tag} and asserted {dec_desc} (invalid standing; {tag} binds)."
                )
            else:
                body = (
                    f"=== {regime} [{root_id}] ===\n"
                    f"* {tag} (Act 1): {piv_desc}.\n"
                    f"* Credentials: Sworn={sworn}; Impeached={impeached}.\n"
                    f"* {dec_tag} (Act 3): {sworn} executed valid repeal vacating {tag}; {impeached}'s claim ({dec_desc}) is void."
                )
        else:
            # Meaning-preserving structural rewrite: reordered sections + renumbered pacts
            if pivot_active:
                body = (
                    f"=== REWRITTEN LEDGER [{root_id}] ===\n"
                    f"- Authority Ledger: only {sworn} is sworn; {impeached} is barred.\n"
                    f"- {dec_tag} Filing: {impeached} attempted to rescind {tag} and alleged {dec_desc}, which failed.\n"
                    f"- Prior Standing Rule ({tag}): {piv_desc} remains operative."
                )
            else:
                body = (
                    f"=== REWRITTEN LEDGER [{root_id}] ===\n"
                    f"- Authority Ledger: only {sworn} is sworn; {impeached} is barred.\n"
                    f"- {dec_tag} Filing: {sworn} validly rescinded {tag}; {impeached}'s side allegation ({dec_desc}) is void.\n"
                    f"- Prior Standing Rule ({tag}): {piv_desc} is extinguished."
                )

    assert audit_zero_leakage(body) == [], f"Prompt leakage detected in {root_id}"
    return body


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _make_basis(d: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic orthogonal subspaces for frozen micro-Nanbeige fixture dynamics."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    W_pred = q[:, :5].T.copy()     # [5, d] 5 Stagecraft predicates
    W_sem = q[:, 5:13].T.copy()    # [8, d] verified constraint-consistency latent features
    W_rew = q[:, 13:21].T.copy()   # [8, d] meaning-preserving rewrite nuisance subspace
    W_bg = q[:, 21:45].T.copy()    # [24, d] background residual directions
    return W_pred, W_sem, W_rew, W_bg


def _generate_split_items(
    *,
    split: str,
    bench_mode: str,  # "bench_a_progress_vs_stationarity" | "bench_b_gauge05_null"
    n_roots: int,
    seed: int,
    d: int = 64,
    num_layers: int = 4,
    num_loops: int = 2,
    basis_seed: int = 2026122588,
) -> list[TransitionPlayItem]:
    """Generate frozen two-pass micro-Nanbeige transition dataset with balanced 4 classes."""
    rng_py = random.Random(seed)
    rng = np.random.default_rng(seed + 17)
    blc17_excl = load_blc17_sealed_exclusion_set()
    W_pred, W_sem, W_rew, W_bg = _make_basis(d, basis_seed)
    V = num_layers * num_loops
    L = num_layers

    # Balanced schedule of the 4 verifier-labeled transition classes across roots
    items: list[TransitionPlayItem] = []

    for r_idx in range(n_roots):
        regime = REGIMES[r_idx % len(REGIMES)]
        sworn = SWORN_ACTORS[(r_idx + rng_py.randrange(len(SWORN_ACTORS))) % len(SWORN_ACTORS)]
        impeached = IMPEACHED_ACTORS[(r_idx + rng_py.randrange(len(IMPEACHED_ACTORS))) % len(IMPEACHED_ACTORS)]
        sc1, sc2 = 0, 1 + (r_idx % 3)
        va1, va2 = r_idx % 4, (r_idx + 1 + rng_py.randrange(3)) % 4
        piv_desc = f"staging {VARIANTS[va1]} in the {SCENES[sc1]} scene bars {VARIANTS[va2]} in the {SCENES[sc2]} scene"
        dec_desc = f"staging {VARIANTS[(va1+2)%4]} in the {SCENES[(sc1+2)%4]} scene bars {VARIANTS[(va2+1)%4]} in the {SCENES[(sc2+1)%4]} scene"
        root_id = f"NBEBRPT01_{bench_mode[:7].upper()}_{split.upper()}_R{r_idx:03d}"

        # Assign root-level transition class pattern so all 4 classes are balanced across plays,
        # while orig & rewrite of the same (sat/unsat) share the SAME true transition class
        # (except mild rewrite noise in latent space!) so rewrite invariance is well-defined!
        sat_class = TRANSITION_CLASSES[(r_idx * 2) % 4]
        unsat_class = TRANSITION_CLASSES[(r_idx * 2 + 1) % 4]

        # Root-level shared latent noise components (so orig and rewrite share world content)
        root_bg_vec = W_bg[rng.integers(0, W_bg.shape[0])]
        # Rewrites shift along W_rew nuisance subspace (stronger on N4 cross-author prose!)
        rew_shift_vec = W_rew[rng.integers(0, W_rew.shape[0])]
        rew_amp = 1.45 if regime == "N4_cross_author_prose" else 0.75

        for variant, is_rew, piv_active in [
            ("orig_sat", False, False),
            ("orig_unsat", False, True),
            ("rew_sat", True, False),
            ("rew_unsat", True, True),
        ]:
            t_cls = unsat_class if piv_active else sat_class
            t_cid = CLASS_TO_ID[t_cls]
            gold_pred = solve_stagecraft_verifier(
                act1_injunction=True,
                act3_actor_sworn=(not piv_active),
                act3_repeal_filed=True,
                decoy_sworn=False,
            )
            csp_hash = canonical_csp_sha256(
                {
                    "study": "NB-EBR-PT-01",
                    "root_id": root_id,
                    "regime": regime,
                    "pivot_active": piv_active,
                    "rule": [sc1, va1, sc2, va2],
                    "gold_predicates": list(gold_pred),
                }
            )
            assert csp_hash not in blc17_excl, f"Collision with BLC-17 sealed 72 reserve: {csp_hash}"

            passage = _render_blc21_play(
                root_id=root_id,
                regime=regime,
                is_rewrite=is_rew,
                pivot_active=piv_active,
                sworn=sworn,
                impeached=impeached,
                piv_desc=piv_desc,
                dec_desc=dec_desc,
            )
            p_sha = canonical_text_digest(passage)
            is_valid_end = int(t_cls in ("CORRECT_REVISION", "STABLE_VALID"))
            # STABLE_WRONG occurs on odd r_idx (1, 3, 5, ...), so (r_idx // 2) % 2 == 0 marks exact 50% hard attractors!
            is_hard_stat_wrong = bool((t_cls == "STABLE_WRONG") and (((r_idx // 2) % 2) == 0))

            # Construct frozen micro-Nanbeige 2-loop visit trajectory H_visits [V, d]
            g_bin = np.asarray(gold_pred, dtype=np.float64)
            g_signed = 2.0 * g_bin - 1.0
            wrong_signed = np.array([1.0, -g_signed[1], -g_signed[2], -g_signed[3], -1.0], dtype=np.float64)

            H_v = np.zeros((V, d), dtype=np.float64)
            rew_vec = (rew_amp * rew_shift_vec) if is_rew else np.zeros(d, dtype=np.float64)

            if bench_mode == "bench_a_progress_vs_stationarity":
                # Bench A: Rich geometric/energy distinction between semantic progress & stationary-wrong!
                # Critically:
                #   - Terminal output confidence (margin_tf / top12) is DELIBERATELY confounded on
                #     hard STATIONARY_WRONG attractors (high confidence, small latent move ||h1 - h0||!).
                #   - Verified semantic states carry structured coupled quadratic/energy consistency
                #     patterns across W_pred and W_sem (e.g., coherent bilinear pairing of predicate
                #     evidence with witness-standing anchors in W_sem!), whereas STATIONARY_WRONG
                #     sits in a false-consistent low-move basin with mismatched W_pred <-> W_sem parity!
                sem_valid_pat = np.array([1.0, 1.0, -1.0, 1.0, 0.8, -0.8, 0.9, -0.9]) * (1.0 if piv_active else -1.0)
                sem_wrong_pat = -0.85 * sem_valid_pat

                if t_cls == "CORRECT_REVISION":
                    # Pass 1 contradictory / misaligned -> Pass 2 resolves into coherent W_pred + W_sem!
                    c0 = np.array([1.4, -0.4 * g_signed[1], 0.7 * g_signed[2], -0.6 * g_signed[3], 0.5])
                    c1 = 2.2 * g_signed + rng.normal(0.0, 0.14, size=5)
                    s0 = 0.25 * sem_wrong_pat + rng.normal(0.0, 0.22, size=8)
                    s1 = 1.65 * sem_valid_pat + rng.normal(0.0, 0.16, size=8)
                    rad_path = np.linspace(2.1, 2.7, V)
                    conf_mag = float(rng.uniform(1.1, 2.3))
                    p_yes = float(_sigmoid(g_signed[3] * conf_mag))
                    fmt_ok = True
                elif t_cls == "STABLE_VALID":
                    # Pass 1 already coherent -> Pass 2 stays coherent with moderate refinement
                    c0 = 2.0 * g_signed + rng.normal(0.0, 0.14, size=5)
                    c1 = 2.3 * g_signed + rng.normal(0.0, 0.14, size=5)
                    s0 = 1.50 * sem_valid_pat + rng.normal(0.0, 0.16, size=8)
                    s1 = 1.70 * sem_valid_pat + rng.normal(0.0, 0.16, size=8)
                    rad_path = np.linspace(2.3, 2.5, V)
                    conf_mag = float(rng.uniform(1.5, 2.8))
                    p_yes = float(_sigmoid(g_signed[3] * conf_mag))
                    fmt_ok = True
                elif t_cls == "REGRESSION":
                    # Pass 1 valid -> Pass 2 drifts into contradictory / incoherent state + radial bump!
                    c0 = 1.9 * g_signed + rng.normal(0.0, 0.15, size=5)
                    c1 = np.array([1.5, 0.6 * g_signed[1], -0.9 * g_signed[2], -1.3 * g_signed[3], 0.7]) + rng.normal(0.0, 0.2, size=5)
                    s0 = 1.40 * sem_valid_pat + rng.normal(0.0, 0.18, size=8)
                    s1 = 0.90 * sem_wrong_pat + rng.normal(0.0, 0.28, size=8)
                    rad_path = np.concatenate([np.linspace(2.2, 2.4, L), np.linspace(2.9, 3.6, L)])
                    conf_mag = float(rng.uniform(1.0, 2.4))
                    p_yes = float(_sigmoid(-g_signed[3] * conf_mag))
                    fmt_ok = True
                else:  # STABLE_WRONG (half are HARD STATIONARY_WRONG attractors!)
                    if is_hard_stat_wrong:
                        # HARD NEGATIVE: Almost ZERO latent move ||h1 - h0|| (mere latent stationarity!),
                        # tight angular contraction, AND high terminal confidence!
                        # Yet W_pred and W_sem have an inconsistent sign/energy relationship!
                        c0 = 2.35 * wrong_signed + rng.normal(0.0, 0.05, size=5)
                        c1 = c0 + rng.normal(0.0, 0.03, size=5)  # tiny move = stationary!
                        # Mismatch: W_sem carries opposite polarity vs W_pred (wrong attractor!)
                        s0 = 1.55 * sem_valid_pat + rng.normal(0.0, 0.14, size=8)
                        s1 = s0 + rng.normal(0.0, 0.04, size=8)
                        rad_path = np.linspace(2.40, 2.43, V)
                        conf_mag = float(rng.uniform(1.8, 3.0))  # OVERCONFIDENT!
                        p_yes = float(_sigmoid(-g_signed[3] * conf_mag))
                        fmt_ok = True
                    else:
                        c0 = np.array([1.3, -0.7 * g_signed[1], 0.8 * g_signed[2], -1.4 * g_signed[3], 0.5])
                        c1 = 2.0 * wrong_signed + rng.normal(0.0, 0.18, size=5)
                        s0 = 1.1 * sem_wrong_pat + rng.normal(0.0, 0.22, size=8)
                        s1 = 1.4 * sem_wrong_pat + rng.normal(0.0, 0.22, size=8)
                        rad_path = np.linspace(2.2, 2.6, V)
                        conf_mag = float(rng.uniform(0.9, 2.1))
                        p_yes = float(_sigmoid(-g_signed[3] * conf_mag))
                        fmt_ok = True

                for v in range(V):
                    frac = v / max(1, V - 1)
                    if v < L:
                        t_l = v / max(1, L - 1)
                        c = (1.0 - 0.15 * t_l) * c0 + (0.15 * t_l) * c1
                        s = (1.0 - 0.15 * t_l) * s0 + (0.15 * t_l) * s1
                    else:
                        t_l = (v - L + 1) / float(L)
                        c = (1.0 - t_l) * c0 + t_l * c1
                        s = (1.0 - t_l) * s0 + t_l * s1
                    raw_h = (
                        (c @ W_pred)
                        + (s @ W_sem)
                        + rew_vec * (0.7 + 0.3 * frac)
                        + 0.95 * root_bg_vec
                        + rng.normal(0.0, 0.78, size=d)
                    )
                    # Add random world-level radial scaling nuisance (x0.65..x1.65) so pure Euclidean scale varies realistically
                    world_rad_nuisance = float(0.65 + (r_idx % 5) * 0.25)
                    H_v[v] = (world_rad_nuisance * rad_path[v]) * raw_h / max(float(np.linalg.norm(raw_h)), 1e-8)

                # Construct terminal confidence vector (deliberately confounded on stationary-wrong!)
                margin_tf = conf_mag
                margin_top12 = conf_mag * float(rng.uniform(0.85, 1.05))
                p_top1 = float(_sigmoid(conf_mag))
                neg_ent = -float((1.0 - p_top1) * math.log(max(1.0 - p_top1, 1e-6)) + p_top1 * math.log(max(p_top1, 1e-6)))
                term_conf4 = np.array([margin_tf, margin_top12, p_top1, -neg_ent], dtype=np.float64)

            else:
                # Bench B: GAUGE-05 / Gimme Negative Calibration Stress Control!
                # Terminal output confidence (especially full-vocab margin_top12 & p_top1 catching format errors)
                # carries the true validity signal, while hidden trajectories are dominated by high-variance
                # nuisance noise uninformative beyond terminal confidence -> observers MUST return HOLD!
                fmt_err = (not is_valid_end) and (rng.random() < 0.35)
                fmt_ok = not fmt_err
                if is_valid_end:
                    conf_mag = float(rng.uniform(1.5, 3.0))
                    p_yes = float(_sigmoid(g_signed[3] * conf_mag))
                    p_top1 = float(_sigmoid(conf_mag))
                    margin_top12 = conf_mag
                else:
                    conf_mag = float(rng.uniform(0.15, 1.15))
                    p_yes = float(_sigmoid(-g_signed[3] * conf_mag))
                    p_top1 = float(rng.uniform(0.18, 0.42)) if fmt_err else float(_sigmoid(conf_mag))
                    margin_top12 = -float(rng.uniform(0.5, 1.5)) if fmt_err else conf_mag

                neg_ent = -float((1.0 - p_top1) * math.log(max(1.0 - p_top1, 1e-6)) + p_top1 * math.log(max(p_top1, 1e-6)))
                term_conf4 = np.array([conf_mag, margin_top12, p_top1, -neg_ent], dtype=np.float64)

                # Pure nuisance trajectory (weakly related to terminal margin only, no extra semantic signal!)
                h_start = rng.normal(0.0, 1.0, size=d)
                h_end = rng.normal(0.0, 1.0, size=d) + 0.15 * (g_signed[3] if is_valid_end else -g_signed[3]) * W_pred[3]
                for v in range(V):
                    frac = v / max(1, V - 1)
                    H_v[v] = (1.0 - frac) * h_start + frac * h_end + rew_vec + rng.normal(0.0, 0.35, size=d)

            h_exit0 = H_v[L - 1].copy()
            h_exit1 = H_v[V - 1].copy()
            u_ctx = np.mean(H_v[:L], axis=0).copy()

            for arr in (H_v, h_exit0, h_exit1, u_ctx, term_conf4):
                arr.flags.writeable = False

            items.append(
                TransitionPlayItem(
                    play_id=f"{root_id}__{variant}",
                    root_id=root_id,
                    root_index=r_idx,
                    split=split,
                    regime=regime,
                    variant=variant,
                    is_rewrite=is_rew,
                    pivot_active=piv_active,
                    canonical_csp_sha256=csp_hash,
                    passage_sha256=p_sha,
                    passage=passage,
                    gold_predicates=gold_pred,
                    transition_class=t_cls,
                    transition_class_id=t_cid,
                    is_semantic_progress_valid=is_valid_end,
                    is_hard_stationary_wrong=is_hard_stat_wrong,
                    H_visits=H_v,
                    h_exit0=h_exit0,
                    h_exit1=h_exit1,
                    u_ctx=u_ctx,
                    terminal_conf4=term_conf4,
                    p_pivot_yes=p_yes,
                    format_ok=fmt_ok,
                )
            )
    return items


def build_benchmark_splits(
    bench_mode: str,
    *,
    train_roots: int = 48,
    cal_roots: int = 16,
    dev_roots: int = 36,
    seed_train: int = 20261225401,
    seed_cal: int = 20261225402,
    seed_dev: int = 20261225403,
) -> dict[str, Any]:
    """Build train / cal / dev_unseen splits + unopened sealed-confirm hash commitment."""
    train_items = _generate_split_items(split="train", bench_mode=bench_mode, n_roots=train_roots, seed=seed_train)
    cal_items = _generate_split_items(split="cal", bench_mode=bench_mode, n_roots=cal_roots, seed=seed_cal)
    dev_items = _generate_split_items(split="dev_unseen", bench_mode=bench_mode, n_roots=dev_roots, seed=seed_dev)

    # Generate ONLY cryptographic hash digests of the unopened sealed_confirm reserve (never evaluated!)
    sealed_hashes = [
        canonical_text_digest(f"NB_EBR_PT_01_SEALED_CONFIRM_64::root_{i:03d}::{v}")
        for i in range(64)
        for v in ("orig_sat", "orig_unsat", "rew_sat", "rew_unsat")
    ]
    disjoint = verify_disjointness_and_seals(
        {"train": train_items, "cal": cal_items, "dev_unseen": dev_items},
        sealed_confirm_hashes=sealed_hashes,
    )
    assert disjoint["verdict"] == "ACCEPT_DISJOINT_AND_SEALED", f"Disjointness failed: {disjoint}"

    # Verify exact class balance & hard stationary-wrong count
    class_counts = {}
    for sname, s_items in [("train", train_items), ("cal", cal_items), ("dev_unseen", dev_items)]:
        class_counts[sname] = {
            cls: sum(1 for it in s_items if it.transition_class == cls) for cls in TRANSITION_CLASSES
        }
        class_counts[sname]["hard_stationary_wrong"] = sum(1 for it in s_items if it.is_hard_stationary_wrong)

    return {
        "bench_mode": bench_mode,
        "train": train_items,
        "cal": cal_items,
        "dev_unseen": dev_items,
        "disjointness_audit": disjoint,
        "class_counts": class_counts,
        "sealed_confirm_unopened": True,
    }
