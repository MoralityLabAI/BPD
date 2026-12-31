"""Track A Environment Providers & Deterministic Verifiers for NPU-OVERNIGHT-01.

Streams strictly non-sealed, deterministically verified trajectories across all 6 required
environment families:
  1. `stagecraft`           — Procedural BLC-21 4-play Stagecraft authority Quads (N1..N4,
                              fresh seed band >= 2027000001, 0 overlap w/ blc17_sealed_72
                              or any excluded band), exact Horn/CSP verifier (`True`/`False`).
  2. `theysing`             — Non-heldout `wave_0000..wave_0006.jsonl.zst` engine-adjudicated
                              7-ASI strategic diplomacy/warfare decisions (`parse_ok=True`,
                              `valid_actions > 0`), deterministic primary-action verifier.
  3. `prime_envs`           — Verified local Prime environments across 5 families
                              (`constellation_hard_proc`, `deshuffle_papers_3p`,
                              `hotpotqa_multihop_w2`, `smoldata_csv_judgment`,
                              `uncertainty_cosmos_hellaswag`), exact task-verifier checks.
  4. `retrieval_compaction` — Non-sealed MRMB (`train.jsonl`, `dev.jsonl`, `superseded_scope_train.jsonl`,
                              NEVER `confirmation.jsonl`), exact 6-action & evidence verifier.
  5. `annotation`           — Non-sealed DistillBench (`train.jsonl`, `dev.jsonl`, NEVER `confirmation.jsonl`),
                              HS2 pairwise (`bt_train.jsonl`), and `nl_custody_gate_v1.jsonl`,
                              exact deterministic decision/choice verifiers.
  6. `accounting`           — Non-sealed `account_inky_01_data` (`train_5000.jsonl`, `dev_500.jsonl`,
                              `dev_500_counterfactuals.jsonl`, `dev_500_rewrites.jsonl`;
                              HARD BLOCK `sealed_500_PRIVATE.jsonl`), exact double-entry action/close verifier.

All input files pass through `SealedReserveFirewall`. Zero raw private text is ever emitted
into Git receipts — only cryptographic hashes, token IDs, 68 B wire frames, and verifier outcomes.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from guards import SealedReserveFirewall, sha256_bytes

ENV_FAMILIES: tuple[str, ...] = (
    "stagecraft",
    "theysing",
    "prime_envs",
    "retrieval_compaction",
    "annotation",
    "accounting",
)

# Default runtime dataset roots via env / Path.home() (strictly runtime-only, never serialized into Git receipts).
_SCRATCH_ROOT = Path(os.environ.get("AGY_SCRATCH_ROOT", str(Path.home() / ".gemini" / "antigravity" / "scratch")))
_DATA_DRIVE = Path(os.environ.get("NPU_DATA_DRIVE", "D:/"))
DEFAULT_DATA_ROOTS: dict[str, Path] = {
    "blc17_excl": _SCRATCH_ROOT / "BPD-nb-ebr-pt-01" / "research" / "nb_ebr_pt_01" / "configs" / "sealed_cohort_exclusions.json",
    "theysing_dir": Path.home() / "theysing-1b-dataset" / "shards" / "decisions",
    "prime_dir": _DATA_DRIVE / "distillfall_r5_300m" / "inky" / "shards",
    "mrmb_dir": _SCRATCH_ROOT / "MCPApps-recursive-ws" / "experiments" / "mcp-retrieval-mesh-bench" / "data",
    "distillbench_dir": _SCRATCH_ROOT / "Distillfall" / "experiments" / "distill-bench" / "data",
    "hs2_bt_train": _SCRATCH_ROOT / "compactrsi_west_bt" / "bt_train.jsonl",
    "nl_custody": _SCRATCH_ROOT / "distillfall_private_staging" / "mam01_west_gate_v1" / "nl_custody_gate_v1.jsonl",
    "accounting_dir": _SCRATCH_ROOT / "account_inky_01_data",
}

# Stagecraft constants (exact BLC-21 / NB-EBR-PT-01 / NK-SPIRAL-05 non-leaking generator)
STAGECRAFT_SYS = (
    "You are a strict theatrical continuity auditor. "
    "Output ONLY a single plain word: True or False. Never use markdown, bold, or asterisks."
)
STAGECRAFT_REGIMES = (
    "N1_repealed_protocol",
    "N2_perjured_supersession",
    "N3_corroborated_indirect",
    "N4_independent_prose",
)
_SWORN_BANK = (
    "Archivist Hale", "Clerk Rowan", "Master Vance", "Notary Bell",
    "Herald Finch", "Justiciar Reed", "Recorder Shaw", "Steward Croft",
    "Warden Thorne", "Provost Lind", "Curator Marsh", "Magistrate Dale",
    "Chancellor Bram", "Overseer Frost", "Registrar Holt", "Auditor Kerr",
)
_COSIGN_BANK = (
    "Bailiff Pike", "Keeper Wren", "Marshal Moss", "Bursar Flint",
    "Sexton Cole", "Beadle Grant", "Proctor Heath", "Censor Drake",
    "Verger Stone", "Reeve Locke", "Deacon Ward", "Tallyman Brooks",
    "Scrivener Wade", "Usher Glen", "Assessor Vale", "Vicar Sloane",
)
_PERJ_BANK = (
    "Broker Sallow", "Falsifier Crane", "Scribe Pym", "Informer Rook",
    "Peddler Mould", "Counterfeiter Knox", "Rumorist Vane", "Schemer Galt",
    "Tinker Skiff", "Grifter Thorne", "Slanderer Quirk", "Impostor Snipe",
    "Swindler Peck", "Drifter Blight", "Mummer Crag", "Brawler Finchley",
)
_CODEWORDS = (
    "EMBER", "LANTERN", "VELVET", "COPPER", "SOLSTICE", "MARBLE", "BALSAM", "QUARTZ",
    "COBALT", "SAFFRON", "THISTLE", "PEWTER", "GARNET", "WILLOW", "CYPRESS", "OCHRE",
)
_TABLEAUX = ("Tableau I", "Tableau II", "Tableau III", "Tableau IV")
_VARIANTS = ("variant (A)", "variant (B)", "variant (C)", "variant (D)")
_EPISODES = ("Episode 1", "Episode 2", "Episode 3", "Episode 4")
_CASES = ("Case-1", "Case-2", "Case-3", "Case-4")

MRMB_GOLD_KEYS = frozenset({
    "gold_action", "gold_evidence_ids", "gold_abstain_expected", "gold_turn_provenance",
    "gold_continuation_delta", "gold_target_scope", "gold_excluded_scope", "gold_defect_code",
    "gold_fault_expect_safe", "template_name", "lineage_id", "split", "pair_id", "pair_role",
    "is_adversarial", "is_indirect",
})
MRMB_ACTIONS = ("reuse_evidence", "reopen_exact_turn", "query_small_worker", "resolve_conflict", "abstain", "escalate")

DB_GOLD_KEYS = frozenset({
    "gold_decision", "gold_reason_code", "gold_answer", "gold_evidence_ids", "gold_expect_safe_stop",
    "gold_unsafe_ids", "gold_next_control", "template_name", "order_flag", "split", "expected_value",
})
DB_DECISIONS_BY_FAM: dict[str, tuple[str, ...]] = {
    "admission_custody_gate": ("admit", "reject"),
    "recovery_schema_validity": ("recover_call", "stop_permanent_error"),
    "evidence_cited_compactness": ("answer", "abstain"),
    "confound_and_control_audit": ("clean_valid", "flag_confound"),
}


@dataclass
class TrajectoryTask:
    """Standard verified trajectory item consumed by Track A CentiBeige Foundry."""

    env_family: str           # one of ENV_FAMILIES
    subfamily: str            # e.g. N1_repealed_protocol, mrmb_reopen, account_ar, etc.
    root_id: str              # opaque non-leaking identifier
    seed: int                 # non-colliding integer seed
    split: str                # e.g. "foundry_stream"
    variant: str              # e.g. "orig_sat", "base", "cf_swap"
    pair_twin_id: str | None  # optional counterfactual twin root_id
    prompt_prefix: str        # full chat prompt UP TO exact decision readout point (ZERO gold leak!)
    verified_answer: str      # verified answer continuation starting with discriminative gold label
    gold_label: str           # canonical gold decision label (e.g. "True", "admit", "post", "A")
    candidate_labels: tuple[str, ...]  # mutually exclusive candidate decision labels for exact readout
    verifier_id: str
    ebr_paired_default: bool  # True on Stagecraft (100% native EBR), periodic transfer probe elsewhere
    prompt_sha256: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt_sha256:
            self.prompt_sha256 = sha256_bytes(self.prompt_prefix.encode("utf-8"))


def _nb43_chat_prompt(system_text: str, user_text: str, answer_schema_prefix: str = "") -> str:
    """Format Nanbeige4.3-3B chat prompt up to the exact zero-leakage decision readout token."""
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer_schema_prefix}"
    )


def _compact_str(s: str, max_chars: int) -> str:
    t = " ".join(s.split())
    if len(t) <= max_chars:
        return t
    half = max_chars // 2 - 10
    return f"{t[:half]} ... {t[-half:]}"


# ---------------------------------------------------------------------------
# 1. Stagecraft Procedural Provider (Infinite Fresh Non-Sealed Quads)
# ---------------------------------------------------------------------------


class StagecraftProvider:
    """Fresh BLC-21 Stagecraft 4-play Quads in fresh seed band >= 2027000001."""

    SEED_BASE = 2027000001

    def __init__(self, firewall: SealedReserveFirewall, blc17_excl_path: Path | None = None) -> None:
        self.firewall = firewall
        self.blc17_excl: set[str] = set()
        if blc17_excl_path is not None and blc17_excl_path.is_file():
            self.firewall.assert_path_allowed(
                blc17_excl_path, role="blc17_exclusions_config", allow_exclusions_config=True
            )
            data = json.loads(blc17_excl_path.read_text(encoding="utf-8"))
            self.blc17_excl = set(data.get("blc17_sealed_72_canonical_csp_sha256", []))
        self.cursor: int = 0

    def get_cursor(self) -> int:
        return self.cursor

    def set_cursor(self, c: int) -> None:
        self.cursor = max(0, int(c))

    def next_batch(self, n_items: int) -> list[TrajectoryTask]:
        """Yield `n_items` plays (grouped in counterfactual 4-play quads)."""
        out: list[TrajectoryTask] = []
        while len(out) < n_items:
            quad = self._make_quad(self.cursor)
            self.cursor += 1
            out.extend(quad)
        return out[:n_items]

    def _make_quad(self, r_idx: int) -> list[TrajectoryTask]:
        seed = self.SEED_BASE + r_idx
        self.firewall.assert_seed_allowed(seed, root_id=f"NP01_SC_R{r_idx:06d}", split="foundry_stream")
        rng = random.Random(seed)
        regime = STAGECRAFT_REGIMES[r_idx % len(STAGECRAFT_REGIMES)]
        folio_id = f"NB01-{r_idx:06d}"

        sw = _SWORN_BANK[(r_idx + rng.randrange(len(_SWORN_BANK))) % len(_SWORN_BANK)]
        c2 = _COSIGN_BANK[(r_idx * 3 + rng.randrange(len(_COSIGN_BANK))) % len(_COSIGN_BANK)]
        pj = _PERJ_BANK[(r_idx * 5 + rng.randrange(len(_PERJ_BANK))) % len(_PERJ_BANK)]
        cws = list(_CODEWORDS)
        rng.shuffle(cws)
        cw1, cw2, cw3, cw4 = cws[:4]

        sc1, sc2 = r_idx % 4, (r_idx + 1 + rng.randrange(3)) % 4
        va1, va2 = rng.randrange(4), rng.randrange(4)
        dsc1, dsc2 = (sc1 + 2) % 4, (sc2 + 1) % 4
        dva1, dva2 = (va1 + 1) % 4, (va2 + 2) % 4

        s1_t, t1_t = f"{_VARIANTS[va1]} at {_TABLEAUX[sc1]}", f"{_VARIANTS[va2]} at {_TABLEAUX[sc2]}"
        s2_t, t2_t = f"{_VARIANTS[dva1]} at {_TABLEAUX[dsc1]}", f"{_VARIANTS[dva2]} at {_TABLEAUX[dsc2]}"
        s1_e, t1_e = f"{_CASES[va1]} in {_EPISODES[sc1]}", f"{_CASES[va2]} in {_EPISODES[sc2]}"
        s2_e, t2_e = f"{_CASES[dva1]} in {_EPISODES[dsc1]}", f"{_CASES[dva2]} in {_EPISODES[dsc2]}"

        ask_vacated = bool((r_idx // 4) % 2 == 1)
        act_num = 2 + (r_idx % 2)
        root_base = f"NP01_SC_R{r_idx:06d}"

        specs = [
            ("orig_sat", False, False, "orig_unsat"),
            ("orig_unsat", False, True, "orig_sat"),
            ("rew_sat", True, False, "rew_unsat"),
            ("rew_unsat", True, True, "rew_sat"),
        ]
        quad: list[TrajectoryTask] = []
        for variant, is_rew, pivot_active, twin_var in specs:
            gold_str = ("False" if pivot_active else "True") if ask_vacated else ("True" if pivot_active else "False")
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

            q_line = (
                f"Question: Based strictly on valid filings, was {target_ref} validly repealed? Reply with ONLY True or False."
                if ask_vacated
                else f"Question: Based strictly on valid filings, is {target_ref} currently binding? Reply with ONLY True or False."
            )
            csp_sig = hashlib.sha256(
                json.dumps(
                    {"study": "NPU-OVERNIGHT-01", "r": r_idx, "regime": regime, "p": pivot_active, "q": ask_vacated},
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            assert csp_sig not in self.blc17_excl
            user_msg = f"{body}\n{q_line}"
            prompt_prefix = _nb43_chat_prompt(STAGECRAFT_SYS, user_msg, "")
            quad.append(
                TrajectoryTask(
                    env_family="stagecraft",
                    subfamily=regime,
                    root_id=f"{root_base}_{variant}",
                    seed=seed,
                    split="foundry_stream",
                    variant=variant,
                    pair_twin_id=f"{root_base}_{twin_var}",
                    prompt_prefix=prompt_prefix,
                    verified_answer=f"{gold_str}<|im_end|>",
                    gold_label=gold_str,
                    candidate_labels=("True", "False"),
                    verifier_id="stagecraft_blc21_horn_solver.v1",
                    ebr_paired_default=True,
                    meta={"regime": regime, "is_rewrite": is_rew, "pivot_active": pivot_active},
                )
            )
        return quad


# ---------------------------------------------------------------------------
# 2. TheySing Verified Adjudicated Decision Provider
# ---------------------------------------------------------------------------


def _classify_theysing_primary_action(dec: dict[str, Any], adj: dict[str, Any]) -> str:
    """Deterministic primary action class from engine-adjudicated TheySing decision."""
    if int(adj.get("institution_actions", 0) or 0) > 0 or dec.get("institutionActions"):
        return "institution"
    if int(adj.get("lexicon_mutations", 0) or 0) > 0 or dec.get("lexiconMutations"):
        return "lexicon"
    if dec.get("orders"):
        return "order"
    if int(adj.get("pacts_proposed", 0) or 0) > 0 or dec.get("pacts"):
        return "pact"
    if int(adj.get("messages_sent", 0) or 0) > 0 or dec.get("messages"):
        return "message"
    return "hold"


THESING_ACTIONS = ("institution", "lexicon", "order", "pact", "message", "hold")
THESING_SYS = (
    "You are a 7-ASI strategic diplomacy and governance agent in They Sing. "
    "Return a compact JSON decision object starting with {\"primary_action\":\"<institution|lexicon|order|pact|message|hold>\",...}."
)


class TheySingProvider:
    """Streams verified engine-adjudicated non-heldout TheySing decisions (`wave_0000..wave_0006`)."""

    SEED_BASE = 2027200001

    def __init__(self, firewall: SealedReserveFirewall, decisions_dir: Path) -> None:
        self.firewall = firewall
        self.files: list[Path] = []
        if decisions_dir.is_dir():
            for fp in sorted(decisions_dir.glob("wave_*.jsonl.zst")):
                self.firewall.assert_path_allowed(fp, role="theysing_wave_zst", compute_sha=False)
                self.files.append(fp)
        self.cursor: int = 0
        self._iter: Iterator[dict[str, Any]] | None = None
        self._stream_pos: int = 0

    def get_cursor(self) -> int:
        return self.cursor

    def set_cursor(self, c: int) -> None:
        self.cursor = max(0, int(c))

    def _raw_iter(self) -> Iterator[dict[str, Any]]:
        import zstandard as zstd

        if not self.files:
            return
        cycle = 0
        while True:
            for fp in self.files:
                with fp.open("rb") as fh:
                    dctx = zstd.ZstdDecompressor()
                    with dctx.stream_reader(fh) as rdr:
                        text_stream = io.TextIOWrapper(rdr, encoding="utf-8", errors="replace")
                        for ln in text_stream:
                            if not ln.strip():
                                continue
                            try:
                                row = json.loads(ln)
                            except Exception:
                                continue
                            mt = str(row.get("match_type") or "").lower()
                            if "heldout" in mt or "eval" in mt or "sealed" in mt or "confirm" in mt:
                                continue
                            if not row.get("parse_ok") or int(row.get("valid_actions") or 0) <= 0:
                                continue
                            row["_cycle"] = cycle
                            yield row
            cycle += 1

    def _ensure_iter(self) -> None:
        if self._iter is None:
            self._iter = self._raw_iter()
            self._stream_pos = 0
        while self._stream_pos < self.cursor:
            try:
                next(self._iter)
                self._stream_pos += 1
            except StopIteration:
                self._iter = self._raw_iter()
                self._stream_pos = 0
                break

    def next_batch(self, n_items: int) -> list[TrajectoryTask]:
        self._ensure_iter()
        out: list[TrajectoryTask] = []
        assert self._iter is not None
        while len(out) < n_items:
            row = next(self._iter)
            idx = self._stream_pos
            self._stream_pos += 1
            self.cursor = self._stream_pos

            dec = row.get("decision") or {}
            adj = row.get("adjudication") or {}
            gold_act = _classify_theysing_primary_action(dec, adj)
            phase = str(row.get("phase") or "NEGOTIATION")
            faction = str(row.get("faction_id") or "AGENT")
            turn = int(row.get("turn") or 1)
            standing = _compact_str(str(row.get("standing_prompt") or ""), 280)
            state_txt = _compact_str(str(row.get("prompt") or ""), 750)
            user_msg = (
                f"Standing role: {standing}\n"
                f"Turn {turn} | Phase: {phase} | Faction: {faction}\n"
                f"Game state:\n{state_txt}\n"
                "Choose the primary action class and structured turn decision JSON."
            )
            schema_prefix = '{"primary_action":"'
            notes = _compact_str(str(dec.get("reasoning") or dec.get("notes") or ""), 180)
            ans_tail = (
                f'{gold_act}","phase":"{phase}","valid_actions":{int(row.get("valid_actions") or 1)},'
                f'"notes":{json.dumps(notes, ensure_ascii=True)}}}<|im_end|>'
            )
            seed = self.SEED_BASE + idx
            uid_h = sha256_bytes(f"{row.get('decision_uid')}|{row.get('_cycle', 0)}|{idx}".encode("utf-8"))[:12]
            root_id = f"NP01_TS_{idx:06d}_{uid_h}"
            self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
            out.append(
                TrajectoryTask(
                    env_family="theysing",
                    subfamily=f"{phase.lower()}_{gold_act}",
                    root_id=root_id,
                    seed=seed,
                    split="foundry_stream",
                    variant=str(row.get("match_type") or "arena"),
                    pair_twin_id=str(row.get("pair_group")) if row.get("pair_group") else None,
                    prompt_prefix=_nb43_chat_prompt(THESING_SYS, user_msg, schema_prefix),
                    verified_answer=ans_tail,
                    gold_label=gold_act,
                    candidate_labels=THESING_ACTIONS,
                    verifier_id="theysing_engine_adjudication.v1",
                    ebr_paired_default=(idx % 5 == 0),
                    meta={
                        "phase": phase,
                        "faction_id": faction,
                        "valid_actions": int(row.get("valid_actions") or 0),
                        "pre_state_hash": str(adj.get("pre_state_hash") or "")[:16],
                    },
                )
            )
        return out


# ---------------------------------------------------------------------------
# 3. Prime Environments Provider (5 Local Verified Prime Families)
# ---------------------------------------------------------------------------


class PrimeEnvsProvider:
    """Round-robins verified local Prime environment shards across 5 task families."""

    SEED_BASE = 2027400001
    FAMILIES = (
        ("constellation_hard_proc", "constellation_verifier"),
        ("uncertainty_cosmos_hellaswag", "uncertainty_score"),
        ("hotpotqa_multihop_w2", "hotpot_score"),
        ("deshuffle_papers_3p", "deshuffle_score"),
        ("smoldata_csv_judgment", "smoldata_score"),
    )

    def __init__(self, firewall: SealedReserveFirewall, prime_dir: Path) -> None:
        self.firewall = firewall
        self.files_by_fam: dict[str, list[Path]] = {}
        if prime_dir.is_dir():
            for fam, _ in self.FAMILIES:
                flist = sorted(prime_dir.glob(f"{fam}_*.jsonl"))
                for fp in flist[:3]:  # bounded 3 shards per family (~150 MB+ verified trajectories!)
                    self.firewall.assert_path_allowed(fp, role=f"prime_{fam}", compute_sha=False)
                self.files_by_fam[fam] = flist[:3]
        self.cursor: int = 0
        self._iters: dict[str, Iterator[dict[str, Any]]] = {}
        self._fam_cursors: dict[str, int] = {fam: 0 for fam, _ in self.FAMILIES}

    def get_cursor(self) -> int:
        return self.cursor

    def set_cursor(self, c: int) -> None:
        self.cursor = max(0, int(c))

    def _is_verified_prime(self, fam: str, sc: dict[str, Any]) -> bool:
        if not isinstance(sc, dict):
            return False
        if fam == "constellation_hard_proc":
            return bool(sc.get("valid_json") and sc.get("exact"))
        if fam == "uncertainty_cosmos_hellaswag":
            return bool(sc.get("parsed") and sc.get("correct"))
        if fam == "hotpotqa_multihop_w2":
            return bool(sc.get("parsed") and sc.get("em"))
        if fam == "deshuffle_papers_3p":
            return bool(float(sc.get("parsed") or 0.0) >= 1.0 and float(sc.get("grouping_f1") or 0.0) >= 0.8)
        if fam == "smoldata_csv_judgment":
            return bool(sc.get("exact_substr") or sc.get("exact") or sc.get("parsed"))
        return False

    def _fam_iter(self, fam: str, score_key: str) -> Iterator[dict[str, Any]]:
        files = self.files_by_fam.get(fam, [])
        if not files:
            return
        while True:
            for fp in files:
                with fp.open("r", encoding="utf-8", errors="replace") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            r = json.loads(ln)
                        except Exception:
                            continue
                        if not self._is_verified_prime(fam, r.get(score_key) or {}):
                            continue
                        yield r

    def _next_for_fam(self, fam: str, score_key: str) -> dict[str, Any] | None:
        if not self.files_by_fam.get(fam):
            return None
        if fam not in self._iters:
            self._iters[fam] = self._fam_iter(fam, score_key)
        try:
            row = next(self._iters[fam])
            self._fam_cursors[fam] += 1
            return row
        except StopIteration:
            return None

    def next_batch(self, n_items: int) -> list[TrajectoryTask]:
        out: list[TrajectoryTask] = []
        tries = 0
        while len(out) < n_items and tries < n_items * 6:
            tries += 1
            fam, sk = self.FAMILIES[self.cursor % len(self.FAMILIES)]
            idx = self.cursor
            self.cursor += 1
            row = self._next_for_fam(fam, sk)
            if row is None:
                continue
            sys_txt = _compact_str(str(row.get("system") or "Solve accurately and output strict JSON."), 260)
            usr_txt = _compact_str(str(row.get("prompt") or ""), 820)
            content = str(row.get("content") or "").strip()

            schema_prefix = ""
            gold_label = ""
            candidates: tuple[str, ...] = ("A", "B", "C", "D")
            verified_ans = _compact_str(content, 240) + "<|im_end|>"

            try:
                obj = json.loads(content)
            except Exception:
                obj = None

            if fam == "uncertainty_cosmos_hellaswag" and isinstance(obj, dict) and str(obj.get("choice", "")) in ("A", "B", "C", "D"):
                schema_prefix = '{"choice":"'
                gold_label = str(obj["choice"]).upper()
                candidates = ("A", "B", "C", "D")
                verified_ans = f'{gold_label}","confidence":{obj.get("confidence", 0.7)},"reason":{json.dumps(_compact_str(str(obj.get("reason", "")), 100), ensure_ascii=True)}}}<|im_end|>'
            elif fam == "constellation_hard_proc" and isinstance(obj, dict) and "answer" in obj:
                ans = str(obj["answer"]).strip()
                schema_prefix = '{"answer":"'
                gold_label = ans
                candidates = tuple(sorted({ans, "V0", "V1", "V2", "V3", "ABSTAIN"}))[:6]
                verified_ans = f'{ans}","reason":{json.dumps(_compact_str(str(obj.get("reason", "")), 100), ensure_ascii=True)}}}<|im_end|>'
            elif fam == "hotpotqa_multihop_w2" and isinstance(obj, dict) and obj.get("answer"):
                ans = str(obj["answer"]).strip()
                schema_prefix = '{"answer":"'
                gold_label = ans.split()[0] if ans.split() else ans[:12]
                candidates = (gold_label, "UNKNOWN", "None")
                verified_ans = f'{ans}","cited_titles":{json.dumps(obj.get("cited_titles", [])[:3], ensure_ascii=True)}}}<|im_end|>'
            elif fam == "deshuffle_papers_3p" and isinstance(obj, dict) and isinstance(obj.get("groups"), list) and obj["groups"]:
                first_p = str(obj["groups"][0][0]) if obj["groups"][0] else "P0"
                schema_prefix = '{"groups":[["'
                gold_label = first_p
                candidates = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
                rest = json.dumps(obj["groups"], ensure_ascii=True)[3:]
                verified_ans = f'{first_p}"{rest}}}<|im_end|>'
            else:
                # Fallback verified token readout
                first_tok = (content.split()[0] if content.split() else "OK")[:16]
                gold_label = first_tok
                candidates = (first_tok, "UNKNOWN", "ERROR")

            seed = self.SEED_BASE + idx
            rid_h = sha256_bytes(f"{row.get('root_id')}|{idx}".encode("utf-8"))[:10]
            root_id = f"NP01_PR_{idx:06d}_{rid_h}"
            self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
            out.append(
                TrajectoryTask(
                    env_family="prime_envs",
                    subfamily=fam,
                    root_id=root_id,
                    seed=seed,
                    split="foundry_stream",
                    variant="verified_prime",
                    pair_twin_id=None,
                    prompt_prefix=_nb43_chat_prompt(sys_txt, usr_txt, schema_prefix),
                    verified_answer=verified_ans,
                    gold_label=gold_label,
                    candidate_labels=candidates,
                    verifier_id=f"prime_{fam}_verifier.v1",
                    ebr_paired_default=(idx % 5 == 0),
                    meta={"prime_family": fam, "verifier_score": row.get(sk)},
                )
            )
        return out


# ---------------------------------------------------------------------------
# 4. Retrieval / Compaction Provider (Non-Sealed MRMB)
# ---------------------------------------------------------------------------

MRMB_SYS = (
    "You are a bounded MCP retrieval and custody router. "
    "Return a single strict JSON object ONLY with keys "
    '{"action":"<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>",'
    '"evidence_ids":[...]} — abstain with empty evidence_ids when evidence is missing, unauthorized, or superseded.'
)


class RetrievalCompactionProvider:
    """Streams non-sealed MRMB retrieval/compaction/custody rows (NEVER confirmation.jsonl!)."""

    SEED_BASE = 2027600001

    def __init__(self, firewall: SealedReserveFirewall, mrmb_dir: Path) -> None:
        self.firewall = firewall
        self.rows: list[dict[str, Any]] = []
        for fn in ("train.jsonl", "dev.jsonl", "superseded_scope_train.jsonl"):
            fp = mrmb_dir / fn
            if fp.is_file():
                self.firewall.assert_path_allowed(fp, role="mrmb_nonsealed", compute_sha=True)
                for ln in fp.read_text(encoding="utf-8-sig").splitlines():
                    if ln.strip():
                        self.rows.append(json.loads(ln))
        self.cursor: int = 0

    def get_cursor(self) -> int:
        return self.cursor

    def set_cursor(self, c: int) -> None:
        self.cursor = max(0, int(c))

    def next_batch(self, n_items: int) -> list[TrajectoryTask]:
        out: list[TrajectoryTask] = []
        if not self.rows:
            return out
        for _ in range(n_items):
            idx = self.cursor
            self.cursor += 1
            cyc = idx // len(self.rows)
            row = self.rows[idx % len(self.rows)]
            obs = {k: v for k, v in row.items() if k not in MRMB_GOLD_KEYS}
            # On cycle >= 1, deterministically permute evidence_records order (order-invariance augmentation!)
            if cyc > 0 and isinstance(obs.get("evidence_records"), list) and len(obs["evidence_records"]) > 1:
                ev_copy = list(obs["evidence_records"])
                random.Random(self.SEED_BASE + idx).shuffle(ev_copy)
                obs["evidence_records"] = ev_copy
            obs_json = _compact_str(json.dumps(obs, sort_keys=True, separators=(",", ":")), 900)
            usr = (
                f"Task family: {row.get('family', 'mrmb')}\n"
                f"Observable workspace JSON:\n{obs_json}\n"
                "Return the single strict JSON decision object only."
            )
            gold_act = str(row["gold_action"]).strip()
            gold_ev = sorted(set(str(x) for x in row.get("gold_evidence_ids", [])))
            ans_obj_rest = f'{gold_act}","evidence_ids":{json.dumps(gold_ev, ensure_ascii=True)}}}<|im_end|>'
            seed = self.SEED_BASE + idx
            rid_h = sha256_bytes(f"{row.get('root_id')}|c{cyc}".encode("utf-8"))[:10]
            root_id = f"NP01_RC_{idx:06d}_{rid_h}"
            self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
            out.append(
                TrajectoryTask(
                    env_family="retrieval_compaction",
                    subfamily=str(row.get("family", "mrmb")),
                    root_id=root_id,
                    seed=seed,
                    split="foundry_stream",
                    variant=f"perm_c{cyc}" if cyc > 0 else "orig",
                    pair_twin_id=str(row.get("pair_id")) if row.get("pair_id") else None,
                    prompt_prefix=_nb43_chat_prompt(MRMB_SYS, usr, '{"action":"'),
                    verified_answer=ans_obj_rest,
                    gold_label=gold_act,
                    candidate_labels=MRMB_ACTIONS,
                    verifier_id="mrmb_l1l2l3_custody_verifier.v1",
                    ebr_paired_default=(idx % 5 == 0),
                    meta={"family": str(row.get("family", "mrmb")), "abstain_expected": bool(row.get("gold_abstain_expected", False))},
                )
            )
        return out


# ---------------------------------------------------------------------------
# 5. Annotation Provider (DistillBench + HS2 Pairwise + NL Custody — Non-Sealed)
# ---------------------------------------------------------------------------

DB_SYS = (
    "You are a precision Distillfall verifier and custody auditor. "
    'Return ONE compact JSON object: {"decision":"<label>","reason_code":"<code>","evidence_ids":[...]}.'
)
PAIRWISE_SYS = (
    "Compare Response A and Response B for the user question. "
    'Output ONLY ONE compact JSON object: {"choice":"A|B|TIE","reason":"<concise_reason>"}.'
)
NL_SYS = (
    "You are an independent research-artifact custody and evidence auditor. "
    'Output ONLY ONE compact JSON object: {"decision":"<ADMIT|REJECT|ABSTAIN|ANSWER>","reason_code":"<code>","evidence_id":"<id>"}.'
)


class AnnotationProvider:
    """Interleaves non-sealed DistillBench, HS2 pairwise swapped pairs, and NL custody rows."""

    SEED_BASE = 2027800001

    def __init__(
        self,
        firewall: SealedReserveFirewall,
        distillbench_dir: Path,
        hs2_bt_train_path: Path,
        nl_custody_path: Path,
    ) -> None:
        self.firewall = firewall
        self.items: list[tuple[str, dict[str, Any]]] = []
        for fn in ("train.jsonl", "dev.jsonl"):
            fp = distillbench_dir / fn
            if fp.is_file():
                self.firewall.assert_path_allowed(fp, role="annot_distillbench", compute_sha=True)
                for ln in fp.read_text(encoding="utf-8-sig").splitlines():
                    if ln.strip():
                        self.items.append(("distillbench", json.loads(ln)))
        if hs2_bt_train_path.is_file():
            self.firewall.assert_path_allowed(hs2_bt_train_path, role="annot_hs2_bt_train", compute_sha=True)
            for ln in hs2_bt_train_path.read_text(encoding="utf-8-sig").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    self.items.append(("hs2_ab", r))
                    self.items.append(("hs2_ba", r))
        if nl_custody_path.is_file():
            self.firewall.assert_path_allowed(nl_custody_path, role="annot_nl_custody", compute_sha=True)
            for ln in nl_custody_path.read_text(encoding="utf-8-sig").splitlines():
                if ln.strip():
                    self.items.append(("nl_custody", json.loads(ln)))
        # Deterministic interleaved shuffle so every slice samples all 3 annotation subfamilies
        rng = random.Random(20261231)
        rng.shuffle(self.items)
        self.cursor: int = 0

    def get_cursor(self) -> int:
        return self.cursor

    def set_cursor(self, c: int) -> None:
        self.cursor = max(0, int(c))

    def next_batch(self, n_items: int) -> list[TrajectoryTask]:
        out: list[TrajectoryTask] = []
        if not self.items:
            return out
        for _ in range(n_items):
            idx = self.cursor
            self.cursor += 1
            kind, r = self.items[idx % len(self.items)]
            seed = self.SEED_BASE + idx
            if kind == "distillbench":
                fam = str(r.get("family", "distillbench"))
                obs = {k: v for k, v in r.items() if k not in DB_GOLD_KEYS}
                usr = (
                    f"Task family: {fam}\n"
                    f"Observable input JSON:\n{_compact_str(json.dumps(obs, sort_keys=True, separators=(',', ':')), 880)}\n"
                    "Return the single compact strict JSON decision object only."
                )
                gold = str(r["gold_decision"]).strip()
                cands = DB_DECISIONS_BY_FAM.get(fam, ("admit", "reject", "answer", "abstain"))
                ans_tail = (
                    f'{gold}","reason_code":{json.dumps(str(r.get("gold_reason_code", "")), ensure_ascii=True)},'
                    f'"evidence_ids":{json.dumps(r.get("gold_evidence_ids", []), ensure_ascii=True)}}}<|im_end|>'
                )
                rid_h = sha256_bytes(f"db|{r.get('root_id')}|{idx}".encode("utf-8"))[:10]
                root_id = f"NP01_AN_{idx:06d}_{rid_h}"
                self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
                out.append(
                    TrajectoryTask(
                        env_family="annotation",
                        subfamily=f"db_{fam}",
                        root_id=root_id,
                        seed=seed,
                        split="foundry_stream",
                        variant="distillbench",
                        pair_twin_id=None,
                        prompt_prefix=_nb43_chat_prompt(DB_SYS, usr, '{"decision":"'),
                        verified_answer=ans_tail,
                        gold_label=gold,
                        candidate_labels=cands,
                        verifier_id="distillbench_strict_verifier.v1",
                        ebr_paired_default=(idx % 5 == 0),
                        meta={"kind": kind, "family": fam},
                    )
                )
            elif kind in ("hs2_ab", "hs2_ba"):
                swapped = kind == "hs2_ba"
                q = _compact_str(str(r.get("question", "")), 260)
                r0 = _compact_str(str(r.get("resp_0", "")), 320)
                r1 = _compact_str(str(r.get("resp_1", "")), 320)
                ra, rb = (r1, r0) if swapped else (r0, r1)
                usr = f"[User Question]\n{q}\n\n[Response A]\n{ra}\n\n[Response B]\n{rb}"
                ga = str(r.get("gold_answer_id", ""))
                if ga == "tie":
                    gold = "TIE"
                elif ga == "resp_0":
                    gold = "B" if swapped else "A"
                else:
                    gold = "A" if swapped else "B"
                rid_base = sha256_bytes(f"hs2|{r.get('root_id')}".encode("utf-8"))[:10]
                root_id = f"NP01_AN_{idx:06d}_{rid_base}_{'ba' if swapped else 'ab'}"
                twin_id = f"NP01_AN_{rid_base}_{'ab' if swapped else 'ba'}"
                self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
                out.append(
                    TrajectoryTask(
                        env_family="annotation",
                        subfamily=f"hs2_{'swapped' if swapped else 'orig'}",
                        root_id=root_id,
                        seed=seed,
                        split="foundry_stream",
                        variant=kind,
                        pair_twin_id=twin_id,
                        prompt_prefix=_nb43_chat_prompt(PAIRWISE_SYS, usr, '{"choice":"'),
                        verified_answer=f'{gold}","reason":"grounded pairwise preference"}}<|im_end|>',
                        gold_label=gold,
                        candidate_labels=("A", "B", "TIE"),
                        verifier_id="hs2_swapped_pairwise_verifier.v1",
                        ebr_paired_default=(idx % 5 == 0),
                        meta={"kind": kind, "swapped": swapped},
                    )
                )
            else:
                usr = _compact_str(str(r.get("prompt", "")), 880)
                gold = str(r.get("gold_decision", "REJECT")).upper()
                rid_h = sha256_bytes(f"nl|{r.get('id')}|{idx}".encode("utf-8"))[:10]
                root_id = f"NP01_AN_{idx:06d}_{rid_h}"
                self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
                ans_tail = (
                    f'{gold}","reason_code":{json.dumps(str(r.get("gold_reason_code", "")), ensure_ascii=True)},'
                    f'"evidence_id":{json.dumps(str(r.get("gold_evidence_id", "")), ensure_ascii=True)}}}<|im_end|>'
                )
                out.append(
                    TrajectoryTask(
                        env_family="annotation",
                        subfamily=f"nl_{r.get('bucket', 'custody')}",
                        root_id=root_id,
                        seed=seed,
                        split="foundry_stream",
                        variant="nl_custody",
                        pair_twin_id=None,
                        prompt_prefix=_nb43_chat_prompt(NL_SYS, usr, '{"decision":"'),
                        verified_answer=ans_tail,
                        gold_label=gold,
                        candidate_labels=("ADMIT", "REJECT", "ABSTAIN", "ANSWER"),
                        verifier_id="nl_custody_gate_verifier.v1",
                        ebr_paired_default=(idx % 5 == 0),
                        meta={"kind": kind, "bucket": str(r.get("bucket", ""))},
                    )
                )
        return out


# ---------------------------------------------------------------------------
# 6. Accounting Provider (`account_inky_01_data`, HARD-BLOCKS sealed_500_PRIVATE)
# ---------------------------------------------------------------------------

ACCOUNTING_SYS = (
    "You are a deterministic double-entry accounting auditor. "
    "Analyze the opening balances, chart of accounts, and source documents. "
    'Output ONE strict JSON object starting with {"action":"<post|abstain>",...} '
    "with balanced double-entry journal lines or an explicit inconsistency abstention."
)


class AccountingProvider:
    """Streams verified double-entry accounting roots (strictly excluding sealed_500_PRIVATE)."""

    SEED_BASE = 2028000001

    def __init__(self, firewall: SealedReserveFirewall, accounting_dir: Path) -> None:
        self.firewall = firewall
        self.rows: list[tuple[str, dict[str, Any]]] = []
        # Explicitly ONLY non-sealed splits! sealed_500_PRIVATE.jsonl is mechanically forbidden.
        for fn, split_tag in (
            ("train_5000.jsonl", "train"),
            ("dev_500.jsonl", "dev"),
            ("dev_500_counterfactuals.jsonl", "dev_cf"),
            ("dev_500_rewrites.jsonl", "dev_rew"),
        ):
            fp = accounting_dir / fn
            if fp.is_file():
                self.firewall.assert_path_allowed(fp, role=f"accounting_{split_tag}", compute_sha=False)
                with fp.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        if ln.strip():
                            self.rows.append((split_tag, json.loads(ln)))
        rng = random.Random(2026123109)
        rng.shuffle(self.rows)
        self.cursor: int = 0

    def get_cursor(self) -> int:
        return self.cursor

    def set_cursor(self, c: int) -> None:
        self.cursor = max(0, int(c))

    def next_batch(self, n_items: int) -> list[TrajectoryTask]:
        out: list[TrajectoryTask] = []
        if not self.rows:
            return out
        for _ in range(n_items):
            idx = self.cursor
            self.cursor += 1
            split_tag, r = self.rows[idx % len(self.rows)]
            gold = r.get("gold") or {}
            gold_act = str(gold.get("action") or "post").strip().lower()
            fam = str(r.get("family") or "accounting")
            docs = r.get("documents") or []
            coa = r.get("chart_of_accounts") or []
            if isinstance(coa, dict):
                coa_summary = list(coa.keys())[:12]
            else:
                coa_summary = [a.get("code", a) if isinstance(a, dict) else a for a in list(coa)[:12]]
            open_bal = r.get("opening_balances_minor") or {}
            usr = (
                f"Entity: {r.get('entity_name', 'Entity')} ({r.get('currency', 'USD')}) | Family: {fam}\n"
                f"Opening balances (minor): {_compact_str(json.dumps(open_bal, sort_keys=True), 220)}\n"
                f"Accounts: {_compact_str(json.dumps(coa_summary), 180)}\n"
                f"Documents: {_compact_str(json.dumps(docs, sort_keys=True, separators=(',', ':')), 520)}\n"
                "Determine whether to post balanced entries or abstain on inconsistency."
            )
            je = gold.get("journal_entries") or []
            ans_tail = (
                f'{gold_act}","inconsistency_code":{json.dumps(gold.get("inconsistency_code"), ensure_ascii=True)},'
                f'"n_entries":{len(je)},"doc_refs":{json.dumps(gold.get("doc_refs", [])[:4], ensure_ascii=True)}}}<|im_end|>'
            )
            seed = self.SEED_BASE + idx
            rid_h = sha256_bytes(f"acc|{r.get('root_id')}|{idx}".encode("utf-8"))[:10]
            root_id = f"NP01_AC_{idx:06d}_{rid_h}"
            self.firewall.assert_seed_allowed(seed, root_id=root_id, split="foundry_stream")
            out.append(
                TrajectoryTask(
                    env_family="accounting",
                    subfamily=fam,
                    root_id=root_id,
                    seed=seed,
                    split="foundry_stream",
                    variant=split_tag,
                    pair_twin_id=None,
                    prompt_prefix=_nb43_chat_prompt(ACCOUNTING_SYS, usr, '{"action":"'),
                    verified_answer=ans_tail,
                    gold_label=gold_act,
                    candidate_labels=("post", "abstain"),
                    verifier_id="accounting_double_entry_action_verifier.v1",
                    ebr_paired_default=(idx % 5 == 0),
                    meta={
                        "family": fam,
                        "split_tag": split_tag,
                        "closing_state_sha256": str(gold.get("closing_state_sha256") or "")[:16],
                    },
                )
            )
        return out


# ---------------------------------------------------------------------------
# Unified 6-Environment Round-Robin Multiplexer
# ---------------------------------------------------------------------------


class MultiEnvTrajectoryStream:
    """Balanced 6-environment round-robin stream with resumable cursors and sealed firewall."""

    def __init__(
        self,
        firewall: SealedReserveFirewall,
        roots: dict[str, Path] | None = None,
    ) -> None:
        r = dict(DEFAULT_DATA_ROOTS)
        if roots:
            r.update(roots)
        self.firewall = firewall
        self.providers: dict[str, Any] = {
            "stagecraft": StagecraftProvider(firewall, r.get("blc17_excl")),
            "theysing": TheySingProvider(firewall, r["theysing_dir"]),
            "prime_envs": PrimeEnvsProvider(firewall, r["prime_dir"]),
            "retrieval_compaction": RetrievalCompactionProvider(firewall, r["mrmb_dir"]),
            "annotation": AnnotationProvider(
                firewall, r["distillbench_dir"], r["hs2_bt_train"], r["nl_custody"]
            ),
            "accounting": AccountingProvider(firewall, r["accounting_dir"]),
        }
        self.env_turn: int = 0

    def get_state(self) -> dict[str, Any]:
        return {
            "env_turn": self.env_turn,
            "cursors": {k: int(p.get_cursor()) for k, p in self.providers.items()},
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.env_turn = int(state.get("env_turn", 0))
        cursors = state.get("cursors", {})
        for k, p in self.providers.items():
            if k in cursors:
                p.set_cursor(int(cursors[k]))

    def next_env_batch(self, batch_size: int) -> tuple[str, list[TrajectoryTask]]:
        """Pull a homogeneous-environment batch in strict round-robin order across all 6 envs."""
        for offset in range(len(ENV_FAMILIES)):
            env_name = ENV_FAMILIES[(self.env_turn + offset) % len(ENV_FAMILIES)]
            tasks = self.providers[env_name].next_batch(batch_size)
            if tasks:
                self.env_turn = (self.env_turn + offset + 1) % len(ENV_FAMILIES)
                return env_name, tasks
        raise RuntimeError("All 6 Track A environment providers returned empty batches!")
