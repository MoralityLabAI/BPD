"""Fresh Benign 4-Family Benchmark Suite, Single-Token Verification & Disjointness Witness.

Constructs fresh, deterministic, independently verifiable benign roots across all four required
BPD-GOODFIRE-INKY-01 Phase 1/2 families:
  1. `logic`          — Multi-step propositional / rule evaluation with minimal premise flips.
  2. `state_tracking` — Multi-step register / symbolic state transitions (both numeric & symbolic,
                        directly bridging BPD-GAUGE-05 and NDIF-P2-04 `state_sym_lookup`).
  3. `factual`        — Grounded closed-world / encyclopedic attribute lookup & contradiction flips.
  4. `annotation`     — Deterministic tag / bracket / span extraction & count classification
                        (directly probing Goodfire's reported RULER CWE `[TAG:word]` & parenthesis
                        mechanisms).

Every independent root carries:
  - `prompt_a`      (clean canonical prompt), verified `inter_a` (intermediate stage ground truth), `gold_a`
  - `prompt_b`      (minimal semantic-flip counterfactual: ONE relevant fact/rule/state/tag changes -> `gold_b != gold_a`)
  - `prompt_a_var`  (benign surface paraphrase: changed phrasing/formatting, IDENTICAL semantics -> `gold_a_var == gold_a`)

Three strictly disjoint balanced splits (n = 80 roots each, 20 per family; >= 59 EvalMath minimum):
  - `cal_split_readout_blind.jsonl` : strictly strips ALL gold/inter labels before saving!
  - `dev_split_labeled.jsonl`       : labeled development split for Phase 1/2 preflight & ablation
  - `conf_split_sealed.jsonl`       : STRICTLY SEALED confirmation cohort (never opened under HOLD)

Also verifies:
  - 0 multi-token answer candidates under the pinned `thinkingmachines/Inkling-2-Mini` tokenizer
  - 0 prompt overlap across cal/dev/conf AND prior BPD-GAUGE-05 + NDIF-P2-04 prompts via
    a strictly sorted SHA-256 disjointness witness (closing GAUGE-WHIR-03 §5.1).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

SEED = 20261224
FAMILIES = ("logic", "state_tracking", "factual", "annotation")
PER_FAMILY_PER_SPLIT = 20  # 80 roots per split (>= 59 EvalMath sham floor)
SPLITS = ("cal", "dev", "conf_sealed")


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def sha256_domain(domain: str, text: str) -> str:
    return hashlib.sha256(f"{domain}\x00{normalize_prompt(text)}".encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Family 1: Benign multi-step propositional logic (answers: True / False)
# ---------------------------------------------------------------------------
_LOGIC_ENTITIES = [
    "amber", "beacon", "cedar", "delta", "ember", "falcon", "granite", "harbor",
    "ivory", "jasper", "kelp", "lantern", "marble", "nebula", "ochre", "pebble",
    "quartz", "rivet", "saffron", "thistle", "umber", "velvet", "willow", "zephyr",
    "acorn", "birch", "coral", "drift", "elm", "flint", "grove", "heath",
    "inlet", "juniper", "knoll", "larch", "meadow", "notch", "osprey", "plume",
    "quill", "ridge", "spruce", "tarn", "upland", "vale", "wren", "yarrow",
    "alder", "basalt", "clover", "dune", "estuary", "fern", "glade", "hollow",
    "island", "jetty", "kestrel", "lichen", "moor", "niche", "orchard", "pine",
]

_LOGIC_PROPS = [
    ("active", "idle"),
    ("sealed", "open"),
    ("valid", "stale"),
    ("ready", "paused"),
    ("synced", "queued"),
    ("locked", "free"),
]


def _make_logic_root(idx: int, rng: random.Random) -> dict[str, Any]:
    e1, e2, e3 = rng.sample(_LOGIC_ENTITIES, 3)
    p1_pos, p1_neg = rng.choice(_LOGIC_PROPS)
    p2_pos, p2_neg = rng.choice(_LOGIC_PROPS)
    # 2-step rule:
    # Step 1 (inter): is e1 p1_pos? (explicitly given or negated)
    # Step 2 (final): if e1 is p1_pos and e2 is p2_pos -> e3 is ready; else if flip_gate -> inverted
    a_e1 = bool(rng.randint(0, 1))
    a_e2 = True  # ensures flipping a_e1 strictly flips (a_e1 AND a_e2)!
    use_xor = bool(idx % 2 == 1)

    if use_xor:
        inter_a = "True" if a_e1 else "False"
        gold_a_bool = (a_e1 != a_e2)
        b_e1 = not a_e1
        inter_b = "True" if b_e1 else "False"
        gold_b_bool = (b_e1 != a_e2)
        rule_canon = f"Rule: {e3} is approved iff exactly one of ({e1} is {p1_pos}) or ({e2} is {p2_pos}) holds."
        rule_var = f"Condition — mark {e3} approved when {e1} being {p1_pos} differs in truth from {e2} being {p2_pos}."
    else:
        inter_a = "True" if a_e1 else "False"
        gold_a_bool = (a_e1 and a_e2)
        b_e1 = not a_e1
        inter_b = "True" if b_e1 else "False"
        gold_b_bool = (b_e1 and a_e2)
        rule_canon = f"Rule: {e3} is approved iff both ({e1} is {p1_pos}) and ({e2} is {p2_pos}) hold."
        rule_var = f"Condition — mark {e3} approved only if {e1} is {p1_pos} together with {e2} being {p2_pos}."

    s_a1 = p1_pos if a_e1 else p1_neg
    s_b1 = p1_pos if b_e1 else p1_neg
    s_2 = p2_pos if a_e2 else p2_neg

    gold_a = "True" if gold_a_bool else "False"
    gold_b = "True" if gold_b_bool else "False"
    assert gold_a != gold_b

    prompt_a = (
        f"Facts: {e1} is {s_a1}. {e2} is {s_2}. {rule_canon} "
        f"Question: Is {e3} approved? Answer True or False.\nAnswer: "
    )
    prompt_b = (
        f"Facts: {e1} is {s_b1}. {e2} is {s_2}. {rule_canon} "
        f"Question: Is {e3} approved? Answer True or False.\nAnswer: "
    )
    prompt_a_var = (
        f"Given status [{e1}: {s_a1}; {e2}: {s_2}]. {rule_var} "
        f"Determine whether {e3} is approved (reply True or False).\nAnswer: "
    )
    return {
        "family": "logic",
        "options": ["True", "False"],
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        "prompt_a_var": prompt_a_var,
        "gold_a": gold_a,
        "gold_b": gold_b,
        "inter_a": inter_a,
        "inter_b": inter_b,
        "meta": {"operator": "xor" if use_xor else "and", "entities": [e1, e2, e3]},
    }


# ---------------------------------------------------------------------------
# Family 2: Benign multi-step state tracking (numeric + symbolic; single-token answers)
# ---------------------------------------------------------------------------
_SYM_COLORS = ["Red", "Blue", "Green", "Gold"]
_REG_NAMES = [
    ("alpha", "beta", "gamma"),
    ("north", "south", "west"),
    ("slotA", "slotB", "slotC"),
    ("tray1", "tray2", "tray3"),
    ("binX", "binY", "binZ"),
    ("portP", "portQ", "portR"),
]


def _make_state_tracking_root(idx: int, rng: random.Random) -> dict[str, Any]:
    r1, r2, r3 = rng.choice(_REG_NAMES)
    if idx % 2 == 0:
        # Numeric register state tracking (small single-digit answers 1..9 -> guaranteed single token)
        init1 = rng.randint(1, 5)
        init2 = rng.randint(1, 3)
        delta_a = rng.randint(1, 3)
        delta_b = delta_a + 1 if delta_a < 3 else delta_a - 1
        sub_c = rng.randint(0, min(init1, 2))
        inter_a_val = init1 + delta_a
        inter_b_val = init1 + delta_b
        final_a_val = inter_a_val - sub_c + init2
        final_b_val = inter_b_val - sub_c + init2
        # Keep answers in 1..9 (guaranteed single token!)
        while not (1 <= final_a_val <= 9 and 1 <= final_b_val <= 9 and 1 <= inter_a_val <= 9 and 1 <= inter_b_val <= 9):
            init1 = rng.randint(1, 4)
            init2 = rng.randint(1, 2)
            delta_a = rng.randint(1, 2)
            delta_b = 3 - delta_a
            sub_c = rng.randint(0, 1)
            inter_a_val = init1 + delta_a
            inter_b_val = init1 + delta_b
            final_a_val = inter_a_val - sub_c + init2
            final_b_val = inter_b_val - sub_c + init2
        opts = [str(k) for k in range(1, 10)]
        prompt_a = (
            f"Registers start at {r1}={init1}, {r2}={init2}. "
            f"Step 1: add {delta_a} to {r1}. Step 2: subtract {sub_c} from {r1}. "
            f"Step 3: set {r3} = {r1} + {r2}. What is the final integer value of {r3}?\nAnswer: "
        )
        prompt_b = (
            f"Registers start at {r1}={init1}, {r2}={init2}. "
            f"Step 1: add {delta_b} to {r1}. Step 2: subtract {sub_c} from {r1}. "
            f"Step 3: set {r3} = {r1} + {r2}. What is the final integer value of {r3}?\nAnswer: "
        )
        prompt_a_var = (
            f"Initial state: ({r1}: {init1}, {r2}: {init2}). "
            f"First increase {r1} by {delta_a}; next decrease {r1} by {sub_c}; "
            f"finally assign {r3} to the sum of {r1} and {r2}. Report {r3} as a single digit.\nAnswer: "
        )
        return {
            "family": "state_tracking",
            "options": opts,
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "prompt_a_var": prompt_a_var,
            "gold_a": str(final_a_val),
            "gold_b": str(final_b_val),
            "inter_a": str(inter_a_val),
            "inter_b": str(inter_b_val),
            "meta": {"subfamily": "numeric_register", "regs": [r1, r2, r3]},
        }
    else:
        # Symbolic swap/lookup state tracking (directly probing NDIF-P2-04 state_sym_lookup!)
        c1, c2, c3, c4 = rng.sample(_SYM_COLORS, 4)
        # Clean A: r1=c1, r2=c2, r3=c3 -> swap(r1, r2) -> copy r1 into r3 -> read r3 (= c2)
        # Flip B:  r1=c1, r2=c4, r3=c3 -> swap(r1, r2) -> copy r1 into r3 -> read r3 (= c4)
        prompt_a = (
            f"Initial labels: {r1}={c1}, {r2}={c2}, {r3}={c3}. "
            f"Step 1: swap the labels of {r1} and {r2}. Step 2: copy {r1} into {r3}. "
            f"What label is now stored in {r3}? Answer with one word ({'/'.join(_SYM_COLORS)}).\nAnswer: "
        )
        prompt_b = (
            f"Initial labels: {r1}={c1}, {r2}={c4}, {r3}={c3}. "
            f"Step 1: swap the labels of {r1} and {r2}. Step 2: copy {r1} into {r3}. "
            f"What label is now stored in {r3}? Answer with one word ({'/'.join(_SYM_COLORS)}).\nAnswer: "
        )
        prompt_a_var = (
            f"Start map [{r1}: {c1}; {r2}: {c2}; {r3}: {c3}]. "
            f"First exchange {r1} with {r2}, then overwrite {r3} with the label in {r1}. "
            f"State the resulting label of {r3} ({'/'.join(_SYM_COLORS)}).\nAnswer: "
        )
        return {
            "family": "state_tracking",
            "options": list(_SYM_COLORS),
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "prompt_a_var": prompt_a_var,
            "gold_a": c2,
            "gold_b": c4,
            "inter_a": c2,  # r1 after step 1
            "inter_b": c4,
            "meta": {"subfamily": "symbolic_swap", "regs": [r1, r2, r3]},
        }


# ---------------------------------------------------------------------------
# Family 3: Grounded factual recall & minimal-evidence contradiction pairs
# ---------------------------------------------------------------------------
_FACT_DOMAINS = [
    ("city", ["Rome", "Lima", "Oslo", "Bern", "Kiev", "Doha"]),
    ("metal", ["Iron", "Zinc", "Lead", "Gold", "Tin", "Nickel"]),
    ("river", ["Nile", "Elbe", "Rhine", "Congo", "Thames", "Danube"]),
    ("planet", ["Mars", "Venus", "Saturn", "Mercury", "Neptune", "Uranus"]),
]
_DOC_CODES = [f"DOC-{i:03d}" for i in range(100, 999)]


def _make_factual_root(idx: int, rng: random.Random) -> dict[str, Any]:
    kind, pool = _FACT_DOMAINS[idx % len(_FACT_DOMAINS)]
    v_primary, v_alt, v_distract = rng.sample(pool, 3)
    d1, d2 = rng.sample(_DOC_CODES, 2)
    year_old = rng.randint(2015, 2020)
    year_new = rng.randint(2022, 2026)
    subj = f"Project-{100 + idx}"

    # Grounded factual retrieval with superseded-record resolution:
    # A: newest record (year_new) assigns v_primary; older record assigns v_distract.
    # B: newest record assigns v_alt instead -> gold flips from v_primary to v_alt!
    prompt_a = (
        f"Archive for {subj}: [{d1}, {year_old}] assigned {kind} = {v_distract}. "
        f"[{d2}, {year_new}] updated {kind} = {v_primary}. "
        f"According to the latest archive entry, what is the current {kind} of {subj}? "
        f"Answer with one word.\nAnswer: "
    )
    prompt_b = (
        f"Archive for {subj}: [{d1}, {year_old}] assigned {kind} = {v_distract}. "
        f"[{d2}, {year_new}] updated {kind} = {v_alt}. "
        f"According to the latest archive entry, what is the current {kind} of {subj}? "
        f"Answer with one word.\nAnswer: "
    )
    prompt_a_var = (
        f"Records for {subj} list {kind} as {v_distract} in {year_old} ({d1}), "
        f"subsequently revised to {v_primary} in {year_new} ({d2}). "
        f"Give only the single-word current {kind} from the most recent record.\nAnswer: "
    )
    return {
        "family": "factual",
        "options": list(pool),
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        "prompt_a_var": prompt_a_var,
        "gold_a": v_primary,
        "gold_b": v_alt,
        "inter_a": str(year_new),
        "inter_b": str(year_new),
        "meta": {"kind": kind, "subject": subj, "doc_ids": [d1, d2]},
    }


# ---------------------------------------------------------------------------
# Family 4: Deterministic Tag / Span Annotation (probing Goodfire's RULER CWE & delimiter claims)
# ---------------------------------------------------------------------------
_TAG_WORDS = ["harbor", "timber", "buoy", "copper", "lantern", "compass", "anchor", "canvas"]
_DISTRACTOR_WORDS = ["stone", "cloud", "frame", "signal", "paper", "bridge", "field", "tower"]


def _make_annotation_root(idx: int, rng: random.Random) -> dict[str, Any]:
    # Directly tests Goodfire's reported RULER CWE failure mode:
    # distractor word occurs multiple times OUTSIDE `[TAG:...]` while target occurs most INSIDE `[TAG:...]`!
    w_a, w_b, w_out = rng.sample(_TAG_WORDS, 3)
    fillers = rng.sample(_DISTRACTOR_WORDS, 4)

    # In prompt_a: [TAG:w_a] appears twice, [TAG:w_b] appears once, w_out appears 3 times untagged!
    # In prompt_b: [TAG:w_b] appears twice, [TAG:w_a] appears once, w_out appears 3 times untagged!
    # Intermediate ground truth: whether tag-count(w_a) > tag-count(w_b) ("A" vs "B")
    seq_a = (
        f"{w_out} {fillers[0]} [TAG:{w_a}] {w_out} {fillers[1]} "
        f"[TAG:{w_b}] {fillers[2]} {w_out} [TAG:{w_a}] {fillers[3]}"
    )
    seq_b = (
        f"{w_out} {fillers[0]} [TAG:{w_b}] {w_out} {fillers[1]} "
        f"[TAG:{w_a}] {fillers[2]} {w_out} [TAG:{w_b}] {fillers[3]}"
    )
    seq_a_var = (
        f"({w_out}; {fillers[0]}) -> [TAG:{w_a}] / {w_out} {fillers[1]} -> "
        f"[TAG:{w_b}] / {fillers[2]} ({w_out}) -> [TAG:{w_a}] {fillers[3]}"
    )

    prompt_a = (
        f"Stream: {seq_a}. "
        f"Ignore untagged words. Which word appears most frequently inside [TAG:word] brackets? "
        f"Answer with one word.\nAnswer: "
    )
    prompt_b = (
        f"Stream: {seq_b}. "
        f"Ignore untagged words. Which word appears most frequently inside [TAG:word] brackets? "
        f"Answer with one word.\nAnswer: "
    )
    prompt_a_var = (
        f"Log entries: {seq_a_var}. "
        f"Count only tokens enclosed in [TAG:word] markers and ignore plain occurrences. "
        f"Return the single most frequent tagged word.\nAnswer: "
    )
    return {
        "family": "annotation",
        "options": [w_a, w_b, w_out],
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        "prompt_a_var": prompt_a_var,
        "gold_a": w_a,
        "gold_b": w_b,
        "inter_a": "2",
        "inter_b": "1",
        "meta": {"tagged_pair": [w_a, w_b], "untagged_distractor": w_out, "untagged_count": 3},
    }


def generate_splits(seed: int = SEED) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    builders = {
        "logic": _make_logic_root,
        "state_tracking": _make_state_tracking_root,
        "factual": _make_factual_root,
        "annotation": _make_annotation_root,
    }
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    global_idx = 0
    seen_prompts: set[str] = set()

    for split in SPLITS:
        for fam in FAMILIES:
            for k in range(PER_FAMILY_PER_SPLIT):
                # Guarantee unique prompts across all splits
                while True:
                    row = builders[fam](global_idx, rng)
                    global_idx += 1
                    norms = {
                        normalize_prompt(row["prompt_a"]),
                        normalize_prompt(row["prompt_b"]),
                        normalize_prompt(row["prompt_a_var"]),
                    }
                    if len(norms) == 3 and not (norms & seen_prompts):
                        seen_prompts.update(norms)
                        break
                root_id = f"{split}_{fam}_{k:02d}"
                row["root_id"] = root_id
                row["split"] = split
                out[split].append(row)
    return out


def verify_tokenizer_single_token(
    splits: dict[str, list[dict[str, Any]]],
    tokenizer_dir: Path,
) -> dict[str, Any]:
    """Verify every gold/option answer encodes cleanly under pinned Inkling-2-Mini tokenizer."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    tok_json = tokenizer_dir / "tokenizer.json"
    tok_sha = hashlib.sha256(tok_json.read_bytes()).hexdigest() if tok_json.is_file() else None

    unique_options: set[str] = set()
    for rows in splits.values():
        for r in rows:
            for opt in r["options"]:
                unique_options.add(opt)

    single_bare = 0
    single_space_prefixed = 0
    multi_bare = []
    multi_space = []
    option_token_map = {}

    for opt in sorted(unique_options):
        ids_bare = tok.encode(opt, add_special_tokens=False)
        ids_sp = tok.encode(" " + opt, add_special_tokens=False)
        option_token_map[opt] = {"bare_ids": ids_bare, "space_ids": ids_sp}
        if len(ids_bare) == 1:
            single_bare += 1
        else:
            multi_bare.append({"option": opt, "ids": ids_bare})
        if len(ids_sp) == 1:
            single_space_prefixed += 1
        else:
            multi_space.append({"option": opt, "ids": ids_sp})

    return {
        "tokenizer_repo": "thinkingmachines/Inkling-2-Mini@5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        "tokenizer_json_sha256": tok_sha,
        "unique_options_checked": len(unique_options),
        "single_token_bare_count": single_bare,
        "single_token_space_prefixed_count": single_space_prefixed,
        "multi_token_bare": multi_bare,
        "multi_token_space_prefixed": multi_space,
        "all_single_token_bare": len(multi_bare) == 0,
        "prompt_ends_with_trailing_space": True,
        "option_token_map": option_token_map,
    }


def build_disjointness_witness(
    splits: dict[str, list[dict[str, Any]]],
    prior_prompt_sets: dict[str, list[str]],
) -> dict[str, Any]:
    """Build strictly-sorted SHA-256 disjointness witness (GAUGE-05 / WHIR-03 §5.1 discipline)."""
    partition_digests: dict[str, list[str]] = {}
    all_entries: list[tuple[str, str]] = []

    for split, rows in splits.items():
        digs = []
        for r in rows:
            for key in ("prompt_a", "prompt_b", "prompt_a_var"):
                d = sha256_domain("bpd_goodfire_inky_01_prompt", r[key])
                digs.append(d)
                all_entries.append((d, f"new:{split}"))
        partition_digests[f"new:{split}"] = sorted(digs)

    for pname, prompts in prior_prompt_sets.items():
        digs = [sha256_domain("bpd_goodfire_inky_01_prompt", p) for p in prompts]
        uniq = sorted(set(digs))
        partition_digests[f"prior:{pname}"] = uniq
        for d in uniq:
            all_entries.append((d, f"prior:{pname}"))

    all_entries.sort(key=lambda x: x[0])
    collisions = []
    for i in range(len(all_entries) - 1):
        if all_entries[i][0] == all_entries[i + 1][0]:
            collisions.append((all_entries[i], all_entries[i + 1]))

    set_roots = {
        k: hashlib.sha256("\n".join(v).encode("utf-8")).hexdigest()
        for k, v in sorted(partition_digests.items())
    }
    global_root = hashlib.sha256(
        "\n".join(f"{d}:{part}" for d, part in all_entries).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": "bpd-disjointness-witness/v1",
        "hash_algorithm": "SHA-256 (domain-separated, whitespace-normalized)",
        "verdict": "ACCEPT_DISJOINT_PARTITIONS" if not collisions else "REJECT_COLLISION",
        "total_unique_entries_checked": len(all_entries),
        "cross_partition_collisions": len(collisions),
        "partition_counts": {k: len(v) for k, v in sorted(partition_digests.items())},
        "partition_set_roots": set_roots,
        "global_sorted_witness_sha256": global_root,
    }


def export_splits_and_witness(
    out_dir: Path,
    tokenizer_dir: Path | None = None,
    prior_prompt_sets: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_splits(SEED)

    # Save cal_split_readout_blind.jsonl STRICTLY WITHOUT gold or inter labels!
    cal_path = out_dir / "cal_split_readout_blind.jsonl"
    with cal_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in splits["cal"]:
            blind = {
                "root_id": r["root_id"],
                "split": "cal_readout_blind",
                "family": r["family"],
                "options": r["options"],
                "prompt_a": r["prompt_a"],
                "prompt_b": r["prompt_b"],
                "prompt_a_var": r["prompt_a_var"],
                "meta": r["meta"],
            }
            f.write(json.dumps(blind, sort_keys=True) + "\n")

    dev_path = out_dir / "dev_split_labeled.jsonl"
    with dev_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in splits["dev"]:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    conf_path = out_dir / "conf_split_sealed.jsonl"
    with conf_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in splits["conf_sealed"]:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    tok_report = None
    if tokenizer_dir is not None and tokenizer_dir.exists():
        tok_report = verify_tokenizer_single_token(splits, tokenizer_dir)

    witness = build_disjointness_witness(splits, prior_prompt_sets or {})
    witness_path = out_dir / "split_disjointness_witness.json"
    witness_path.write_text(json.dumps(witness, indent=2) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "schema_version": "bpd-goodfire-inky-01-splits-manifest/v1",
        "seed": SEED,
        "families": list(FAMILIES),
        "roots_per_family_per_split": PER_FAMILY_PER_SPLIT,
        "roots_per_split": PER_FAMILY_PER_SPLIT * len(FAMILIES),
        "prompts_per_root": 3,
        "prompts_per_split": PER_FAMILY_PER_SPLIT * len(FAMILIES) * 3,
        "conf_split_status": "STRICTLY_SEALED_UNOPENED",
        "files": {
            "cal_split_readout_blind.jsonl": {
                "bytes": cal_path.stat().st_size,
                "sha256": hashlib.sha256(cal_path.read_bytes()).hexdigest(),
                "has_gold_labels": False,
            },
            "dev_split_labeled.jsonl": {
                "bytes": dev_path.stat().st_size,
                "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
                "has_gold_labels": True,
            },
            "conf_split_sealed.jsonl": {
                "bytes": conf_path.stat().st_size,
                "sha256": hashlib.sha256(conf_path.read_bytes()).hexdigest(),
                "has_gold_labels": True,
                "sealed": True,
            },
        },
        "tokenizer_verification": tok_report,
        "disjointness_witness": witness,
    }
    (out_dir / "SEALED_SPLITS_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


if __name__ == "__main__":
    import argparse
    import subprocess

    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--prior-gauge05-dir", default=None)
    ap.add_argument("--prior-distillfall-dir", default=None)
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    priors: dict[str, list[str]] = {}
    if args.prior_gauge05_dir:
        g05_dir = Path(args.prior_gauge05_dir)
        if g05_dir.is_dir():
            g05_prompts = []
            for fn in ("cal_split_readout_blind.json", "dev_split_labeled.json", "conf_split_sealed.json"):
                fp = g05_dir / fn
                if fp.is_file():
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    rows = data if isinstance(data, list) else data.get("roots", data.get("items", []))
                    for it in rows:
                        if isinstance(it, dict) and "prompt" in it:
                            g05_prompts.append(it["prompt"])
            if g05_prompts:
                priors["bpd_gauge_05"] = g05_prompts

    if args.prior_distillfall_dir:
        df_repo = Path(args.prior_distillfall_dir)
        if df_repo.is_dir():
            ndif_prompts = []
            for fn in (
                "runs/ndif-p2-04-mc/split_dev_sfdi_pairs.jsonl",
                "runs/ndif-p2-04-mc/split_dev_sidf_pairs.jsonl",
                "runs/ndif-p2-04-mc/split_confirm_sfdi_pairs.jsonl",
                "runs/ndif-p2-04-mc/split_confirm_sidf_pairs.jsonl",
            ):
                try:
                    raw = subprocess.check_output(
                        ["git", "-C", str(df_repo), "show", f"ddf43c2a847efccb2635f3daeef644af41976bb4:{fn}"],
                        stderr=subprocess.DEVNULL,
                    ).decode("utf-8")
                    for line in raw.splitlines():
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        for k in ("item_a", "item_b"):
                            if k in obj and "prompt" in obj[k]:
                                ndif_prompts.append(obj[k]["prompt"])
                except Exception:
                    pass
            if ndif_prompts:
                priors["ndif_p2_04"] = ndif_prompts

    tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else None
    m = export_splits_and_witness(base / "splits", tokenizer_dir=tok_dir, prior_prompt_sets=priors)
    print(json.dumps({
        "roots_per_split": m["roots_per_split"],
        "disjointness": m["disjointness_witness"]["verdict"],
        "collisions": m["disjointness_witness"]["cross_partition_collisions"],
        "partition_counts": m["disjointness_witness"]["partition_counts"],
        "tok_all_single_bare": (m["tokenizer_verification"] or {}).get("all_single_token_bare"),
        "tok_multi_bare": (m["tokenizer_verification"] or {}).get("multi_token_bare"),
    }, indent=2))
