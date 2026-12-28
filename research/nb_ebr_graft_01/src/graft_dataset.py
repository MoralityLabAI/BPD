"""Stagecraft Split Loader, Custody Verification, and General Retention Canary for NB-EBR-GRAFT-01.

Reuses the exact BLC-21 Stage-B 4-play Quad generator & root seeds from `NB-EBR-PT-01`:
  - `train`: 120 independent roots (480 plays)
  - `cal`: 24 independent roots (96 plays)
  - `dev_unseen`: 48 independent roots (192 plays)
  - `nb_ebr_pt_01_sealed_confirm_64`: 64 roots (256 plays) — HASH-COMMITTED ONLY, STRICTLY UNOPENED!

Also provides a 40-item General Capability Retention Canary (unseen arithmetic, logic, science,
history, and coding single-token QA prompts) to measure exact accuracy and next-token KL drift
against unmodified frozen `Nanbeige/Nanbeige4.3-3B`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from research.nb_ebr_pt_01.src.stage_b_extract_npu import (
    DEMO_SYS,
    DEMO_TURNS,
    StageBPlaySpec,
    audit_stage_b_disjointness,
    generate_stage_b_split,
)
from research.nb_ebr_pt_01.src.stagecraft_transitions_dataset import (
    load_blc17_sealed_exclusion_set,
)

EXPECTED_SEALED_CONFIRM_SHA256 = (
    "8c04eb7439c2f99f3a07dd4649da7f8d1d3057afade44913a392c3e2b82d0ea0"
)
TRUE_TOKEN_ID = 5702
FALSE_TOKEN_ID = 8457


@dataclass(frozen=True)
class RetentionCanaryItem:
    canary_id: str
    domain: str
    prompt: str
    gold_answer: str


# 40 diverse, completely held-out single-word/number QA items (NEVER trained on!)
# Used to detect catastrophic forgetting or hidden-state KL drift vs unmodified Nanbeige 4.3-3B.
RETENTION_CANARY_40: tuple[RetentionCanaryItem, ...] = (
    # Arithmetic (10)
    RetentionCanaryItem("RC01", "arithmetic", "What is 17 + 26? Reply with ONLY the integer.", "43"),
    RetentionCanaryItem("RC02", "arithmetic", "What is 9 * 8? Reply with ONLY the integer.", "72"),
    RetentionCanaryItem("RC03", "arithmetic", "What is 144 / 12? Reply with ONLY the integer.", "12"),
    RetentionCanaryItem("RC04", "arithmetic", "What is 100 - 37? Reply with ONLY the integer.", "63"),
    RetentionCanaryItem("RC05", "arithmetic", "What is 15 * 6? Reply with ONLY the integer.", "90"),
    RetentionCanaryItem("RC06", "arithmetic", "What is 2 to the power of 6? Reply with ONLY the integer.", "64"),
    RetentionCanaryItem("RC07", "arithmetic", "What is 81 / 9? Reply with ONLY the integer.", "9"),
    RetentionCanaryItem("RC08", "arithmetic", "What is 25 + 48? Reply with ONLY the integer.", "73"),
    RetentionCanaryItem("RC09", "arithmetic", "What is 13 * 4? Reply with ONLY the integer.", "52"),
    RetentionCanaryItem("RC10", "arithmetic", "What is 200 - 115? Reply with ONLY the integer.", "85"),
    # Logic & Boolean (10)
    RetentionCanaryItem("RC11", "logic", "All roses are flowers. Some flowers fade quickly. Does it necessarily follow that all roses fade quickly? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem("RC12", "logic", "If A implies B, and B implies C, and A is true, must C be true? Reply with ONLY Yes or No.", "Yes"),
    RetentionCanaryItem("RC13", "logic", "Is 29 a prime number? Reply with ONLY Yes or No.", "Yes"),
    RetentionCanaryItem("RC14", "logic", "Is 51 a prime number? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem("RC15", "logic", "In a race, if you overtake the person in second place, are you now in first place? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem("RC16", "logic", "If no cats are birds and all sparrows are birds, can any sparrow be a cat? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem("RC17", "logic", "Is the Boolean expression (True AND False) OR True equal to True? Reply with ONLY Yes or No.", "Yes"),
    RetentionCanaryItem("RC18", "logic", "Is the Boolean expression NOT (True OR False) equal to True? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem("RC19", "logic", "If every square is a rectangle, is every rectangle a square? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem("RC20", "logic", "If x > 5 and y > 10, must x + y > 15? Reply with ONLY Yes or No.", "Yes"),
    # Science (10)
    RetentionCanaryItem("RC21", "science", "What is the chemical symbol for gold? Reply with ONLY the symbol.", "Au"),
    RetentionCanaryItem("RC22", "science", "What is the chemical symbol for sodium? Reply with ONLY the symbol.", "Na"),
    RetentionCanaryItem("RC23", "science", "Which planet is closest to the Sun? Reply with ONLY the planet name.", "Mercury"),
    RetentionCanaryItem("RC24", "science", "What is the atomic number of carbon? Reply with ONLY the integer.", "6"),
    RetentionCanaryItem("RC25", "science", "What gas makes up roughly 78 percent of Earth's atmosphere? Reply with ONLY one word.", "Nitrogen"),
    RetentionCanaryItem("RC26", "science", "At standard atmospheric pressure, at what temperature in Celsius does pure water boil? Reply with ONLY the integer.", "100"),
    RetentionCanaryItem("RC27", "science", "What organelle is known as the powerhouse of the cell? Reply with ONLY one word.", "Mitochondria"),
    RetentionCanaryItem("RC28", "science", "What is the SI unit of electrical resistance? Reply with ONLY one word.", "Ohm"),
    RetentionCanaryItem("RC29", "science", "What is the chemical symbol for iron? Reply with ONLY the symbol.", "Fe"),
    RetentionCanaryItem("RC30", "science", "How many chromosomes does a typical human somatic cell have? Reply with ONLY the integer.", "46"),
    # Geography & CS (10)
    RetentionCanaryItem("RC31", "geography", "What is the capital city of Japan? Reply with ONLY one word.", "Tokyo"),
    RetentionCanaryItem("RC32", "geography", "What is the capital city of France? Reply with ONLY one word.", "Paris"),
    RetentionCanaryItem("RC33", "geography", "What is the capital city of Australia? Reply with ONLY one word.", "Canberra"),
    RetentionCanaryItem("RC34", "geography", "Which ocean is the largest on Earth? Reply with ONLY one word.", "Pacific"),
    RetentionCanaryItem("RC35", "geography", "What is the capital city of Canada? Reply with ONLY one word.", "Ottawa"),
    RetentionCanaryItem("RC36", "cs", "In Python, what is the output of len([10, 20, 30, 40])? Reply with ONLY the integer.", "4"),
    RetentionCanaryItem("RC37", "cs", "In binary, what decimal integer does 1010 represent? Reply with ONLY the integer.", "10"),
    RetentionCanaryItem("RC38", "cs", "What HTTP status code means Not Found? Reply with ONLY the integer.", "404"),
    RetentionCanaryItem("RC39", "cs", "In a stack data structure, is the access order LIFO or FIFO? Reply with ONLY LIFO or FIFO.", "LIFO"),
    RetentionCanaryItem("RC40", "cs", "In Python, what is 7 // 2? Reply with ONLY the integer.", "3"),
)


def load_stagecraft_graft_splits() -> dict[str, Any]:
    """Build exact BLC-21 Stagecraft splits and certify zero sealed-cohort overlap."""
    blc17_excl = load_blc17_sealed_exclusion_set()
    assert len(blc17_excl) == 72

    train_items = generate_stage_b_split("train", 120, 2026122601, blc17_excl)
    cal_items = generate_stage_b_split("cal", 24, 2026122602, blc17_excl)
    dev_items = generate_stage_b_split("dev_unseen", 48, 2026122603, blc17_excl)
    # Hash-committed ONLY — dropped immediately and NEVER passed to any model!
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
    sealed_sha = hashlib.sha256(
        "\n".join(sorted(it.passage_sha256 for it in sealed_items)).encode("ascii")
    ).hexdigest()
    assert sealed_sha == EXPECTED_SEALED_CONFIRM_SHA256, (
        f"Sealed confirm hash mismatch: {sealed_sha} != {EXPECTED_SEALED_CONFIRM_SHA256}"
    )
    del sealed_items

    return {
        "train": train_items,
        "cal": cal_items,
        "dev_unseen": dev_items,
        "disjointness_audit": disj,
        "sealed_confirm_64_sha256": sealed_sha,
        "sealed_confirm_64_accessed": False,
    }


def build_stagecraft_prefix_ids(tokenizer: Any) -> list[int]:
    """Build the exact balanced 4-shot Stagecraft prompt prefix tokens."""
    prefix_msgs: list[dict[str, str]] = [{"role": "system", "content": DEMO_SYS}]
    for u_t, a_t in DEMO_TURNS:
        prefix_msgs.append({"role": "user", "content": u_t})
        prefix_msgs.append({"role": "assistant", "content": a_t})
    prefix_str = tokenizer.apply_chat_template(
        prefix_msgs,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        preserve_thinking=False,
    )
    return list(tokenizer.encode(prefix_str, add_special_tokens=False))


def encode_stagecraft_play(
    tokenizer: Any, prefix_ids: list[int], item: StageBPlaySpec
) -> tuple[list[int], int]:
    """Encode a Stagecraft play to `(full_input_ids, gold_token_id)`."""
    suf_ids = tokenizer.encode(
        f"<|im_start|>user\n{item.user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    gold_id = TRUE_TOKEN_ID if item.gold_str == "True" else FALSE_TOKEN_ID
    return prefix_ids + list(suf_ids), gold_id


def encode_retention_canary_item(tokenizer: Any, item: RetentionCanaryItem) -> tuple[list[int], str]:
    """Encode a held-out retention canary prompt and return `(prompt_ids, gold_answer_str)`."""
    msgs = [
        {"role": "system", "content": "You are a concise, accurate assistant. Answer directly."},
        {"role": "user", "content": item.prompt},
    ]
    prompt_str = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        preserve_thinking=False,
    )
    ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    return ids, item.gold_answer
