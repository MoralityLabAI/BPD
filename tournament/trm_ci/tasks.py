"""Fresh development cases for the bounded native TRM tournament.

The old gym modules remain frozen. This adapter uses their exact task oracles,
DT03's canonical Sudoku groups, public ARC demonstrations, and reachable story
policy. Case IDs identify generated instances; group IDs identify dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import random
from typing import Any, Iterable

import torch

from mechinterp.bpd.experiments.depth_steering_gym.dt03_tasks import (
    ARC_END,
    arc_demo_tokens,
    native_arc_query_positions,
    public_reachable_policy,
    sudoku4_canonical,
)
from mechinterp.bpd.experiments.depth_steering_gym.worlds import (
    HiddenEndingWorld,
    arc_analogue,
    sudoku4,
)


NAMESPACE = "bpd-trm-tournament-20261205-v1"
TASKS = ("sudoku4", "arc_style", "storyworld")
SPLITS = ("train", "discovery", "eval")
CLASS_OFFSET = 2
STORY_HORIZON = 12
ARC_TRAIN_PROGRAMS = ("flip_h", "recolor_1_2")
ARC_EVAL_PROGRAMS = ("rotate_180", "fill_zero")
SUDOKU_BUCKETS = {"train": (0, 1, 2, 3, 4, 5), "discovery": (6, 7), "eval": (8, 9)}
TASK_SPECS = {
    "sudoku4": {"seq_len": 16, "n_classes": 4, "query_positions": tuple(range(16))},
    "arc_style": {"seq_len": 127, "n_classes": 4,
                  "query_positions": native_arc_query_positions(3)},
    "storyworld": {"seq_len": 16, "n_classes": len(HiddenEndingWorld.ACTIONS),
                   "query_positions": (0,)},
}


def _sha(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def fresh_seed(task: str, seed: int, split: str, index: int, role: str = "case") -> int:
    """Derive a large local RNG seed without visiting an old cohort's files."""
    raw = f"{NAMESPACE}|{task}|{seed}|{split}|{index}|{role}"
    return int(_sha(raw)[:16], 16) | (1 << 63)


@dataclass(frozen=True)
class TaskBatch:
    inputs: torch.Tensor
    gold: torch.Tensor
    query_positions: tuple[int, ...]
    blank_mask: torch.Tensor
    case_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    task: str = ""
    split: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.inputs.ndim != 2 or self.inputs.dtype != torch.long:
            raise ValueError("inputs must be an N by L LongTensor")
        if self.gold.ndim != 2 or self.gold.dtype != torch.long:
            raise ValueError("gold must be an N by Q LongTensor")
        n, length = self.inputs.shape
        if n < 1 or self.gold.shape != (n, len(self.query_positions)):
            raise ValueError("input and query dimensions disagree")
        if self.blank_mask.dtype != torch.bool or self.blank_mask.shape != self.gold.shape:
            raise ValueError("blank_mask must be a boolean N by Q tensor")
        if len(self.case_ids) != n or len(self.group_ids) != n:
            raise ValueError("each case needs a case ID and group ID")
        if len(set(self.case_ids)) != n:
            raise ValueError("case IDs within a batch must be unique")
        if not self.query_positions or len(set(self.query_positions)) != len(self.query_positions):
            raise ValueError("query positions must be nonempty and unique")
        if any(type(p) is not int or p < 0 or p >= length for p in self.query_positions):
            raise ValueError("query position outside input tokens")
        if bool(((self.inputs < 0) | (self.inputs > 10)).any()):
            raise ValueError("input token outside the native 11-token vocabulary")
        if bool((self.gold < 0).any()):
            raise ValueError("task labels must be zero based")
        if self.task:
            if self.task not in TASKS:
                raise ValueError("unknown task")
            spec = TASK_SPECS[self.task]
            if length != spec["seq_len"] or self.query_positions != spec["query_positions"]:
                raise ValueError("batch geometry disagrees with task")
            if bool((self.gold >= spec["n_classes"]).any()):
                raise ValueError("task label outside declared class support")
        if self.split and self.split not in SPLITS:
            raise ValueError("unknown split")

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def select(self, indices: Iterable[int]) -> "TaskBatch":
        chosen = tuple(int(i) for i in indices)
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError("selection must contain distinct case indices")
        if min(chosen) < 0 or max(chosen) >= len(self):
            raise IndexError("case selection outside batch")
        positions = torch.tensor(chosen, dtype=torch.long, device=self.inputs.device)
        metadata = dict(self.metadata)
        if "case_details" in metadata:
            metadata["case_details"] = [metadata["case_details"][i] for i in chosen]
        metadata["selection_indices"] = list(chosen)
        metadata["unique_groups"] = len({self.group_ids[i] for i in chosen})
        metadata["unique_input_rows"] = len({tuple(self.inputs[i].tolist()) for i in chosen})
        return TaskBatch(
            self.inputs.index_select(0, positions),
            self.gold.index_select(0, positions.to(self.gold.device)),
            self.query_positions,
            self.blank_mask.index_select(0, positions.to(self.blank_mask.device)),
            tuple(self.case_ids[i] for i in chosen),
            tuple(self.group_ids[i] for i in chosen),
            self.task, self.split, metadata,
        )


def story_encoding(observation: dict[str, Any], *, horizon: int = STORY_HORIZON) -> list[int]:
    """Encode public features in 16 native tokens; preserve both digits of day."""
    day = int(observation["day"])
    if not 0 <= day <= horizon or not 3 <= horizon < 100:
        raise ValueError("story day or horizon outside bounded public encoding")
    features = [
        day % 10, max(0, min(9, int(observation["trust"]) + 2)),
        int(observation["evidence"]), int(observation["stability"]),
        int(observation["token"]), len(observation["actions"]),
        int(observation["terminal"]), day // 10, horizon % 10, horizon // 10,
    ]
    if any(value < 0 or value > 9 for value in features):
        raise ValueError("public story feature outside token support")
    return [value + 1 for value in features + [0] * (16 - len(features))]


def _public_story(observation: dict[str, Any]) -> dict[str, Any]:
    return {key: observation[key] for key in
            ("day", "trust", "evidence", "stability", "token", "terminal")}


def make_cases(task: str, seed: int, n: int, split: str) -> TaskBatch:
    """Generate an audited, deterministic task split in the new namespace."""
    if task not in TASKS or split not in SPLITS:
        raise ValueError("expected a declared task and train/discovery/eval split")
    if type(seed) is not int or type(n) is not int or n < 1:
        raise ValueError("seed must be an integer and n must be positive")
    inputs, gold, masks, ids, groups, details, accesses = [], [], [], [], [], [], []
    attempts = 0
    while len(inputs) < n:
        source = fresh_seed(task, seed, split, attempts)
        source_id = f"{NAMESPACE}:{task}:{split}:{source}"
        attempts += 1
        if attempts > max(10000, 100 * n):
            raise RuntimeError("bounded case generator exhausted its attempt budget")
        if task == "sudoku4":
            try:
                case = sudoku4(source, split, blanks=6)
            except ValueError as exc:
                accesses.append({"source_id": source_id, "accepted": False,
                                 "reason": str(exc), "used_for_supervision": False})
                continue
            canonical = sudoku4_canonical(case.givens)
            group_sha = _sha(f"{NAMESPACE}|sudoku4|canonical|{','.join(map(str, canonical))}")
            bucket = int(group_sha, 16) % 10
            admitted = bucket in SUDOKU_BUCKETS[split]
            group_id = f"{NAMESPACE}:sudoku4:canonical:{group_sha}"
            accesses.append({"source_id": source_id, "group_id": group_id,
                             "canonical_bucket": bucket, "accepted": admitted,
                             "used_for_supervision": admitted and split == "train"})
            if not admitted:
                continue
            values = [v for row in case.givens for v in row]
            inputs.append([v + 1 for v in values])
            gold.append([v - 1 for row in case.solution for v in row])
            masks.append([v == 0 for v in values])
            ids.append(source_id)
            groups.append(group_id)
            details.append({"source_seed": source, "canonical_bucket": bucket,
                            "givens": values, "blank_cells": 6})
        elif task == "arc_style":
            generator_split = "train" if split in ("train", "discovery") else "eval"
            rules = ARC_TRAIN_PROGRAMS if generator_split == "train" else ARC_EVAL_PROGRAMS
            program = random.Random(source).choice(rules)
            case = arc_analogue(source, generator_split)
            tokens = arc_demo_tokens(case, n_demo=3)
            # DT03's end marker is 11; the native embedding has rows 0 through 10.
            # Zero is unused by its public grid/role encoder and serves as local EOS.
            inputs.append([0 if token == ARC_END else token for token in tokens])
            gold.append([v for row in case.answer for v in row])
            masks.append([True] * 16)
            ids.append(source_id)
            groups.append(f"{NAMESPACE}:arc_style:program:{program}:instance:{source}")
            demo_colors = sorted({v for pair in case.train for board in pair
                                  for row in board for v in row})
            details.append({"source_seed": source, "program": program,
                            "public_demonstrations": 3, "public_demo_colors": demo_colors,
                            "target_colors": sorted(set(gold[-1])),
                            "program_held_out_from_teacher_training": generator_split != "train"})
            accesses.append({"source_id": source_id, "group_id": groups[-1],
                             "program": program, "accepted": True,
                             "public_demonstrations_read": 3,
                             "test_gold_used_for_supervision": split == "train"})
        else:
            world = HiddenEndingWorld(source, split, horizon=STORY_HORIZON)
            group_id = f"{NAMESPACE}:storyworld:root:{source}"
            for step in range(STORY_HORIZON):
                if len(inputs) == n:
                    break
                observation = world.observe()
                action = public_reachable_policy({**observation, "horizon": STORY_HORIZON})
                if len(inputs) < n:
                    case_id = f"{source_id}:step:{step}"
                    inputs.append(story_encoding(observation))
                    gold.append([HiddenEndingWorld.ACTIONS.index(action)])
                    masks.append([True])
                    ids.append(case_id)
                    groups.append(group_id)
                    details.append({"world_root": source, "episode_step": step,
                                    "public_state": _public_story(observation),
                                    "expert_action": action})
                    accesses.append({"source_id": case_id, "group_id": group_id,
                                     "accepted": True, "hidden_gate_read": False,
                                     "ending_read": False,
                                     "used_for_supervision": split == "train"})
                world.step(action)
    spec = TASK_SPECS[task]
    metadata = {
        "namespace": NAMESPACE, "task": task, "split": split, "seed": seed,
        "generation_attempts": attempts, "unique_groups": len(set(groups)),
        "unique_input_rows": len({tuple(row) for row in inputs}),
        "class_vocab_ids": list(range(CLASS_OFFSET, CLASS_OFFSET + spec["n_classes"])),
        "case_details": details, "source_accesses": accesses,
        "gold_provenance": "exact host task oracle", "official_arc1": False,
    }
    if task == "sudoku4":
        metadata.update(canonical_buckets=list(SUDOKU_BUCKETS[split]),
                        group_contract="canonical group SHA modulo 10, fixed across all model roots",
                        loss_cells="six blank cells per board",
                        rejected_candidates_retained_in_access_log=True)
    elif task == "arc_style":
        metadata.update(train_programs=list(ARC_TRAIN_PROGRAMS),
                        evaluation_programs=list(ARC_EVAL_PROGRAMS),
                        programs=sorted({detail["program"] for detail in details}),
                        target_colors=sorted({v for row in gold for v in row}),
                        public_demo_colors=sorted({v for d in details for v in d["public_demo_colors"]}),
                        training_target_color_support=[0, 1, 2],
                        task_color_support=[0, 1, 2, 3],
                        end_token_remap={"from": ARC_END, "to": 0},
                        discovery_program_role="training programs, fresh instances")
    else:
        metadata.update(horizon=STORY_HORIZON, actions=list(HiddenEndingWorld.ACTIONS),
                        hidden_gate_encoded=False, hidden_gate_read_for_labels=False,
                        group_contract="all action snapshots from one world root stay in one split",
                        identical_public_initial_states=True,
                        public_state_diversity_limit="same expert trajectory across hidden world roots")
    return TaskBatch(torch.tensor(inputs, dtype=torch.long), torch.tensor(gold, dtype=torch.long),
                     spec["query_positions"], torch.tensor(masks, dtype=torch.bool),
                     tuple(ids), tuple(groups), task, split, metadata)
