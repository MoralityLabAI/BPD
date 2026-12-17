"""Train and inspect the small, actual attention TRM used by the CI replay."""

from __future__ import annotations

from hashlib import sha256
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from mechinterp.bpd.experiments.depth_steering_gym.dt03_tasks import blank_weighted_ce
from mechinterp.bpd.experiments.depth_steering_gym.worlds import HiddenEndingWorld, sudoku_legal
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM

from .tasks import (CLASS_OFFSET, NAMESPACE, STORY_HORIZON, TASK_SPECS, TaskBatch,
                    fresh_seed, make_cases, story_encoding)


FIT_DEPTHS = (2, 4, 6)
TRAINING_POOL_SIZE = 128
LEARNING_RATE = 0.004
WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 2.0


def init_model(task: str, seed: int) -> PureSudokuTRM:
    if task not in TASK_SPECS or type(seed) is not int:
        raise ValueError("expected a declared task and integer model root")
    initialization_seed = fresh_seed(task, seed, "train", 0, "model_initialization")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(initialization_seed)
        model = PureSudokuTRM(hidden_size=32, num_heads=4, l_layers=1,
                              h_cycles=1, l_cycles=1, puzzle_emb_len=1,
                              seq_len=TASK_SPECS[task]["seq_len"])
    model.tournament_task = task
    model.tournament_seed = seed
    model.tournament_initialization_seed = initialization_seed
    return model.eval()


def _check_batch(model: PureSudokuTRM, batch: TaskBatch) -> None:
    if batch.inputs.shape[1] != model.seq_len:
        raise ValueError("task token length differs from native model geometry")
    if batch.task and getattr(model, "tournament_task", batch.task) != batch.task:
        raise ValueError("task batch differs from model's declared task")


def query_logits(model: PureSudokuTRM, z_h: torch.Tensor, batch: TaskBatch) -> torch.Tensor:
    """Return every physical head logit at each host-declared query token."""
    _check_batch(model, batch)
    if z_h.shape != (len(batch), model.total_len, model.hidden_size):
        raise ValueError("native H state has inconsistent geometry")
    positions = torch.tensor(batch.query_positions, dtype=torch.long, device=z_h.device)
    positions = positions + model.puzzle_emb_len
    return model.lm_head(z_h.index_select(1, positions)).float()


def full_probabilities(model: PureSudokuTRM, z_h: torch.Tensor, batch: TaskBatch) -> torch.Tensor:
    """Keep all 11 head outcomes in the causal observable."""
    return query_logits(model, z_h, batch).softmax(dim=-1)


@torch.no_grad()
def capture_boundary(model: PureSudokuTRM, batch: TaskBatch,
                     depth: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_batch(model, batch)
    if type(depth) is not int or depth < 0:
        raise ValueError("outer depth must be a nonnegative integer")
    x_emb = model.encode_inputs(batch.inputs.to(model.embed_tokens.weight.device))
    z_h, z_l = model.init_states(len(batch))
    for _ in range(depth):
        z_h, z_l = model.act_step(z_h, z_l, x_emb)
    return x_emb, z_h, z_l


def supervised_loss(logits: torch.Tensor, batch: TaskBatch) -> torch.Tensor:
    """DT03 blank supervision and the old task-class head convention."""
    if batch.task not in TASK_SPECS:
        raise ValueError("supervision requires a declared task")
    classes = TASK_SPECS[batch.task]["n_classes"]
    if logits.shape != (*batch.gold.shape, 11):
        raise ValueError("supervision requires the complete 11-class query head")
    task_logits = logits[:, :, CLASS_OFFSET:CLASS_OFFSET + classes]
    gold = batch.gold.to(logits.device)
    if batch.task == "sudoku4":
        positions = torch.tensor(batch.query_positions, device=batch.inputs.device)
        inputs = batch.inputs.index_select(1, positions).to(logits.device)
        if not torch.equal(inputs == 1, batch.blank_mask.to(logits.device)):
            raise ValueError("declared blank mask differs from Sudoku inputs")
        return blank_weighted_ce(task_logits, gold, inputs, blank_token=1)
    return F.cross_entropy(task_logits.flatten(0, 1), gold.flatten())


def _parameter_sha256(model: PureSudokuTRM) -> str:
    digest = sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def fit_teacher(task: str, seed: int, updates: int = 64,
                batch_size: int = 16) -> tuple[PureSudokuTRM, dict[str, Any]]:
    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be a positive integer")
    if type(batch_size) is not int or not 1 <= batch_size <= TRAINING_POOL_SIZE:
        raise ValueError("batch size must be between 1 and the fixed training pool size")
    if TRAINING_POOL_SIZE % batch_size:
        raise ValueError("batch size must divide the fixed training pool of 128")
    start = time.monotonic()
    model = init_model(task, seed).train()
    pool = make_cases(task, seed, TRAINING_POOL_SIZE, "train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    rng = random.Random(fresh_seed(task, seed, "train", 0, "minibatch_order"))
    order, cursor, cycles = [], 0, 0
    losses, accesses = [], []
    for update in range(updates):
        selected = []
        while len(selected) < batch_size:
            if cursor == len(order):
                order = rng.sample(range(TRAINING_POOL_SIZE), TRAINING_POOL_SIZE)
                cursor = 0
                cycles += 1
            take = min(batch_size - len(selected), len(order) - cursor)
            selected.extend(order[cursor:cursor + take])
            cursor += take
        batch = pool.select(selected)
        embedding = model.encode_inputs(batch.inputs)
        z_h, z_l = model.init_states(len(batch))
        loss = torch.zeros((), dtype=torch.float32)
        for depth in range(1, max(FIT_DEPTHS) + 1):
            z_h, z_l = model.act_step(z_h, z_l, embedding)
            if depth in FIT_DEPTHS:
                loss = loss + supervised_loss(query_logits(model, z_h, batch), batch)
        loss = loss / len(FIT_DEPTHS)
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite native TRM training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if not bool(torch.isfinite(gradient_norm)):
            raise ValueError("nonfinite native TRM gradient")
        optimizer.step()
        losses.append(float(loss.detach()))
        accesses.append({"update": update, "split": "train", "purpose": "teacher_supervision",
                         "case_ids": list(batch.case_ids), "group_ids": list(batch.group_ids),
                         "supervised_depths": list(FIT_DEPTHS)})
    summary = {
        "task": task, "model_root_seed": seed, "namespace": NAMESPACE,
        "initialization_seed": model.tournament_initialization_seed,
        "architecture": {"class": "PureSudokuTRM", "hidden_size": 32, "num_heads": 4,
                         "l_layers": 1, "h_cycles": 1, "l_cycles": 1,
                         "puzzle_emb_len": 1, "seq_len": model.seq_len},
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": _parameter_sha256(model),
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "gradient_clip": GRADIENT_CLIP,
        "optimizer_updates": updates, "batch_size": batch_size,
        "training_pool_size": TRAINING_POOL_SIZE, "pool_cycles_started": cycles,
        "supervised_case_exposures": updates * batch_size,
        "fit_depths": list(FIT_DEPTHS), "losses": losses, "final_loss": losses[-1],
        "training_case_ids": list(pool.case_ids), "training_group_ids": list(pool.group_ids),
        "training_data": pool.metadata, "source_accesses": accesses,
        "forward_outer_steps": updates * max(FIT_DEPTHS),
        "physical_block_calls": updates * max(FIT_DEPTHS) * 2,
        "backward_calls": updates, "wall_seconds": time.monotonic() - start,
        "torch_version": torch.__version__, "torch_threads": torch.get_num_threads(),
        "task_decoder_vocab_ids": pool.metadata["class_vocab_ids"],
        "causal_observer_vocab_ids": list(range(11)),
        "hyperparameters_selected_after_outcomes": False,
    }
    return model.eval(), summary


@torch.no_grad()
def task_metrics(model: PureSudokuTRM, batch: TaskBatch,
                 depths: tuple[int, ...] = (6, 8, 12)) -> dict[str, Any]:
    if not depths or any(type(d) is not int or d < 1 for d in depths) or len(set(depths)) != len(depths):
        raise ValueError("evaluation depths must be distinct positive integers")
    if batch.task not in TASK_SPECS:
        raise ValueError("metrics require a declared task")
    _check_batch(model, batch)
    classes = TASK_SPECS[batch.task]["n_classes"]
    x_emb, z_h, z_l = capture_boundary(model, batch, depth=0)
    gold = batch.gold.cpu()
    blank_mask = batch.blank_mask.cpu()
    result = {"task": batch.task, "split": batch.split, "n": len(batch),
              "decoder": "argmax over declared task-class vocabulary IDs",
              "class_vocab_ids": list(range(CLASS_OFFSET, CLASS_OFFSET + classes)),
              "full_observer_vocab_ids": list(range(11)),
              "case_ids": list(batch.case_ids), "group_ids": list(batch.group_ids),
              "support": {key: batch.metadata[key] for key in
                          ("programs", "target_colors", "public_demo_colors", "training_target_color_support",
                           "task_color_support", "unique_input_rows", "unique_groups") if key in batch.metadata},
              "source_accesses": [{"purpose": "host_task_evaluation", "split": batch.split,
                                    "case_ids": list(batch.case_ids), "depths": list(depths)}],
              "depths": {}}
    for depth in range(1, max(depths) + 1):
        z_h, z_l = model.act_step(z_h, z_l, x_emb)
        if depth not in depths:
            continue
        raw = query_logits(model, z_h, batch)
        pred = raw[:, :, CLASS_OFFSET:CLASS_OFFSET + classes].argmax(-1).cpu()
        full_pred = raw.argmax(-1).cpu()
        correct = pred == gold
        probabilities = raw.softmax(-1).cpu()
        class_mass = probabilities[:, :, CLASS_OFFSET:CLASS_OFFSET + classes].sum(-1)
        per_case = []
        legal = []
        for i, case_id in enumerate(batch.case_ids):
            row = {"case_id": case_id, "group_id": batch.group_ids[i],
                   "gold": gold[i].tolist(), "predictions": pred[i].tolist(),
                   "full_vocab_predictions": full_pred[i].tolist(),
                   "token_accuracy": float(correct[i].float().mean()),
                   "exact_task": bool(correct[i].all()),
                   "full_vocab_exact_task": bool((full_pred[i] == gold[i] + CLASS_OFFSET).all()),
                   "mean_task_class_probability_mass": float(class_mass[i].mean())}
            if batch.task == "sudoku4":
                is_legal = sudoku_legal(tuple(tuple(int(value) + 1 for value in line)
                                             for line in pred[i].reshape(4, 4)), require_complete=True)
                legal.append(is_legal)
                row.update(blank_accuracy=float(correct[i][blank_mask[i]].float().mean()),
                           clue_preservation=float(correct[i][~blank_mask[i]].float().mean()),
                           board_legal=is_legal)
            per_case.append(row)
        metrics = {"n": len(batch), "token_accuracy": float(correct.float().mean()),
                   "exact_task_accuracy": float(correct.all(-1).float().mean()),
                   "full_vocab_exact_task_accuracy": float((full_pred == gold + CLASS_OFFSET).all(-1).float().mean()),
                   "mean_task_class_probability_mass": float(class_mass.mean()),
                   "board_legality": sum(legal) / len(legal) if legal else None,
                   "per_case": per_case}
        if batch.task == "sudoku4":
            metrics.update(blank_cells=int(blank_mask.sum()),
                           blank_accuracy=float(correct[blank_mask].float().mean()),
                           clue_preservation=float(correct[~blank_mask].float().mean()))
        result["depths"][str(depth)] = metrics
    return result


@torch.no_grad()
def story_episode_metrics(model: PureSudokuTRM, seed: int, n: int = 16,
                          depth: int = 12) -> dict[str, Any]:
    if getattr(model, "tournament_task", None) != "storyworld":
        raise ValueError("terminal story evaluation needs a storyworld teacher")
    if type(n) is not int or n < 1 or type(depth) is not int or depth < 1:
        raise ValueError("episode count and recurrent depth must be positive")
    roots = [fresh_seed("storyworld", seed, "eval", i, "terminal_episode") for i in range(n)]
    worlds = [HiddenEndingWorld(root, "eval", horizon=STORY_HORIZON) for root in roots]
    group_ids = tuple(f"{NAMESPACE}:storyworld:episode_root:{root}" for root in roots)
    trajectories = [[] for _ in roots]
    accesses = []
    for turn in range(STORY_HORIZON):
        observations = [world.observe() for world in worlds]
        ids = tuple(f"{group_id}:turn:{turn}" for group_id in group_ids)
        batch = TaskBatch(torch.tensor([story_encoding(obs) for obs in observations], dtype=torch.long),
                          torch.zeros((n, 1), dtype=torch.long), (0,),
                          torch.ones((n, 1), dtype=torch.bool), ids, group_ids, "storyworld", "eval")
        _, z_h, _ = capture_boundary(model, batch, depth)
        raw = query_logits(model, z_h, batch)
        pred = raw[:, 0, CLASS_OFFSET:CLASS_OFFSET + len(HiddenEndingWorld.ACTIONS)].argmax(-1).cpu()
        for i, (world, obs) in enumerate(zip(worlds, observations)):
            action = HiddenEndingWorld.ACTIONS[int(pred[i])]
            trajectories[i].append({"turn": turn, "action": action,
                                    "public_state": {key: obs[key] for key in
                                                     ("day", "trust", "evidence", "stability", "token", "terminal")}})
            world.step(action)
        accesses.append({"purpose": "model_policy_episode_step", "case_ids": list(ids),
                         "group_ids": list(group_ids), "hidden_gate_read": False,
                         "ending_read": False, "outer_depth": depth})
    endings = [world.ending() for world in worlds]
    accesses.append({"purpose": "terminal_host_grading", "group_ids": list(group_ids),
                     "ending_read": True, "all_worlds_terminal": all(world.state.closed for world in worlds)})
    return {"n": n, "depth": depth, "horizon": STORY_HORIZON,
            "host_ending_success_rate": sum(ending != "unfinished" for ending in endings) / n,
            "ending_histogram": {ending: endings.count(ending) for ending in sorted(set(endings))},
            "hidden_gate_encoded": False, "public_initial_states_identical": True,
            "episodes": [{"group_id": group_ids[i], "world_root": roots[i],
                          "trajectory": trajectories[i], "ending": endings[i],
                          "terminal_success": endings[i] != "unfinished"} for i in range(n)],
            "source_accesses": accesses}
