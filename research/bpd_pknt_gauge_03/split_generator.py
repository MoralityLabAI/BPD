"""Deterministic sealed split generator for BPD-PKNT-GAUGE-03 RevReg2Track task.

Generates strictly disjoint train (512), readout-blind calibration (128), and fresh
evaluation (64 x 4 horizons = 256 trajectories + 32 counterfactual dark-fiber pairs/horizon)
splits, verifies zero sequence overlap across splits, and writes SEALED_SPLITS_MANIFEST.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

HERE = Path(__file__).resolve().parent

OPCODES = ("NOP", "FLIP_A", "FLIP_B", "SWAP", "CNOT_AB")
NUM_OPCODES = len(OPCODES)


def step_symbolic(state: tuple[int, int], opcode: int) -> tuple[int, int]:
    """Exact symbolic transition on 2-bit reversible register (a, b) in {0, 1}^2."""
    a, b = state
    if opcode == 0:  # NOP
        return (a, b)
    if opcode == 1:  # FLIP_A
        return (1 - a, b)
    if opcode == 2:  # FLIP_B
        return (a, 1 - b)
    if opcode == 3:  # SWAP
        return (b, a)
    if opcode == 4:  # CNOT_AB: b <- b xor a
        return (a, b ^ a)
    raise ValueError(f"Unknown opcode {opcode}")


def rollout_symbolic(seq: list[int], init: tuple[int, int] = (0, 0)) -> list[tuple[int, int]]:
    """Return exact symbolic state trajectory [(a_1, b_1), ..., (a_T, b_T)]."""
    cur = init
    traj: list[tuple[int, int]] = []
    for op in seq:
        cur = step_symbolic(cur, op)
        traj.append(cur)
    return traj


def _seed_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def _sample_unique_seq(
    rng: random.Random,
    length: int,
    forbidden: set[tuple[int, ...]],
) -> list[int]:
    for _ in range(10000):
        seq = [rng.randrange(NUM_OPCODES) for _ in range(length)]
        # Avoid degenerate all-NOP sequences
        if all(op == 0 for op in seq):
            continue
        t = tuple(seq)
        if t not in forbidden:
            forbidden.add(t)
            return seq
    raise RuntimeError(f"Could not sample unique sequence of length {length}")


def _sha256_canonical(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_sealed_splits() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build disjoint train, readout-blind calibration, and fresh eval splits."""
    used_seqs: set[tuple[int, ...]] = set()

    # 1. Train split: 512 roots (256 at T=4, 256 at T=6)
    train_items: list[dict[str, Any]] = []
    for i in range(512):
        rid = f"GAUGE03-TRAIN-{i:03d}"
        rng = random.Random(_seed_int(f"BPD-PKNT-GAUGE-03::SPLIT::{rid}"))
        T = 4 if i < 256 else 6
        seq = _sample_unique_seq(rng, T, used_seqs)
        traj = rollout_symbolic(seq)
        train_items.append({
            "root_id": rid,
            "horizon": T,
            "seq": seq,
            "a_seq": [s[0] for s in traj],
            "b_seq": [s[1] for s in traj],
            "b_final": traj[-1][1],
        })

    # 2. Calibration split: 128 independent roots (64 at T=4, 64 at T=6)
    #    STRICTLY READOUT-BLIND: stores ONLY root_id, horizon, seq (NO labels!)
    cal_items_blind: list[dict[str, Any]] = []
    for i in range(128):
        rid = f"GAUGE03-CAL-{i:03d}"
        rng = random.Random(_seed_int(f"BPD-PKNT-GAUGE-03::SPLIT::{rid}"))
        T = 4 if i < 64 else 6
        seq = _sample_unique_seq(rng, T, used_seqs)
        cal_items_blind.append({
            "root_id": rid,
            "horizon": T,
            "seq": seq,
        })

    # 3. Fresh evaluation split: 64 independent roots, each evaluated across 4 horizons [4, 6, 8, 10]
    #    We generate each root's base T=10 sequence uniquely (and check all prefixes [4,6,8,10] disjoint from train/cal)
    eval_roots: list[dict[str, Any]] = []
    for i in range(64):
        rid = f"GAUGE03-EVAL-{i:03d}"
        rng = random.Random(_seed_int(f"BPD-PKNT-GAUGE-03::SPLIT::{rid}"))
        for _ in range(10000):
            seq10 = [rng.randrange(NUM_OPCODES) for _ in range(10)]
            if all(op == 0 for op in seq10[:4]):
                continue
            prefixes = [tuple(seq10[:h]) for h in (4, 6, 8, 10)]
            if any(p in used_seqs for p in prefixes):
                continue
            for p in prefixes:
                used_seqs.add(p)
            break
        else:
            raise RuntimeError(f"Could not sample disjoint eval root {rid}")

        by_horizon: dict[str, Any] = {}
        for h in (4, 6, 8, 10):
            s_h = seq10[:h]
            traj_h = rollout_symbolic(s_h)
            by_horizon[str(h)] = {
                "seq": s_h,
                "a_seq": [s[0] for s in traj_h],
                "b_seq": [s[1] for s in traj_h],
                "b_final": traj_h[-1][1],
            }

        # Construct a matched dark-fiber counterfactual pair on this fresh root at cut t_cut = 2:
        # Prefix A = seq10[:2], Prefix B = same prefix with FLIP_B applied at step 1 (so a_2 matches, b_2 flips!)
        # Wait: ensure exact same a_2 and opposite b_2 after cut visit t_cut = 2!
        # Take prefix_a = seq10[:2], append FLIP_B (op=2) to build a 3-step prefix pair:
        # prefix_A = seq10[:2] + [0 (NOP)] -> (a_3, b_3)
        # prefix_B = seq10[:2] + [2 (FLIP_B)] -> (a_3, 1 - b_3)  (EXACTLY identical visible a_3, opposite dark b_3!)
        # Shared suffix = [3 (SWAP), 0 (NOP)] -> flips visible a_4 and swaps dark b into visible register!
        # Plus shifted longer suffix = seq10[3:h] for h in (6, 8, 10).
        p_a = seq10[:2] + [0]
        p_b = seq10[:2] + [2]
        st_a = rollout_symbolic(p_a)[-1]
        st_b = rollout_symbolic(p_b)[-1]
        assert st_a[0] == st_b[0] and st_a[1] == 1 - st_b[1]
        # Shared continuation exposing b via SWAP at step 4 then remaining ops
        suffix_short = [3, 0]       # T = 5 total (cut at visit 3, 2-step future)
        suffix_long = [3] + seq10[4:8]  # T = 8 total (shifted horizon)
        cf_a_short = rollout_symbolic(p_a + suffix_short)
        cf_b_short = rollout_symbolic(p_b + suffix_short)
        cf_a_long = rollout_symbolic(p_a + suffix_long)
        cf_b_long = rollout_symbolic(p_b + suffix_long)
        assert cf_a_short[-1][0] != cf_b_short[-1][0]  # visible a flipped at step 4/5!

        eval_roots.append({
            "root_id": rid,
            "horizons": by_horizon,
            "dark_counterfactual": {
                "cut_visit": 3,
                "prefix_a": p_a,
                "prefix_b": p_b,
                "state_at_cut_a": list(st_a),
                "state_at_cut_b": list(st_b),
                "suffix_short": suffix_short,
                "suffix_long": suffix_long,
                "short_final_a_bits": [cf_a_short[-1][0], cf_b_short[-1][0]],
                "long_final_b_bits": [cf_a_long[-1][1], cf_b_long[-1][1]],
            },
        })

    # Verify strict zero-overlap across train, calibration, and eval sequences
    train_set = {tuple(x["seq"]) for x in train_items}
    cal_set = {tuple(x["seq"]) for x in cal_items_blind}
    eval_set = {
        tuple(r["horizons"][str(h)]["seq"])
        for r in eval_roots
        for h in (4, 6, 8, 10)
    }
    assert train_set.isdisjoint(cal_set), "Train/cal overlap!"
    assert train_set.isdisjoint(eval_set), "Train/eval overlap!"
    assert cal_set.isdisjoint(eval_set), "Cal/eval overlap!"

    # Verify calibration split has zero label keys
    for item in cal_items_blind:
        assert set(item.keys()) == {"root_id", "horizon", "seq"}

    splits_data = {
        "schema": "bpd-pknt-gauge-03-splits-data/v1",
        "task": "RevReg2Track",
        "opcodes": list(OPCODES),
        "train_split": train_items,
        "calibration_split_readout_blind": cal_items_blind,
        "eval_split_fresh_roots": eval_roots,
    }

    manifest = {
        "schema": "bpd-pknt-gauge-03-sealed-splits-manifest/v1",
        "task": "RevReg2Track",
        "opcodes": list(OPCODES),
        "disjointness_verified": {
            "train_vs_cal_overlap": 0,
            "train_vs_eval_overlap": 0,
            "cal_vs_eval_overlap": 0,
            "calibration_readout_blind_keys_only": ["root_id", "horizon", "seq"],
        },
        "counts": {
            "train_roots": len(train_items),
            "calibration_roots": len(cal_items_blind),
            "eval_roots": len(eval_roots),
            "eval_horizons_per_root": [4, 6, 8, 10],
            "eval_dark_counterfactual_pairs": len(eval_roots),
        },
        "sha256_digests": {
            "train_split": _sha256_canonical(train_items),
            "calibration_split_readout_blind": _sha256_canonical(cal_items_blind),
            "eval_split_fresh_roots": _sha256_canonical(eval_roots),
            "full_splits_bundle": _sha256_canonical(splits_data),
        },
    }
    return splits_data, manifest


def write_sealed_splits() -> dict[str, Any]:
    splits_data, manifest = build_sealed_splits()
    (HERE / "sealed_splits_data.json").write_text(
        json.dumps(splits_data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (HERE / "SEALED_SPLITS_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


if __name__ == "__main__":
    m = write_sealed_splits()
    print(json.dumps(m, indent=2, sort_keys=True))
