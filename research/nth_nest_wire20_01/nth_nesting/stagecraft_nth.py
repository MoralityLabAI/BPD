#!/usr/bin/env python3
"""Exact 4-Level Hierarchical Stagecraft World Generator (`D_task in {1, 2, 3, 4}`).

Extends the CPU-first Stagecraft symbolic regime benchmark from degree 1-2 to
four independently composable hierarchical semantic levels (`D_task in {1, 2, 3, 4}`)
under `nuisance in {"low", "high"}` (8 cells total), with exact `V_tot = 30`
recurrent core slots (+ 1 prelude `P` + 1 terminal coda `C` = `32` total slots):

  - Level 1 (`L1`, innermost local constraints): non-abelian Dihedral group `D_4`
    proposition polarity & phase chain over `{0, 1, 2, 3}`.
  - Level 2 (`L2`, act-level hypothesis revision): conditional override / quorum
    rule revising Level-1 provisional truth (`h_L2`) and coupling back into `u_L1`.
  - Level 3 (`L3`, chapter-level treaty / scope inversion): higher-order chapter
    scope predicate that either passes, shields/rolls back, or inverts Level-2
    overrides (`h_L3`).
  - Level 4 (`L4`, meta-constitutional precedent / exception): outermost meta-rule
    reversing Level-3 whenever an exception witness holds (`h_L4 = y_final`).

Cadence alignment at exact `V_tot = 30` core visits (matching the exact nesting tower `(A:16, B:8, M:4, K:2)`):
  - `D_task = 1`: `L1^16 + L1_pass^14`           (16 active-window L1 slots + 14 trailing PASS -> aligns with `D1_flat = A^16 B^8 M^4 K^2`)
  - `D_task = 2`: `(L1^2 L2)^8 + L2_pass^6`      (8 acts x [2 L1 + 1 L2] + 6 trailing PASS -> aligns with `D2_nest = (A^2 B)^8 M^4 K^2`)
  - `D_task = 3`: `((L1^2 L2)^2 L3)^4 + L3_pass^2` (4 chapters x [2 acts + 1 L3] + 2 trailing PASS -> aligns with `D3_nest = ((A^2 B)^2 M)^4 K^2`)
  - `D_task = 4`: `(((L1^2 L2)^2 L3)^2 L4)^2`    (2 meta x [2 ch x (2 acts + 1 L3) + 1 L4] = 30 -> aligns with `D4_nest = (((A^2 B)^2 M)^2 K)^2`)

Every world is losslessly encoded as a pure discrete `(32, 8)` integer tensor
carrying ZERO privileged solver metadata:
  row v in 0..31: (stage_id, level_id, gauge_id, tag0, val0, tag1, val1, meta_id)

`exact_solver(tokens)` parses ONLY those `(32, 8)` discrete tokens and achieves
100% accuracy, returning exact externally verified intermediate witnesses
`(y_L1, y_L2, y_L3, y_L4)` at every visit `v = 1..30` plus `y_final`.

Disjoint fresh seed band strictly inside `[1400001..1409999]`:
  - train:                   `[1400001..1405999]`
  - dev:                     `[1406001..1407999]`
  - sealed_confirm_reserved: `[1408001..1409999]` (STRICTLY UNOPENED)
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Pure Discrete Token Vocabulary
# ---------------------------------------------------------------------------
NUM_CLASSES = 4
NUM_LEVELS = 4
CORE_VISITS = 30
SEQ_SLOTS = 32  # v=0 prelude, v=1..30 core visits, v=31 coda
FIELDS_PER_SLOT = 8  # (stage_id, level_id, gauge_id, tag0, val0, tag1, val1, meta_id)

D_TASK_VALUES: tuple[int, ...] = (1, 2, 3, 4)
NUISANCE_VALUES: tuple[str, ...] = ("low", "high")
ALL_CELLS: tuple[tuple[int, str], ...] = tuple(
    (d, n) for d in D_TASK_VALUES for n in NUISANCE_VALUES
)

# Level IDs stored in token field 1
LVL_PRELUDE = 0
LVL_L1 = 1
LVL_L2 = 2
LVL_L3 = 3
LVL_L4 = 4
LVL_CODA = 5
NUM_LEVEL_IDS = 6

# Non-abelian Dihedral group D_4 on {0, 1, 2, 3}:
#   0 = ID (PASS)
#   1..3 = rotations r1, r2, r3
#   4..7 = reflections s0, s1, s2, s3 (r1 o s0 != s0 o r1)
D4_OPS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),  # 0: ID / PASS
    (1, 2, 3, 0),  # 1: r1
    (2, 3, 0, 1),  # 2: r2
    (3, 0, 1, 2),  # 3: r3
    (0, 3, 2, 1),  # 4: s0
    (1, 0, 3, 2),  # 5: s1
    (2, 1, 0, 3),  # 6: s2
    (3, 2, 1, 0),  # 7: s3
)

# 4 invertible surface dialect bijections over raw payloads 0..7
PAYLOAD_VOCAB = 8
DIALECT_ENC: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7),  # gauge 0: canonical (nuisance=low)
    (3, 4, 5, 6, 7, 0, 1, 2),  # gauge 1 (nuisance=high)
    (7, 6, 5, 4, 3, 2, 1, 0),  # gauge 2 (nuisance=high)
    (5, 2, 7, 4, 1, 6, 3, 0),  # gauge 3 (nuisance=high)
)
DIALECT_DEC: tuple[tuple[int, ...], ...] = tuple(
    tuple(enc.index(y) for y in range(PAYLOAD_VOCAB)) for enc in DIALECT_ENC
)

NUM_STAGES = SEQ_SLOTS
NUM_GAUGES = 4
PAD_TAG = 8
PAD_VAL = PAYLOAD_VOCAB  # 8
NUM_TAGS = 9             # 0..7 (active=gauge, decoy=(gauge+4)%8), 8=PAD
NUM_VALS = PAYLOAD_VOCAB + 1  # 0..7 encoded payload, 8=PAD
NUM_METAS = 4            # 0..3 benign surface paraphrase variant

# Exact active window end index (0-based in 0..29) for each canonical D_task
ACTIVE_WINDOW_END: dict[int, int] = {
    1: 15,  # end of A^16
    2: 23,  # end of (A^2 B)^8
    3: 27,  # end of ((A^2 B)^2 M)^4
    4: 29,  # end of (((A^2 B)^2 M)^2 K)^2
}

# Disjoint fresh seed band strictly inside [1400001..1409999]
SEED_BANDS: dict[str, tuple[int, int]] = {
    "train": (1_400_001, 1_405_999),
    "dev": (1_406_001, 1_407_999),
    "sealed_confirm_reserved": (1_408_001, 1_409_999),
}


def cell_id_str(d_task: int, nuisance: str) -> str:
    return f"D{d_task}_N{nuisance}"


def task_level_cadence(d_task: int) -> tuple[int, ...]:
    """Return exact length-30 core level sequence in {1, 2, 3, 4} for D_task."""
    if d_task == 1:
        # L1^30 (active window 0..15, trailing PASS 16..29)
        return (LVL_L1,) * 30
    if d_task == 2:
        # (L1^2 L2)^8 + L2^6 = 30 (active window 0..23, trailing PASS 24..29)
        return ((LVL_L1, LVL_L1, LVL_L2) * 8) + (LVL_L2,) * 6
    if d_task == 3:
        # ((L1^2 L2)^2 L3)^4 + L3^2 = 30 (active window 0..27, trailing PASS 28..29)
        act = (LVL_L1, LVL_L1, LVL_L2)
        chap = act * 2 + (LVL_L3,)
        return (chap * 4) + (LVL_L3,) * 2
    if d_task == 4:
        # (((L1^2 L2)^2 L3)^2 L4)^2 = 30 (active window 0..29)
        act = (LVL_L1, LVL_L1, LVL_L2)
        chap = act * 2 + (LVL_L3,)
        meta = chap * 2 + (LVL_L4,)
        return meta * 2
    raise ValueError(f"Unsupported d_task={d_task}; expected 1..4")


def heterogeneous_delay_cadence(counts: tuple[int, int, int, int]) -> tuple[int, ...]:
    """Construct a valid length-30 core level sequence matching exact level visit counts (c1, c2, c3, c4).

    Interleaves levels in deterministic Bresenham-like waves ending on the highest active level
    so `TGR-OMEGA-20` minimax visit allocations can be empirically evaluated on the same
    4-level semantics at fixed budget `V_tot = 30`.
    """
    c1, c2, c3, c4 = counts
    if sum(counts) != CORE_VISITS or any(c < 1 for c in counts):
        raise ValueError(f"Counts must be positive and sum to {CORE_VISITS}: got {counts}")
    # Reserve final slot for L4 so final_ruling always concludes with an L4 meta check
    rem = [c1, c2, c3, c4 - 1]
    targets = [c1, c2, c3, c4]
    used = [0, 0, 0, 0]
    seq: list[int] = []
    for step in range(CORE_VISITS - 1):
        # Pick level with largest deficit fraction (target*(step+1)/29 - used), favoring lower level on ties
        best_lvl = -1
        best_score = -1e9
        for lvl_idx in range(4):
            if rem[lvl_idx] <= 0:
                continue
            ideal = targets[lvl_idx] * (step + 1) / float(CORE_VISITS)
            score = ideal - used[lvl_idx]
            if score > best_score + 1e-12:
                best_score = score
                best_lvl = lvl_idx
        seq.append(best_lvl + 1)
        used[best_lvl] += 1
        rem[best_lvl] -= 1
    seq.append(LVL_L4)
    assert len(seq) == CORE_VISITS
    assert tuple(seq.count(k) for k in (1, 2, 3, 4)) == counts
    return tuple(seq)


@dataclass(frozen=True)
class StagecraftNthWorld:
    root_id: str
    split: str
    seed: int
    d_task: int
    nuisance: str
    seed_0: int                       # initial state in 0..3
    core_levels: tuple[int, ...]      # length 30 in {1, 2, 3, 4}
    core_payloads: tuple[int, ...]    # length 30 in 0..11
    gauge_id: int                     # 0 for low; 1..3 for high
    slot_swaps: tuple[int, ...]       # length 32 binary mask
    decoy_raw_vals: tuple[int, ...]   # length 32 in 0..11 (or PAD_VAL=12 for low)
    meta_tags: tuple[int, ...]        # length 32 in 0..3

    @property
    def cell_id(self) -> str:
        return cell_id_str(self.d_task, self.nuisance)


@dataclass(frozen=True)
class NthOracleTrace:
    """Exact forward symbolic trace derived SOLELY from the `(32, 8)` discrete token tensor."""
    core_levels: tuple[int, ...]                # length 30 in {1, 2, 3, 4}
    level_trajectories: tuple[tuple[int, int, int, int], ...]  # length 30: (y_L1, y_L2, y_L3, y_L4) after visit v=1..30
    summary_witnesses: tuple[int, int, int, int]               # (y_L1_end, y_L2_end, y_L3_end, y_L4_end)
    final_ruling: int                           # y_L4 at v=30
    active_counts_by_level: tuple[int, int, int, int]          # active non-PASS ops executed per level 1..4
    inferred_d_task: int                        # highest level present in core_levels
    pivotal_visit_idx: int                      # 0-based index inside 0..29 of last active top-level op
    solve_ms: float


def encode_world_tokens(world: StagecraftNthWorld) -> np.ndarray:
    """Losslessly encode StagecraftNthWorld into a pure discrete `(32, 8)` int64 token tensor."""
    levels = (LVL_PRELUDE,) + world.core_levels + (LVL_CODA,)
    raw_vals = (world.seed_0,) + world.core_payloads + (0,)
    g = world.gauge_id
    act_tag = g
    dec_tag = (g + 4) % 8
    enc_table = DIALECT_ENC[g]

    toks = np.zeros((SEQ_SLOTS, FIELDS_PER_SLOT), dtype=np.int64)
    for v in range(SEQ_SLOTS):
        enc_v = enc_table[raw_vals[v]]
        if world.nuisance == "low":
            toks[v] = (v, levels[v], g, act_tag, enc_v, PAD_TAG, PAD_VAL, world.meta_tags[v])
        else:
            dec_v = enc_table[world.decoy_raw_vals[v]]
            if world.slot_swaps[v] == 0:
                toks[v] = (v, levels[v], g, act_tag, enc_v, dec_tag, dec_v, world.meta_tags[v])
            else:
                toks[v] = (v, levels[v], g, dec_tag, dec_v, act_tag, enc_v, world.meta_tags[v])
    return toks


def exact_solver(tokens: np.ndarray) -> NthOracleTrace:
    """Independent exact 4-level symbolic oracle operating SOLELY on `(32, 8)` discrete tokens."""
    t0 = time.perf_counter()
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.shape != (SEQ_SLOTS, FIELDS_PER_SLOT):
        raise ValueError(f"Expected shape {(SEQ_SLOTS, FIELDS_PER_SLOT)}, got {arr.shape}")

    levels = [0] * SEQ_SLOTS
    raw = [0] * SEQ_SLOTS
    for v in range(SEQ_SLOTS):
        stage_id, lvl, g, tag0, val0, tag1, val1, _meta = (int(x) for x in arr[v])
        if stage_id != v:
            raise ValueError(f"Stage mismatch at row {v}: got {stage_id}")
        if not (0 <= lvl < NUM_LEVEL_IDS):
            raise ValueError(f"Invalid level_id {lvl} at row {v}")
        if not (0 <= g < NUM_GAUGES):
            raise ValueError(f"Invalid gauge_id {g} at row {v}")
        is0 = tag0 == g
        is1 = tag1 == g
        if is0 == is1:
            raise ValueError(f"Ambiguous active tag at row {v}: ({tag0}, {tag1}) for gauge {g}")
        enc_v = val0 if is0 else val1
        if not (0 <= enc_v < PAYLOAD_VOCAB):
            raise ValueError(f"Invalid encoded payload {enc_v} at row {v}")
        levels[v] = lvl
        raw[v] = DIALECT_DEC[g][enc_v]

    if levels[0] != LVL_PRELUDE or levels[-1] != LVL_CODA:
        raise ValueError(f"Invalid boundary levels: start={levels[0]}, end={levels[-1]}")
    seed_0 = raw[0]
    if not (0 <= seed_0 < NUM_CLASSES):
        raise ValueError(f"Invalid seed_0={seed_0}")

    # 4-register 100%-Markovian hierarchical semantic state machine:
    #   u1: L1 local constraint register
    #   h2: L2 act-level hypothesis register
    #   h3: L3 chapter-level treaty/scope register
    #   h4: L4 meta-constitutional precedent register
    # Each register h_k is preserved between level-k boundaries whenever level k is
    # present in the world; absent higher levels cleanly mirror the top active level.
    core_levels = tuple(levels[1:31])
    world_max_lvl = max(core_levels)

    u1 = seed_0
    h2 = seed_0
    h3 = seed_0
    h4 = seed_0
    seen_l2 = False

    trajs: list[tuple[int, int, int, int]] = []
    active_counts = [0, 0, 0, 0]
    pivotal_idx = 0

    for idx in range(CORE_VISITS):
        lvl = core_levels[idx]
        val = raw[idx + 1]

        if lvl == LVL_L1:
            if not (0 <= val < 8):
                raise ValueError(f"Invalid L1 D4 op {val} at core idx {idx}")
            u1 = D4_OPS[val][u1]
            if val != 0:
                active_counts[0] += 1
                if world_max_lvl == 1:
                    pivotal_idx = idx
            if world_max_lvl == 1:
                h2 = u1
                h3 = u1
                h4 = u1

        elif lvl == LVL_L2:
            if not (0 <= val < 4):
                raise ValueError(f"Invalid L2 payload {val} at core idx {idx}")
            # 0: PASS (preserve prior h2, or initialize from u1 on first L2)
            # 1: ADOPT_L1 (h2 = u1)
            # 2: REVISE_PLUS1 (h2 = (u1 + 1) % 4)
            # 3: REVISE_PRIOR (h2 = (h2 + 2) % 4 if seen_l2 else (u1 + 2) % 4)
            if val == 0:
                if not seen_l2:
                    h2 = u1
            elif val == 1:
                h2 = u1
                active_counts[1] += 1
            elif val == 2:
                h2 = (u1 + 1) % NUM_CLASSES
                active_counts[1] += 1
            else:
                h2 = ((h2 + 2) % NUM_CLASSES) if seen_l2 else ((u1 + 2) % NUM_CLASSES)
                active_counts[1] += 1
            seen_l2 = True
            u1 = h2
            if world_max_lvl == 2:
                h3 = h2
                h4 = h2
                if val != 0:
                    pivotal_idx = idx

        elif lvl == LVL_L3:
            if not (0 <= val < 4):
                raise ValueError(f"Invalid L3 payload {val} at core idx {idx}")
            # 0: PASS (ratify h2 -> h3; identity on trailing PASS slots since h2==h3)
            # 1: SHIELD_ROLLBACK (preserve stored prior chapter register h3)
            # 2: INVERT_SCOPE (h3 = (3 - h2) % 4)
            # 3: ROTATE_TREATY (h3 = (h3 + 1) % 4)
            if val == 0:
                h3_new = h2
            elif val == 1:
                h3_new = h3
                active_counts[2] += 1
            elif val == 2:
                h3_new = (3 - h2) % NUM_CLASSES
                active_counts[2] += 1
            else:
                h3_new = (h3 + 1) % NUM_CLASSES
                active_counts[2] += 1
            h3 = h3_new
            h2 = h3_new
            u1 = h3_new
            if world_max_lvl == 3:
                h4 = h3_new
                if val != 0:
                    pivotal_idx = idx

        elif lvl == LVL_L4:
            if not (0 <= val < 4):
                raise ValueError(f"Invalid L4 payload {val} at core idx {idx}")
            # 0: PASS (ratify h3 -> h4)
            # 1: PRECEDENT_KEEP (preserve stored prior meta-precedent h4)
            # 2: EXCEPTION_FLIP (h4 = (h3 + 2) % 4)
            # 3: PRECEDENT_SHIFT (h4 = (h4 + 1) % 4)
            if val == 0:
                h4_new = h3
            elif val == 1:
                h4_new = h4
                active_counts[3] += 1
                pivotal_idx = idx
            elif val == 2:
                h4_new = (h3 + 2) % NUM_CLASSES
                active_counts[3] += 1
                pivotal_idx = idx
            else:
                h4_new = (h4 + 1) % NUM_CLASSES
                active_counts[3] += 1
                pivotal_idx = idx
            h4 = h4_new
            h3 = h4_new
            h2 = h4_new
            u1 = h4_new
        else:
            raise ValueError(f"Unexpected core level {lvl} at idx {idx}")

        trajs.append((u1, h2, h3, h4))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return NthOracleTrace(
        core_levels=core_levels,
        level_trajectories=tuple(trajs),
        summary_witnesses=trajs[-1],
        final_ruling=trajs[-1][3],
        active_counts_by_level=tuple(active_counts),  # type: ignore[arg-type]
        inferred_d_task=world_max_lvl,
        pivotal_visit_idx=pivotal_idx,
        solve_ms=elapsed_ms,
    )


def semantic_fingerprint(world: StagecraftNthWorld) -> str:
    """Canonical SHA-256 over nuisance-invariant symbolic semantics."""
    payload = (
        f"d={world.d_task}|s0={world.seed_0}|"
        f"lvls={','.join(map(str, world.core_levels))}|"
        f"vals={','.join(map(str, world.core_payloads))}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generate_world(
    seed: int,
    *,
    split: str,
    d_task: int,
    nuisance: str,
    root_id: str,
    custom_core_levels: tuple[int, ...] | None = None,
) -> StagecraftNthWorld:
    """Generate one deterministic 4-level Stagecraft world with guaranteed non-degenerate top-level dynamics."""
    if split == "sealed_confirm_reserved":
        raise PermissionError("Attempted to generate/open strictly sealed_confirm_reserved split!")
    rng = random.Random(seed)
    seed_0 = rng.randint(0, NUM_CLASSES - 1)
    core_levels = custom_core_levels if custom_core_levels is not None else task_level_cadence(d_task)
    payloads = [0] * CORE_VISITS

    # Identify indices per level
    lvl_indices: dict[int, list[int]] = {k: [] for k in (1, 2, 3, 4)}
    for idx, lv in enumerate(core_levels):
        lvl_indices[lv].append(idx)

    # Controlled matched active-event budget across D_task=1..4 (4..8 active semantic events over 30 visits)
    # Prevents compounding 30-step random-noise decay while preserving genuine non-abelian D4 + stateful L2/L3/L4 rules!
    l1_idxs = lvl_indices[LVL_L1]
    l2_idxs = lvl_indices[LVL_L2]
    l3_idxs = lvl_indices[LVL_L3]
    l4_idxs = lvl_indices[LVL_L4]
    win_end = ACTIVE_WINDOW_END[d_task] if custom_core_levels is None else CORE_VISITS - 1

    if d_task == 1 and custom_core_levels is None:
        # 3 active non-abelian D4 hops inside slots 0..15 (always activating slot 15), PASS in 16..29
        active_pool = [idx for idx in l1_idxs if idx < win_end]
        chosen = set(rng.sample(active_pool, min(2, len(active_pool))))
        chosen.add(win_end)
        for idx in chosen:
            payloads[idx] = rng.randint(1, 7)

    elif d_task == 2 and custom_core_levels is None:
        # (L1^2 L2)^8 + L2_pass^6: activate 2 of the 8 acts (always act 7 ending at slot 23)
        # Matches D3/D4 active-event density: 1 active L1 D4 op + 1 L2 revision per active act (4 active events)
        active_acts = sorted(set(rng.sample(range(7), 1) + [7]))
        for act in active_acts:
            base = act * 3
            payloads[base] = rng.randint(1, 7)
            payloads[base + 2] = rng.randint(0, 3) if act == 7 else rng.randint(1, 3)

    elif d_task == 3 and custom_core_levels is None:
        # ((L1^2 L2)^2 L3)^4 + L3_pass^2: activate 2 of the 4 chapters (always chapter 3 ending at slot 27)
        # Each active chapter has 1 active act (L1 + L2) + 1 active L3 scope op (~6 active events total)
        active_chs = sorted(set(rng.sample(range(3), 1) + [3]))
        for ch in active_chs:
            ch_base = ch * 7
            sub_act = rng.randint(0, 1)
            a_base = ch_base + sub_act * 3
            payloads[a_base] = rng.randint(1, 7)
            payloads[a_base + 2] = rng.randint(1, 3)
            payloads[ch_base + 6] = rng.randint(0, 3) if ch == 3 else rng.randint(1, 3)

    elif d_task == 4 and custom_core_levels is None:
        # (((L1^2 L2)^2 L3)^2 L4)^2: 2 meta-epochs (0..14, 15..29)
        # Each meta-epoch has 1 active chapter (1 L1 + 1 L2 + 1 L3) + 1 L4 meta-rule (~8 active events total)
        for ep in (0, 1):
            ep_base = ep * 15
            sub_ch = rng.randint(0, 1)
            ch_base = ep_base + sub_ch * 7
            sub_act = rng.randint(0, 1)
            a_base = ch_base + sub_act * 3
            payloads[a_base] = rng.randint(1, 7)
            payloads[a_base + 2] = rng.randint(1, 3)
            payloads[ch_base + 6] = rng.randint(1, 3)
            payloads[ep_base + 14] = rng.randint(0, 3) if ep == 1 else rng.randint(1, 3)

    else:
        # Custom wave schedule (e.g., TGR-OMEGA-20 heterogeneous-delay cadences):
        # Sample 2 active ops per level across the 30 visits (always including final L4 slot)
        for lv_idxs, vmax in ((l1_idxs, 7), (l2_idxs, 3), (l3_idxs, 3), (l4_idxs, 3)):
            if not lv_idxs:
                continue
            k_act = min(2, len(lv_idxs))
            chosen = set(rng.sample(lv_idxs[:-1], max(0, k_act - 1))) if len(lv_idxs) > 1 else set()
            chosen.add(lv_idxs[-1])
            for idx in chosen:
                payloads[idx] = rng.randint(1, vmax)

    if nuisance == "low":
        gauge = 0
        swaps = (0,) * SEQ_SLOTS
        decoys = (PAD_VAL,) * SEQ_SLOTS
        metas = (0,) * SEQ_SLOTS
    else:
        gauge = rng.randint(1, 3)
        swaps = tuple(rng.randint(0, 1) for _ in range(SEQ_SLOTS))
        decoys = tuple(rng.randint(0, PAYLOAD_VOCAB - 1) for _ in range(SEQ_SLOTS))
        metas = tuple(rng.randint(0, NUM_METAS - 1) for _ in range(SEQ_SLOTS))

    return StagecraftNthWorld(
        root_id=root_id,
        split=split,
        seed=seed,
        d_task=d_task,
        nuisance=nuisance,
        seed_0=seed_0,
        core_levels=core_levels,
        core_payloads=tuple(payloads),
        gauge_id=gauge,
        slot_swaps=swaps,
        decoy_raw_vals=decoys,
        meta_tags=metas,
    )


def make_counterfactual_world(world: StagecraftNthWorld) -> StagecraftNthWorld:
    """Flip the single pivotal gate at the world's topmost active semantic boundary so `y_final` strictly changes."""
    orig_tr = exact_solver(encode_world_tokens(world))
    top_lvl = max(world.core_levels)
    is_canonical = world.core_levels == task_level_cadence(world.d_task)
    if is_canonical:
        piv = ACTIVE_WINDOW_END[world.d_task]
    else:
        top_idxs = [i for i, lv in enumerate(world.core_levels) if lv == top_lvl]
        piv = top_idxs[-1]

    old_val = world.core_payloads[piv]
    cand_pool = list(range(1, 8)) if top_lvl == LVL_L1 else list(range(4))
    # Prefer deterministic distinct semantic op that strictly changes final_ruling
    ordered = [c for c in cand_pool if c != old_val]
    for cand in ordered:
        new_payloads = list(world.core_payloads)
        new_payloads[piv] = cand
        test_w = StagecraftNthWorld(
            root_id=world.root_id, split=world.split, seed=world.seed,
            d_task=world.d_task, nuisance=world.nuisance, seed_0=world.seed_0,
            core_levels=world.core_levels, core_payloads=tuple(new_payloads),
            gauge_id=world.gauge_id, slot_swaps=world.slot_swaps,
            decoy_raw_vals=world.decoy_raw_vals, meta_tags=world.meta_tags,
        )
        if exact_solver(encode_world_tokens(test_w)).final_ruling != orig_tr.final_ruling:
            return test_w
    raise RuntimeError(
        f"Counterfactual failed to flip final_ruling for d_task={world.d_task}, piv={piv}, old={old_val}"
    )


def make_rewrite_world(world: StagecraftNthWorld, rewrite_seed: int) -> StagecraftNthWorld:
    """Apply a meaning-preserving surface rewrite matching `world.nuisance`."""
    rng = random.Random(rewrite_seed)
    if world.nuisance == "low":
        new_metas = tuple((m + 1) % 2 for m in world.meta_tags)
        return StagecraftNthWorld(
            root_id=world.root_id, split=world.split, seed=world.seed,
            d_task=world.d_task, nuisance=world.nuisance, seed_0=world.seed_0,
            core_levels=world.core_levels, core_payloads=world.core_payloads,
            gauge_id=world.gauge_id, slot_swaps=world.slot_swaps,
            decoy_raw_vals=world.decoy_raw_vals, meta_tags=new_metas,
        )

    other_gauges = [g for g in (1, 2, 3) if g != world.gauge_id]
    new_gauge = rng.choice(other_gauges)
    new_swaps = tuple(1 - s if rng.random() < 0.7 else s for s in world.slot_swaps)
    new_decoys = tuple(rng.randint(0, PAYLOAD_VOCAB - 1) for _ in range(SEQ_SLOTS))
    new_metas = tuple(rng.randint(0, NUM_METAS - 1) for _ in range(SEQ_SLOTS))
    return StagecraftNthWorld(
        root_id=world.root_id, split=world.split, seed=world.seed,
        d_task=world.d_task, nuisance=world.nuisance, seed_0=world.seed_0,
        core_levels=world.core_levels, core_payloads=world.core_payloads,
        gauge_id=new_gauge, slot_swaps=new_swaps,
        decoy_raw_vals=new_decoys, meta_tags=new_metas,
    )


@dataclass
class NthQuadBundle:
    """Verified 4-way counterfactual + rewrite quad (`orig`, `flip`, `rewrite`, `flip_rewrite`)."""
    root_id: str
    cell_id: str
    d_task: int
    nuisance: str
    orig_tokens: np.ndarray
    flip_tokens: np.ndarray
    rewrite_tokens: np.ndarray
    flip_rewrite_tokens: np.ndarray
    orig_trace: NthOracleTrace
    flip_trace: NthOracleTrace
    rewrite_trace: NthOracleTrace
    flip_rewrite_trace: NthOracleTrace


def build_quad(world: StagecraftNthWorld) -> NthQuadBundle:
    flip_w = make_counterfactual_world(world)
    rw_w = make_rewrite_world(world, world.seed * 37 + 9137)
    flip_rw_w = StagecraftNthWorld(
        root_id=flip_w.root_id, split=flip_w.split, seed=flip_w.seed,
        d_task=flip_w.d_task, nuisance=flip_w.nuisance, seed_0=flip_w.seed_0,
        core_levels=flip_w.core_levels, core_payloads=flip_w.core_payloads,
        gauge_id=rw_w.gauge_id, slot_swaps=rw_w.slot_swaps,
        decoy_raw_vals=rw_w.decoy_raw_vals, meta_tags=rw_w.meta_tags,
    )

    t_orig = encode_world_tokens(world)
    t_flip = encode_world_tokens(flip_w)
    t_rw = encode_world_tokens(rw_w)
    t_frw = encode_world_tokens(flip_rw_w)

    tr_orig = exact_solver(t_orig)
    tr_flip = exact_solver(t_flip)
    tr_rw = exact_solver(t_rw)
    tr_frw = exact_solver(t_frw)

    assert tr_orig.final_ruling != tr_flip.final_ruling
    assert tr_orig.final_ruling == tr_rw.final_ruling
    assert tr_orig.level_trajectories == tr_rw.level_trajectories
    assert tr_flip.final_ruling == tr_frw.final_ruling
    assert tr_orig.inferred_d_task == world.d_task

    return NthQuadBundle(
        root_id=world.root_id,
        cell_id=world.cell_id,
        d_task=world.d_task,
        nuisance=world.nuisance,
        orig_tokens=t_orig,
        flip_tokens=t_flip,
        rewrite_tokens=t_rw,
        flip_rewrite_tokens=t_frw,
        orig_trace=tr_orig,
        flip_trace=tr_flip,
        rewrite_trace=tr_rw,
        flip_rewrite_trace=tr_frw,
    )


def generate_split_datasets(
    *,
    train_roots_per_cell: int = 80,
    dev_roots_per_cell: int = 18,
) -> dict[str, Any]:
    """Generate strictly fingerprint-disjoint `train` and `dev` splits across all 8 `(D_task, nuisance)` cells.

    Default `dev_roots_per_cell = 18` x 2 nuisance tiers = `36` independent dev roots per `D_task`
    (`144` independent dev roots total = `576` quad plays!).
    `train_roots_per_cell = 80` x 8 cells = `640` independent training roots (`160` per `D_task`).
    `sealed_confirm_reserved` `[1408001..1409999]` is NEVER touched or opened.
    """
    seen_fps: set[str] = set()
    train_worlds: list[StagecraftNthWorld] = []
    train_tokens_list: list[np.ndarray] = []
    train_traces: list[NthOracleTrace] = []

    train_lo, train_hi = SEED_BANDS["train"]
    cur_seed = train_lo
    for d_task, nuisance in ALL_CELLS:
        count = 0
        while count < train_roots_per_cell:
            if cur_seed > train_hi:
                raise RuntimeError("Exhausted train seed band [1400001..1405999]")
            rid = f"nth_tr_{cell_id_str(d_task, nuisance)}_{count:04d}"
            w = generate_world(cur_seed, split="train", d_task=d_task, nuisance=nuisance, root_id=rid)
            cur_seed += 1
            fp = semantic_fingerprint(w)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            toks = encode_world_tokens(w)
            tr = exact_solver(toks)
            train_worlds.append(w)
            train_tokens_list.append(toks)
            train_traces.append(tr)
            count += 1

    train_fps = set(seen_fps)
    dev_quads: list[NthQuadBundle] = []
    dev_fps: set[str] = set()
    dev_lo, dev_hi = SEED_BANDS["dev"]
    cur_seed = dev_lo
    for d_task, nuisance in ALL_CELLS:
        count = 0
        while count < dev_roots_per_cell:
            if cur_seed > dev_hi:
                raise RuntimeError("Exhausted dev seed band [1406001..1407999]")
            rid = f"nth_dev_{cell_id_str(d_task, nuisance)}_{count:04d}"
            w = generate_world(cur_seed, split="dev", d_task=d_task, nuisance=nuisance, root_id=rid)
            cur_seed += 1
            fp = semantic_fingerprint(w)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            dev_fps.add(fp)
            dev_quads.append(build_quad(w))
            count += 1

    assert len(train_fps & dev_fps) == 0, "Train/Dev semantic fingerprint overlap!"
    train_level_targets = np.array([tr.level_trajectories for tr in train_traces], dtype=np.int64)
    train_core_levels = np.array([tr.core_levels for tr in train_traces], dtype=np.int64)
    train_d_task = np.array([w.d_task for w in train_worlds], dtype=np.int64)

    return {
        "train_worlds": train_worlds,
        "train_tokens": np.stack(train_tokens_list, axis=0),
        "train_traces": train_traces,
        "train_level_targets": train_level_targets,  # [N_tr, 30, 4]
        "train_core_levels": train_core_levels,      # [N_tr, 30]
        "train_d_task": train_d_task,                # [N_tr]
        "dev_quads": dev_quads,
        "manifest": {
            "benchmark_version": "Stagecraft-Nth-Nest-v1",
            "d_task_values": list(D_TASK_VALUES),
            "nuisance_values": list(NUISANCE_VALUES),
            "num_cells": len(ALL_CELLS),
            "train_roots": len(train_worlds),
            "train_roots_per_cell": train_roots_per_cell,
            "dev_roots": len(dev_quads),
            "dev_roots_per_cell": dev_roots_per_cell,
            "dev_roots_per_d_task": dev_roots_per_cell * len(NUISANCE_VALUES),
            "dev_quad_plays": len(dev_quads) * 4,
            "train_dev_fingerprint_overlap": 0,
            "seed_band_bounds": {k: list(v) for k, v in SEED_BANDS.items()},
            "sealed_confirm_opened": False,
        },
    }
