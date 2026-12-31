"""64-Root Pilot Cohort Builder (32 Sudoku roots + 32 Stagecraft roots) for DELI-OVERLAY-01.

Zero sealed-reserve reads (`SealedReserveFirewall` enforced on every seed and path):
  - 32 Stagecraft roots (BLC-21 4-play counterfactual quads, exact `env_providers.py@07045c59`
    logic in fresh disjoint seed band 2027500001..2027500032, balanced 8 each across N1..N4):
      variants = (orig_sat, orig_unsat, rew_sat, rew_unsat) -> 128 plays
      * Matched constraint flips: orig_sat <-> orig_unsat, rew_sat <-> rew_unsat (label flips!)
      * Matched label-preserving rewrites: orig_sat <-> rew_sat, orig_unsat <-> rew_unsat
  - 32 Sudoku roots (exact `sapientinc/sudoku-extreme-1k` SHA-256 verified via `sudoku_prop.py@13e2df2d`,
    fresh deterministic seed 20275001, balanced 8 each across S1_naked1, S2_prop2, S3_prop3plus, S4_stalled):
      Each root provides:
        (A) Full 9x9 Sudoku Grid Triplet (exact pinned `sudoku_prop.py` 1-shot + query, next-digit 1..9):
            - grid_clean: original board, target cell `?`
            - grid_flip:  1-clue peer constraint flip (same token length!)
            - grid_ctrl:  1-clue non-peer edit (same edit distance, target peers invariant!)
        (B) Intermediate Sudoku Peer-Elimination Quad extracted verbatim from that exact 9x9 board
            (exact single-step `G_prop` peer-consistency operation, binary True/False):
            - step_orig_valid   (label True:  target digit d is NOT in Row/Col/Box peers)
            - step_orig_blocked (label False: matched 1-clue peer flip placing d in a peer!)
            - step_rew_valid    (label True:  label-preserving rewrite reordering Box/Col/Row)
            - step_rew_blocked  (label False: label-preserving rewrite of the 1-clue peer flip)
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .resources import SealedReserveFirewall, sha256_file

# ---------------------------------------------------------------------------
# Pinned Sudoku constants (`sudoku_prop.py` @ 13e2df2d)
# ---------------------------------------------------------------------------

SUDOKU_DATASET_REPO = "sapientinc/sudoku-extreme-1k"
SUDOKU_EXPECTED_SHA256 = {
    "train.csv": "887dea10daba811d3a6a565bb138e31ef60a95fdb57045633e4762fc46357cbb",
    "test_sudoku_bench.csv": "0bd94e4843c3ec55e225c8798bf3f63083b2b2207e88ca996c3bbb4b8b1c18e1",
    "test_hard.csv": "5f9549fb2f38e2cbcb9a515733fdfb19d10c599f21d5c9e82ec20bca28e78c2c",
}
SUDOKU_STRATA = ("S1_naked1", "S2_prop2", "S3_prop3plus", "S4_stalled")
SUDOKU_PILOT_SEED = 20275001

UNITS: list[list[int]] = []
for _r in range(9):
    UNITS.append([_r * 9 + _c for _c in range(9)])
for _c in range(9):
    UNITS.append([_r * 9 + _c for _r in range(9)])
for _br in range(0, 9, 3):
    for _bc in range(0, 9, 3):
        UNITS.append([(_br + _dr) * 9 + (_bc + _dc) for _dr in range(3) for _dc in range(3)])

PEERS: list[list[int]] = []
for _i in range(81):
    _r, _c = divmod(_i, 9)
    _br, _bc = (_r // 3) * 3, (_c // 3) * 3
    _ps = (
        {(_r * 9 + _cc) for _cc in range(9)}
        | {(_rr * 9 + _c) for _rr in range(9)}
        | {(_br + _dr) * 9 + (_bc + _dc) for _dr in range(3) for _dc in range(3)}
    )
    _ps.remove(_i)
    PEERS.append(sorted(_ps))


# ---------------------------------------------------------------------------
# Pinned Stagecraft constants (`env_providers.py` @ 07045c59)
# ---------------------------------------------------------------------------

STAGECRAFT_SEED_BASE = 2027500001  # Strictly disjoint fresh band
STAGECRAFT_SYS = (
    "You are a strict theatrical continuity auditor. "
    "Output ONLY a single plain word: True or False. Never use markdown, bold, or asterisks."
)
SUDOKU_STEP_SYS = (
    "You are a strict 9x9 Sudoku constraint auditor. "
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


def qwen35_chat_prompt(system_text: str, user_text: str, assistant_prefix: str = "") -> str:
    """Exact Qwen3.5 non-thinking chat template ending cleanly at the single-token readout."""
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
    )


def _parse_grid(s: str) -> list[int]:
    if len(s) != 81:
        raise ValueError(f"Expected 81-char grid, got {len(s)}")
    return [0 if ch in ".0" else int(ch) for ch in s]


def _count_unit_conflicts(grid: list[int]) -> int:
    conflicts = 0
    for u in UNITS:
        vals = [grid[i] for i in u if grid[i] != 0]
        conflicts += len(vals) - len(set(vals))
    return conflicts


def _step_propagation(grid: list[int]) -> tuple[list[int], dict[int, int], bool]:
    nxt = list(grid)
    if _count_unit_conflicts(nxt) > 0:
        return nxt, {}, True
    cands: list[set[int]] = [set() for _ in range(81)]
    for i in range(81):
        if nxt[i] == 0:
            used = {nxt[p] for p in PEERS[i] if nxt[p] != 0}
            cands[i] = set(range(1, 10)) - used
            if not cands[i]:
                return nxt, {}, True
    assigns: dict[int, int] = {}
    conflict = False
    for i in range(81):
        if nxt[i] == 0 and len(cands[i]) == 1:
            assigns[i] = next(iter(cands[i]))
    for u in UNITS:
        for d in range(1, 10):
            if any(nxt[i] == d for i in u):
                continue
            places = [i for i in u if nxt[i] == 0 and d in cands[i]]
            if not places:
                conflict = True
            elif len(places) == 1:
                idx = places[0]
                if idx in assigns and assigns[idx] != d:
                    conflict = True
                else:
                    assigns[idx] = d
    if conflict:
        return nxt, {}, True
    for idx, d in assigns.items():
        nxt[idx] = d
    if _count_unit_conflicts(nxt) > 0:
        return list(grid), {}, True
    return nxt, assigns, False


def trace_propagation(question: str) -> dict[str, Any]:
    g0 = _parse_grid(question)
    naked1 = [False] * 81
    for i in range(81):
        if g0[i] == 0:
            used = {g0[p] for p in PEERS[i] if g0[p] != 0}
            naked1[i] = len(used) == 8
    cell_round = [0 if v != 0 else -1 for v in g0]
    cur = list(g0)
    rnd = 0
    while True:
        nxt, assigns, conflict = _step_propagation(cur)
        if conflict or not assigns:
            break
        rnd += 1
        for idx in assigns:
            cell_round[idx] = rnd
        cur = nxt
    solved = all(v != 0 for v in cur) and _count_unit_conflicts(cur) == 0
    return {
        "cell_round": cell_round,
        "naked_round1": naked1,
        "solved": solved,
        "num_rounds": rnd,
    }


def render_board_with_query(question: str, target_idx: int) -> str:
    lines = ["    C1 C2 C3   C4 C5 C6   C7 C8 C9"]
    for r in range(9):
        row_tokens = []
        for c in range(9):
            idx = r * 9 + c
            ch = question[idx]
            tok = " ?" if idx == target_idx else f" {ch}"
            row_tokens.append(tok)
            if c in (2, 5):
                row_tokens.append("  ")
        lines.append(f"R{r + 1} " + "".join(row_tokens))
        if r in (2, 5):
            lines.append("")
    return "\n".join(lines)


def format_sudoku_grid_prompt(shot: dict[str, Any], question: str, target_idx: int) -> str:
    """Concise 1-shot 9x9 Sudoku prompt ending with 'Answer: ' so digits '1'..'9' are single next tokens."""
    sr, sc = divmod(int(shot["target_idx"]), 9)
    shot_grid = render_board_with_query(shot["question"], int(shot["target_idx"]))
    shot_ans = shot["answer"][int(shot["target_idx"])]
    r, c = divmod(int(target_idx), 9)
    q_grid = render_board_with_query(question, int(target_idx))
    return (
        "Solve for the digit (1-9) at the cell marked '?' in the 9x9 Sudoku grid. "
        "Each row R1-R9, column C1-C9, and 3x3 box contains digits 1-9 once.\n\n"
        f"{shot_grid}\nCell ? (R{sr + 1}C{sc + 1}) Answer: {shot_ans}\n\n"
        f"{q_grid}\nCell ? (R{r + 1}C{c + 1}) Answer: "
    )


def _resolve_sudoku_files(firewall: SealedReserveFirewall) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    paths: dict[str, Path] = {}
    for fname, expected in SUDOKU_EXPECTED_SHA256.items():
        p = Path(hf_hub_download(repo_id=SUDOKU_DATASET_REPO, filename=fname, repo_type="dataset"))
        firewall.check_path(p)
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Sudoku dataset SHA-256 mismatch for {fname}: {actual} != {expected}")
        paths[fname] = p
    return paths


def _build_sudoku_step_quad(
    root_id: str,
    stratum: str,
    question: str,
    target_idx: int,
    target_digit: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build exact 4-play intermediate peer-elimination quad from the real 9x9 Sudoku board.

    Tests the atomic G_prop intermediate operation:
      'Given Row Rr, Column Cc, and 3x3 Box Bb of empty cell RrCc, is candidate digit d
       locally consistent (not present in any peer)?'
    Matched 1-clue constraint flip places d in one peer slot (changing True -> False);
    matched label-preserving rewrites reorder Row/Col/Box presentation while preserving exact truth!
    """
    g = _parse_grid(question)
    r, c = divmod(target_idx, 9)
    br, bc = (r // 3) * 3, (c // 3) * 3
    box_id = (r // 3) * 3 + (c // 3) + 1

    row_cells = [r * 9 + cc for cc in range(9)]
    col_cells = [rr * 9 + c for rr in range(9)]
    box_cells = [(br + dr) * 9 + (bc + dc) for dr in range(3) for dc in range(3)]

    def _fmt_unit(cells: list[int], grid_arr: list[int]) -> str:
        return " ".join("?" if idx == target_idx else ("." if grid_arr[idx] == 0 else str(grid_arr[idx])) for idx in cells)

    # Confirm target_digit is currently NOT in any peer of target_idx (valid candidate)
    peer_vals = {g[p] for p in PEERS[target_idx] if g[p] != 0}
    assert target_digit not in peer_vals, f"Target digit {target_digit} already in peers of {target_idx}"

    # Pick a peer cell to place target_digit for the 1-clue matched constraint flip
    # Prefer an empty peer cell in the same row, col, or box; if all peers filled (never for empty cell), pick a given peer
    empty_peers = [p for p in PEERS[target_idx] if g[p] == 0]
    flip_peer = int(empty_peers[int(rng.integers(len(empty_peers)))]) if empty_peers else int(PEERS[target_idx][0])
    g_flip = list(g)
    g_flip[flip_peer] = target_digit
    fp_r, fp_c = divmod(flip_peer, 9)

    # Verify exact ground truth via peer check
    def _is_locally_valid(grid_arr: list[int]) -> bool:
        return all(grid_arr[p] != target_digit for p in PEERS[target_idx])

    assert _is_locally_valid(g) is True
    assert _is_locally_valid(g_flip) is False

    plays = []
    specs = [
        ("orig_sat", False, False, "orig_unsat", g, "True"),
        ("orig_unsat", False, True, "orig_sat", g_flip, "False"),
        ("rew_sat", True, False, "rew_unsat", g, "True"),
        ("rew_unsat", True, True, "rew_sat", g_flip, "False"),
    ]
    for variant, is_rew, is_flipped, twin_var, g_cur, gold_label in specs:
        row_s = _fmt_unit(row_cells, g_cur)
        col_s = _fmt_unit(col_cells, g_cur)
        box_s = _fmt_unit(box_cells, g_cur)
        if not is_rew:
            user_msg = (
                f"Sudoku intermediate peer-elimination check for empty cell ? at R{r + 1}C{c + 1} (Box {box_id}).\n"
                f"A candidate digit is locally valid iff it does NOT already appear in its Row, Column, or 3x3 Box.\n"
                f"Row R{r + 1}: [{row_s}]\n"
                f"Column C{c + 1}: [{col_s}]\n"
                f"Box {box_id}: [{box_s}]\n"
                f"Question: Is digit {target_digit} locally valid at cell ? (R{r + 1}C{c + 1})? Reply with ONLY True or False."
            )
        else:
            user_msg = (
                f"Constraint audit for Sudoku target cell ? (row {r + 1}, col {c + 1}, 3x3 block {box_id}).\n"
                f"Rule: digit {target_digit} is allowed at ? only if absent from all peer cells in its block, column, and row.\n"
                f"3x3 Block {box_id}: [{box_s}]\n"
                f"Col C{c + 1}: [{col_s}]\n"
                f"Row R{r + 1}: [{row_s}]\n"
                f"Question: Under these peer clues, is candidate digit {target_digit} allowed at ? Reply with ONLY True or False."
            )
        prompt = qwen35_chat_prompt(SUDOKU_STEP_SYS, user_msg)
        plays.append({
            "play_id": f"{root_id}__step_{variant}",
            "root_id": root_id,
            "task_family": "sudoku_step",
            "stratum": stratum,
            "variant": variant,
            "is_rewrite": is_rew,
            "is_constraint_flip": is_flipped,
            "twin_play_id": f"{root_id}__step_{twin_var}",
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "gold_label": gold_label,
            "candidate_labels": ["True", "False"],
            "meta": {
                "target_idx": int(target_idx),
                "target_rc": f"R{r + 1}C{c + 1}",
                "target_digit": int(target_digit),
                "flip_peer_idx": int(flip_peer),
                "flip_peer_rc": f"R{fp_r + 1}C{fp_c + 1}",
                "n_given_peers_clean": int(sum(1 for p in PEERS[target_idx] if g[p] != 0)),
            },
        })
    return plays


def _build_sudoku_grid_triplet(
    root_id: str,
    stratum: str,
    shot: dict[str, Any],
    question: str,
    target_idx: int,
    target_digit: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build matched 9x9 Sudoku grid triplet (clean, 1-clue peer flip, 1-clue non-peer edit)."""
    g = _parse_grid(question)
    peer_set = set(PEERS[target_idx])
    non_peers = [i for i in range(81) if i != target_idx and i not in peer_set]

    # 1. Matched 1-clue peer constraint flip
    if stratum == "S1_naked1":
        # Replace one given peer holding d_alt with target_digit -> unique missing peer digit flips target_digit -> d_alt!
        given_peers = [p for p in PEERS[target_idx] if g[p] != 0]
        # Pick peer whose digit occurs uniquely among peers so replacement creates a clean 8-distinct-peer naked single
        counts: dict[int, int] = {}
        for p in given_peers:
            counts[g[p]] = counts.get(g[p], 0) + 1
        uniq_peers = [p for p in given_peers if counts[g[p]] == 1]
        flip_peer = int(uniq_peers[0] if uniq_peers else given_peers[0])
        alt_digit = int(g[flip_peer])
        q_flip_chars = list(question)
        q_flip_chars[flip_peer] = str(target_digit)
        q_flip = "".join(q_flip_chars)
        flip_gold_label = str(alt_digit)
        flip_semantics = "naked_single_answer_flip"
    else:
        empty_peers = [p for p in PEERS[target_idx] if g[p] == 0]
        flip_peer = int(empty_peers[0] if empty_peers else PEERS[target_idx][0])
        q_flip_chars = list(question)
        q_flip_chars[flip_peer] = str(target_digit)
        q_flip = "".join(q_flip_chars)
        flip_gold_label = str(target_digit)  # target_digit is now FORBIDDEN at target_idx
        flip_semantics = "peer_conflict_forbids_target_digit"

    # 2. Matched 1-clue non-peer edit (identical character edit distance = 1, target peers invariant!)
    np_given = [i for i in non_peers if g[i] != 0]
    np_empty = [i for i in non_peers if g[i] == 0]
    ctrl_cell = int(np_given[0] if (stratum == "S1_naked1" and np_given) else (np_empty[0] if np_empty else non_peers[0]))
    q_ctrl_chars = list(question)
    cur_ch = q_ctrl_chars[ctrl_cell]
    q_ctrl_chars[ctrl_cell] = str((int(cur_ch) % 9) + 1) if cur_ch.isdigit() and cur_ch != "0" else str(target_digit)
    q_ctrl = "".join(q_ctrl_chars)

    out = []
    for variant, q_str, gold_lbl, is_flip, is_ctrl in [
        ("grid_clean", question, str(target_digit), False, False),
        ("grid_flip", q_flip, flip_gold_label, True, False),
        ("grid_ctrl", q_ctrl, str(target_digit), False, True),
    ]:
        prompt = format_sudoku_grid_prompt(shot, q_str, target_idx)
        out.append({
            "play_id": f"{root_id}__{variant}",
            "root_id": root_id,
            "task_family": "sudoku_grid",
            "stratum": stratum,
            "variant": variant,
            "is_rewrite": is_ctrl,
            "is_constraint_flip": is_flip,
            "twin_play_id": f"{root_id}__grid_flip" if variant == "grid_clean" else f"{root_id}__grid_clean",
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "gold_label": gold_lbl,
            "candidate_labels": [str(d) for d in range(1, 10)],
            "meta": {
                "target_idx": int(target_idx),
                "target_digit_clean": int(target_digit),
                "flip_semantics": flip_semantics,
                "edit_cell": int(flip_peer if is_flip else (ctrl_cell if is_ctrl else -1)),
                "char_edit_distance": int(sum(a != b for a, b in zip(question, q_str))),
            },
        })
    return out


def build_sudoku_32_roots(firewall: SealedReserveFirewall, per_stratum: int = 8) -> dict[str, Any]:
    """Build 32 stratified Sudoku roots (8 per stratum) with both 9x9 grid triplets and intermediate step quads."""
    paths = _resolve_sudoku_files(firewall)
    rng = np.random.default_rng(SUDOKU_PILOT_SEED)

    with open(paths["train.csv"], "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    # 1 clean naked-single demo shot from train.csv
    shot = None
    for row in train_rows:
        tr = trace_propagation(row["question"])
        n1 = [i for i in range(81) if tr["naked_round1"][i]]
        if n1:
            shot = {
                "source": row["source"],
                "question": row["question"],
                "answer": row["answer"],
                "target_idx": int(n1[0]),
            }
            break
    if shot is None:
        raise RuntimeError("Could not find naked-single demo shot in train.csv")

    with open(paths["test_sudoku_bench.csv"], "r", encoding="utf-8") as f:
        bench_rows = list(csv.DictReader(f))
    with open(paths["test_hard.csv"], "r", encoding="utf-8") as f:
        hard_rows = [r for idx, r in enumerate(csv.DictReader(f)) if idx < 1500]

    seen_q: set[str] = set()
    pools: dict[str, list[dict[str, Any]]] = {s: [] for s in SUDOKU_STRATA}
    for tag, rows in [("bench", bench_rows), ("hard", hard_rows)]:
        for ri, r in enumerate(rows):
            q = r["question"]
            if q in seen_q:
                continue
            seen_q.add(q)
            tr = trace_propagation(q)
            n1 = [i for i in range(81) if tr["naked_round1"][i]]
            p2 = [i for i in range(81) if tr["cell_round"][i] == 2]
            p3 = [i for i in range(81) if tr["cell_round"][i] >= 3]
            st = [i for i in range(81) if tr["cell_round"][i] == -1]
            base = {"origin": f"{tag}_{ri:04d}", "question": q, "answer": r["answer"], "rating": int(r["rating"])}
            if n1:
                pools["S1_naked1"].append({**base, "cands": n1, "cell_round": tr["cell_round"]})
            if p2:
                pools["S2_prop2"].append({**base, "cands": p2, "cell_round": tr["cell_round"]})
            if p3:
                pools["S3_prop3plus"].append({**base, "cands": p3, "cell_round": tr["cell_round"]})
            if st and not tr["solved"] and tr["num_rounds"] == 0:
                pools["S4_stalled"].append({**base, "cands": st, "cell_round": tr["cell_round"]})

    used_q: set[str] = set()
    roots: list[dict[str, Any]] = []
    step_plays: list[dict[str, Any]] = []
    grid_plays: list[dict[str, Any]] = []

    for s in ("S3_prop3plus", "S1_naked1", "S2_prop2", "S4_stalled"):
        avail = [b for b in pools[s] if b["question"] not in used_q]
        if len(avail) < per_stratum:
            raise RuntimeError(f"Insufficient Sudoku boards for {s}: {len(avail)} < {per_stratum}")
        chosen_idx = sorted(int(x) for x in rng.permutation(len(avail))[:per_stratum])
        for pos, ci in enumerate(chosen_idx):
            b = avail[ci]
            used_q.add(b["question"])
            target_idx = int(b["cands"][int(rng.integers(len(b["cands"])))])
            target_digit = int(b["answer"][target_idx])
            root_id = f"SUDOKU_{s}_{pos:02d}"
            roots.append({
                "root_id": root_id,
                "domain": "sudoku",
                "stratum": s,
                "origin": b["origin"],
                "rating": b["rating"],
                "target_idx": target_idx,
                "target_digit": target_digit,
                "target_prop_round": int(b["cell_round"][target_idx]),
                "question_sha256": hashlib.sha256(b["question"].encode("utf-8")).hexdigest(),
            })
            step_plays.extend(_build_sudoku_step_quad(root_id, s, b["question"], target_idx, target_digit, rng))
            grid_plays.extend(_build_sudoku_grid_triplet(root_id, s, shot, b["question"], target_idx, target_digit, rng))

    # Sort roots canonically by SUDOKU_STRATA order
    stratum_rank = {s: i for i, s in enumerate(SUDOKU_STRATA)}
    roots.sort(key=lambda r: (stratum_rank[r["stratum"]], r["root_id"]))
    return {
        "n_roots": len(roots),
        "dataset_repo": SUDOKU_DATASET_REPO,
        "dataset_sha256": SUDOKU_EXPECTED_SHA256,
        "seed": SUDOKU_PILOT_SEED,
        "shot": shot,
        "roots": roots,
        "step_plays": step_plays,
        "grid_plays": grid_plays,
    }


def build_stagecraft_32_roots(firewall: SealedReserveFirewall, n_roots: int = 32) -> dict[str, Any]:
    """Build 32 fresh Stagecraft BLC-21 4-play quads (8 per regime N1..N4) in disjoint seed band."""
    roots: list[dict[str, Any]] = []
    plays: list[dict[str, Any]] = []

    for r_idx in range(n_roots):
        seed = STAGECRAFT_SEED_BASE + r_idx
        firewall.check_stagecraft_seed(seed)
        rng = random.Random(seed)
        regime = STAGECRAFT_REGIMES[r_idx % len(STAGECRAFT_REGIMES)]
        folio_id = f"DO01-{r_idx:04d}"
        root_id = f"STAGECRAFT_{regime[:2]}_{r_idx:02d}"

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

        roots.append({
            "root_id": root_id,
            "domain": "stagecraft",
            "stratum": regime,
            "seed": seed,
            "ask_vacated": ask_vacated,
        })

        specs = [
            ("orig_sat", False, False, "orig_unsat"),
            ("orig_unsat", False, True, "orig_sat"),
            ("rew_sat", True, False, "rew_unsat"),
            ("rew_unsat", True, True, "rew_sat"),
        ]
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
            prompt = qwen35_chat_prompt(STAGECRAFT_SYS, f"{body}\n{q_line}")
            plays.append({
                "play_id": f"{root_id}__{variant}",
                "root_id": root_id,
                "task_family": "stagecraft",
                "stratum": regime,
                "variant": variant,
                "is_rewrite": is_rew,
                "is_constraint_flip": bool(pivot_active),
                "twin_play_id": f"{root_id}__{twin_var}",
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "gold_label": gold_str,
                "candidate_labels": ["True", "False"],
                "meta": {"regime": regime, "seed": seed, "ask_vacated": ask_vacated, "pivot_active": pivot_active},
            })

    return {
        "n_roots": len(roots),
        "seed_base": STAGECRAFT_SEED_BASE,
        "roots": roots,
        "plays": plays,
    }


def build_64_root_pilot_bundle() -> dict[str, Any]:
    """Build the complete 64-root DELI-OVERLAY-01 pilot bundle (32 Sudoku + 32 Stagecraft)."""
    firewall = SealedReserveFirewall()
    sudoku = build_sudoku_32_roots(firewall, per_stratum=8)
    stagecraft = build_stagecraft_32_roots(firewall, n_roots=32)

    all_roots = sudoku["roots"] + stagecraft["roots"]
    assert len(all_roots) == 64, f"Expected 64 roots, got {len(all_roots)}"
    assert len({r["root_id"] for r in all_roots}) == 64

    # Deterministic 4-fold root-grouped cross-validation split (stratified within domain & stratum!)
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in all_roots:
        by_bucket.setdefault((r["domain"], r["stratum"]), []).append(r)
    for bucket in by_bucket.values():
        for idx, r in enumerate(bucket):
            r["cv_fold"] = int(idx % 4)
            r["is_eval_holdout_split"] = bool(r["cv_fold"] == 3)  # 48 train / 16 held-out split

    payload = {
        "schema": "deli_overlay_01.pilot64.v1",
        "n_roots": 64,
        "n_sudoku_roots": 32,
        "n_stagecraft_roots": 32,
        "firewall": firewall.summary(),
        "roots": all_roots,
        "stagecraft_plays": stagecraft["plays"],   # 128 plays (32 x 4-play quads)
        "sudoku_step_plays": sudoku["step_plays"], # 128 plays (32 x 4-play intermediate quads)
        "sudoku_grid_plays": sudoku["grid_plays"], #  96 plays (32 x 3-play full-9x9 grid triplets)
        "sudoku_dataset_sha256": sudoku["dataset_sha256"],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["bundle_sha256"] = digest
    return payload
