#!/usr/bin/env python3
"""Pinned schedule definitions for BD-EXIT-02 (`typed` #487 vs `native_prefix` #488)."""
from __future__ import annotations

from typing import Any

P4: tuple[int, ...] = (0, 1, 2, 3)
A4: tuple[int, ...] = (4, 5, 6, 7)
B4: tuple[int, ...] = (8, 9, 10, 11)
M4: tuple[int, ...] = (12, 13, 14, 15)
C8: tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)

Q1_ORDER: tuple[int, ...] = P4 + A4 * 4 + B4 * 2 + M4 * 2 + C8
Q2_ORDER: tuple[int, ...] = P4 + (A4 * 2 + B4 + M4) * 2 + C8

# Exact 4-layer stage segments on each arm's 44-visit trunk (k=0..7, v_end=7+4k)
def get_physical_order(arm_name: str) -> tuple[int, ...]:
    return Q1_ORDER if "q1" in arm_name.lower() else Q2_ORDER


def get_ladder(arm_name: str, schedule_type: str) -> list[dict[str, Any]]:
    """Return online-causal decision ladder sitting directly on the 44-visit trunk.

    Each entry specifies:
      - `step`: 0..S-1
      - `name`: human label
      - `visit`: last trunk visit completed at this decision boundary (7 + 4k)
      - `stage_k`: trunk stage index k in 0..7
      - `tail`: physical blocks executed ONLY if exiting at this step (includes C8)
      - `total_visits`: 4 + 4*(stage_k+1) + len(tail)
      - `gross_saved`: 44 - total_visits
    """
    is_q1 = "q1" in arm_name.lower()
    if schedule_type == "typed":
        if is_q1:
            return [
                {"step": 0, "name": "D0_24v", "visit": 7,  "stage_k": 0, "tail": B4 + M4 + C8, "total_visits": 24, "gross_saved": 20, "stage_tag": "A4_1"},
                {"step": 1, "name": "D1_28v", "visit": 11, "stage_k": 1, "tail": B4 + M4 + C8, "total_visits": 28, "gross_saved": 16, "stage_tag": "A4_2"},
                {"step": 2, "name": "D2_32v", "visit": 15, "stage_k": 2, "tail": B4 + M4 + C8, "total_visits": 32, "gross_saved": 12, "stage_tag": "A4_3"},
                {"step": 3, "name": "D3_36v", "visit": 23, "stage_k": 4, "tail": M4 + C8,      "total_visits": 36, "gross_saved": 8,  "stage_tag": "B4_1"},
                {"step": 4, "name": "D4_40v", "visit": 31, "stage_k": 6, "tail": C8,           "total_visits": 40, "gross_saved": 4,  "stage_tag": "M4_1"},
                {"step": 5, "name": "D5_44v", "visit": 35, "stage_k": 7, "tail": C8,           "total_visits": 44, "gross_saved": 0,  "stage_tag": "M4_2"},
            ]
        return [
            {"step": 0, "name": "D0_24v", "visit": 7,  "stage_k": 0, "tail": B4 + M4 + C8, "total_visits": 24, "gross_saved": 20, "stage_tag": "A4_1_c1"},
            {"step": 1, "name": "D1_28v", "visit": 19, "stage_k": 3, "tail": C8,           "total_visits": 28, "gross_saved": 16, "stage_tag": "M4_1_c1"},
            {"step": 2, "name": "D2_40v", "visit": 23, "stage_k": 4, "tail": B4 + M4 + C8, "total_visits": 40, "gross_saved": 4,  "stage_tag": "A4_1_c2"},
            {"step": 3, "name": "D3_44v", "visit": 35, "stage_k": 7, "tail": C8,           "total_visits": 44, "gross_saved": 0,  "stage_tag": "M4_2_c2"},
        ]
    elif schedule_type == "native_prefix":
        order = Q1_ORDER if is_q1 else Q2_ORDER
        rows = []
        for k in range(8):
            v = 7 + 4 * k
            tot = 16 + 4 * k
            rows.append({
                "step": k,
                "name": f"P{k}_{tot}v",
                "visit": v,
                "stage_k": k,
                "tail": C8,
                "total_visits": tot,
                "gross_saved": 44 - tot,
                "stage_tag": f"phys{order[v]}_v{v}",
            })
        return rows
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type}")


def get_fixed_reference_schedules(arm_name: str) -> dict[str, tuple[int, ...]]:
    """Fixed schedules including #487's 12v-saved (32v) and #488's ~33v (32v/36v) comparators."""
    if "q1" in arm_name.lower():
        return {
            "full_44v": Q1_ORDER,
            "fixed_typed_28v": P4 + A4 * 2 + B4 + M4 + C8,
            "fixed_typed_32v": P4 + A4 * 3 + B4 + M4 + C8,  # #487 save_12v fixed typed!
            "fixed_typed_36v": P4 + A4 * 4 + B4 + M4 + C8,
            "fixed_prefix_28v": Q1_ORDER[:20] + C8,
            "fixed_prefix_32v": Q1_ORDER[:24] + C8,
            "fixed_prefix_36v": Q1_ORDER[:28] + C8,
        }
    return {
        "full_44v": Q2_ORDER,
        "fixed_typed_28v": P4 + A4 * 2 + B4 + M4 + C8,          # #487 D1_28v
        "fixed_typed_36v": P4 + (A4 * 1 + B4 + M4) * 2 + C8,    # #487 phase0b D2_36v (non-prefix typed!)
        "fixed_typed_40v": P4 + A4 * 2 + B4 + M4 + A4 + B4 + M4 + C8,
        "fixed_prefix_28v": Q2_ORDER[:20] + C8,                 # Cycle-1 M4 peak!
        "fixed_prefix_32v": Q2_ORDER[:24] + C8,
        "fixed_prefix_36v": Q2_ORDER[:28] + C8,
    }
