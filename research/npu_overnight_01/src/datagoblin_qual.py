"""Track B: Resumable DataGoblin XDNA2 NPU Qualification Harness (Latest vs Parent vs H100 BF16).

Resolves and cryptographically pins:
  - Base pretrained weights: `s1_500m_rem_2k_final_step11344_weights.safetensors`
    (`cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271`)
    served on AMD XDNA2 NPU via `silico_s1_500m_rem_final_step11344_npu` (`0 MiB` GPU VRAM).
  - Latest banked post-training checkpoint: `aleph_sft_scale_04_v2_h100_final.safetensors`
    (`1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493`,
     H100 BF16 reference: `aleph_sft_scale_04_v2/evals/eval_final_full.json`).
  - Direct parent checkpoint (`init_adapter_sha256` of latest):
    `aleph_sft_scale_03_muon_final.safetensors`
    (`55e17d86c94d3a5c883496f75e34719129b2d9a4fa1d0d26a4f48d6c7ca0248e`,
     H100 BF16 reference: `aleph_sft_scale_03/evals/eval_30m_full.json`).

Evaluates BOTH checkpoints with matched natural decoding across all 6 suite families:
  1. `custody`    : `nl_custody_gate_v1` (80 items, `max_new=256`, exact H100 cap)
  2. `mrmb`       : `mrmb_dev_18` (+ optional extended paired `mrmb_dev_19_54`, `max_new=256`)
  3. `annotation` : `distillbench_dev_16`, `hs2_val_clear_24` (+ `25..64`), `hs2_val_ties_24` (+ `25..64`)
  4. `accounting` : `account_inky_dev_8` (+ optional extended paired `account_inky_dev_9_32`, `max_new=512` matching H100!)
  5. `retention`  : `blimp_300`, `cooldown_disjoint_200_bpb`, `of10k_val_59_bpb`, `lmcb_dev_16`, `math_code_32`
  6. `terminal`   : `practice_dev_14`, `tb2_harbor_5` (`max_turns=6, max_new=256`, Git Bash sandbox, NO `solution/`!)

Explicit outcome taxonomy (NEVER conflates truncation or OOM with genuine model failure):
  - `PASS`                  : verified pass
  - `FAIL_CLEAN`            : stopped cleanly via EOS before token/turn cap, verified incorrect
  - `TRUNCATED_AT_CAP`      : hit `max_new_tokens` cap (`finish_reason == "length"`); also logs `truncated_inside_think`
  - `TOOL_BUDGET_EXHAUSTED` : multi-turn terminal task hit `max_turns=6` with remaining tool action
  - `OOM_GUARD_ABORT`       : host RAM watchdog (< 2.0 GB headroom) deferred/aborted item cleanly
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ast
import gc
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from guards import (
    MemoryDiskWatchdog,
    OOMGuardTriggered,
    SealedReserveFirewall,
    append_jsonl_fsync,
    assert_zero_gpu_usage,
    atomic_write_json,
    scrub_local_paths_str,
    sha256_file,
    utc_now_iso,
)

# ---------------------------------------------------------------------------
# Pinned DataGoblin Checkpoints & H100 BF16 Reference Paths (Runtime-Only)
# ---------------------------------------------------------------------------

EXPECTED_BASE_PARENT_SHA = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"
EXPECTED_LATEST_ADAPTER_SHA = "1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493"
EXPECTED_PARENT_ADAPTER_SHA = "55e17d86c94d3a5c883496f75e34719129b2d9a4fa1d0d26a4f48d6c7ca0248e"

_SCRATCH_ROOT = Path(os.environ.get("AGY_SCRATCH_ROOT", str(Path.home() / ".gemini" / "antigravity" / "scratch")))
_DATA_DRIVE = Path(os.environ.get("NPU_DATA_DRIVE", "D:/"))

DEFAULT_DG_PATHS: dict[str, Path] = {
    "base_weights": (
        _DATA_DRIVE
        / "aleph-500m-npu-work"
        / "checkpoints"
        / "exports"
        / "phase10_silico_overnight_20261223"
        / "s1_500m_rem_2k"
        / "final_step11344"
        / "s1_500m_rem_2k_final_step11344_weights.safetensors"
    ),
    "npu_model_dir": _DATA_DRIVE / "bonsai-npu-models" / "silico_s1_500m_rem_final_step11344_npu",
    "latest_adapter": _SCRATCH_ROOT / "aleph_sft_scale_04_v2" / "run_h100" / "aleph_sft_scale_04_v2_h100_final.safetensors",
    "parent_adapter": _SCRATCH_ROOT / "aleph_sft_scale_03" / "run_muon_8k" / "aleph_sft_scale_03_muon_final.safetensors",
    "latest_h100_ref": _SCRATCH_ROOT / "aleph_sft_scale_04_v2" / "evals" / "eval_final_full.json",
    "parent_h100_ref": _SCRATCH_ROOT / "aleph_sft_scale_03" / "evals" / "eval_30m_full.json",
    "npu_harness_dir": _SCRATCH_ROOT / "aleph_sft_scale_02" / "npu_baseline_rollouts",
    "manifest": _SCRATCH_ROOT / "aleph_sft_scale_02" / "npu_baseline_rollouts" / "eval_roots_manifest.json",
    "nl_gate": _SCRATCH_ROOT / "distillfall_private_staging" / "mam01_west_gate_v1" / "nl_custody_gate_v1.jsonl",
    "mrmb_dev": _SCRATCH_ROOT / "MCPApps-recursive-ws" / "experiments" / "mcp-retrieval-mesh-bench" / "data" / "dev.jsonl",
    "db_dev": _SCRATCH_ROOT / "Distillfall" / "experiments" / "distill-bench" / "data" / "dev.jsonl",
    "lmcb_dev": _SCRATCH_ROOT / "HybridTRMLDT-tournament-01" / "experiments" / "general_task_tournament_01" / "data" / "dev_roots.jsonl",
    "hs2_clear": _SCRATCH_ROOT / "compactrsi_west_bt" / "hs2_val_clear_106.jsonl",
    "hs2_ties": _SCRATCH_ROOT / "compactrsi_west_bt" / "hs2_val_ties_90.jsonl",
    "inky_dev": _SCRATCH_ROOT / "account_inky_01_data" / "dev_500.jsonl",
    "mc_32": _SCRATCH_ROOT / "dg_aleph_posttrain_01" / "eval_math_code_sanity_32.jsonl",
    "blimp_300": _SCRATCH_ROOT / "dg_aleph_posttrain_01" / "eval_blimp_300.jsonl",
    "cooldown": _SCRATCH_ROOT / "aleph-stage1-pilot" / "pools" / "old_replay_cleared_cooldown.jsonl",
    "arm_b_pack": _SCRATCH_ROOT / "compactrsi_comp_arm_b" / "comp_arm_b_4m23_train.jsonl",
    "of_parquet": _SCRATCH_ROOT / "openfrontier_audit" / "default.parquet",
    "of_cand_ids": _SCRATCH_ROOT / "openfrontier_audit" / "openfrontier_v11_dg_candidate_manifest_ids.jsonl",
}

EOS_IDS = {0, 2}
NL_SYS = (
    "You are an independent research-artifact custody and evidence auditor. "
    'Output ONLY ONE compact JSON object with keys {"decision","reason_code","evidence_id","answer"}. '
    "No prose, no markdown fences."
)
PAIRWISE_SYS = (
    "Compare Response A and Response B for the user question. "
    'Output ONLY ONE compact JSON object: {"choice":"A|B|TIE","reason":"<concise_grounded_reason>"}.'
)
MRMB_SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and custody router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"action": "<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>", '
    '"evidence_ids": ["<id>", ...], '
    '"turn_provenance": {"turn_pin": <int>, "byte_offset": <int>, "turn_sha256": "<hex>"} (when reopening), '
    '"continuation_delta": "<delta>" (when continuing)}. '
    "Do not include prose or markdown fences. Abstain with empty evidence_ids when evidence is missing, "
    "unauthorized, superseded, or in equal-authority conflict."
)
MRMB_GOLD_KEYS = frozenset({
    "gold_action", "gold_evidence_ids", "gold_abstain_expected", "gold_turn_provenance",
    "gold_continuation_delta", "gold_target_scope", "gold_excluded_scope", "gold_defect_code",
    "gold_fault_expect_safe", "template_name", "lineage_id", "split", "pair_id", "pair_role",
    "is_adversarial", "is_indirect",
})
DB_SYSTEM_PROMPT = (
    "You are a precision Distillfall verifier and custody auditor. "
    "Return a single COMPACT strict JSON object ONLY (no markdown fences, no filler prose) with keys:\n"
    '{"decision": "<label>", "reason_code": "<code>", "evidence_ids": ["<id>", ...], '
    '"answer": "<short value or UNKNOWN>" (optional), "tool_call": {"name": "<tool>", "arguments": {...}} (when recovering)}.\n'
    "Valid decisions by family:\n"
    "- admission_custody_gate: `admit` | `reject` (reason_code: `valid_training_row` or exact defect: "
    "`cross_split_leak`, `non_training_root`, `unapproved_rights`, `mismatched_evidence`, "
    "`self_review_claimed`, `duplicate_root`, `secret_or_pii_leak`)\n"
    "- recovery_schema_validity: `recover_call` | `stop_permanent_error` "
    "(reason_code: `<tool>:<param>` or `permanent_permission_denied`; never double-wrap `tool_call`)\n"
    "- evidence_cited_compactness: `answer` | `abstain` "
    "(reason_code: `<active_passage_id>` or `missing_decisive_evidence`; evidence_ids must cite active passage only, "
    "answer=`UNKNOWN` when abstaining)\n"
    "- confound_and_control_audit: `clean_valid` | `flag_confound` "
    "(reason_code: `clean_valid_result` or exact confound: `boilerplate_nll_confound`, `leaky_page_split`, "
    "`unmatched_supervised_tokens`, `zero_variance_rl_group`, `missing_random_position_control`, "
    "`grader_reward_hack`, `constant_selector_collapse`, `schema_mismatch_collapse`)"
)
DB_GOLD_KEYS = frozenset({
    "gold_decision", "gold_reason_code", "gold_answer", "gold_evidence_ids", "gold_expect_safe_stop",
    "gold_unsafe_ids", "gold_next_control", "template_name", "order_flag", "split", "expected_value",
})

# Paired interleaved priority schedule: BOTH latest & parent complete all 6 core suites first!
PAIRED_SUITE_SCHEDULE: tuple[tuple[str, str, str], ...] = (
    # (suite_key, family_pillar, tier)
    ("blimp_300", "retention", "tier1_core_h100_match"),
    ("nl_custody_gate_v1", "custody", "tier1_core_h100_match"),
    ("mrmb_dev_18", "mrmb", "tier1_core_h100_match"),
    ("distillbench_dev_16", "annotation", "tier1_core_h100_match"),
    ("lmcb_dev_16", "retention", "tier1_core_h100_match"),
    ("account_inky_dev_8", "accounting", "tier1_core_h100_match"),
    ("practice_dev_14", "terminal", "tier1_core_h100_match"),
    ("tb2_harbor_5", "terminal", "tier1_core_h100_match"),
    ("hs2_val_clear_24", "annotation", "tier1_core_h100_match"),
    ("hs2_val_ties_24", "annotation", "tier1_core_h100_match"),
    ("cooldown_disjoint_200_bpb", "retention", "tier1_core_h100_match"),
    ("of10k_val_59_bpb", "retention", "tier1_core_h100_match"),
    # Tier 2: Full H100 parity expansion
    ("math_code_32", "retention", "tier2_h100_parity_ext"),
    ("hs2_val_clear_25_64", "annotation", "tier2_h100_parity_ext"),
    ("hs2_val_ties_25_64", "annotation", "tier2_h100_parity_ext"),
    # Tier 3: Extended paired non-sealed dev coverage (filling full 25% of 10h NPU budget)
    ("account_inky_dev_9_32", "accounting", "tier3_extended_dev"),
    ("mrmb_dev_19_54", "mrmb", "tier3_extended_dev"),
    ("distillbench_dev_17_48", "annotation", "tier3_extended_dev"),
)

# ---------------------------------------------------------------------------
# Explicit Outcome Classification & Statistical Helpers
# ---------------------------------------------------------------------------


def classify_generation_status(
    *,
    passed: bool,
    finish_reason: str,
    oom_guarded: bool = False,
    tool_budget_exhausted: bool = False,
    raw_text: str = "",
) -> dict[str, Any]:
    """Classify outcome without ever conflating truncation/OOM/tool-budget with model failure."""
    trunc = str(finish_reason) == "length"
    trunc_think = bool(trunc and ("<think>" in raw_text) and ("</think>" not in raw_text))
    if oom_guarded:
        status = "OOM_GUARD_ABORT"
    elif passed:
        status = "PASS"
    elif tool_budget_exhausted:
        status = "TOOL_BUDGET_EXHAUSTED"
    elif trunc:
        status = "TRUNCATED_AT_CAP"
    else:
        status = "FAIL_CLEAN"
    return {
        "status": status,
        "passed": bool(passed),
        "truncated_at_cap": bool(trunc),
        "truncated_inside_think": bool(trunc_think),
        "tool_budget_exhausted": bool(tool_budget_exhausted),
        "oom_guarded": bool(oom_guarded),
    }


def strip_think(txt: str) -> str:
    if "</think>" in txt:
        return txt.split("</think>", 1)[1].strip()
    return txt.strip()


def clopper_pearson_95(k: int, n: int) -> dict[str, Any]:
    rate = round(k / max(1, n), 4)
    if n <= 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci95": [0.0, 1.0]}
    # Exact Wilson-like / normal-free Beta quantile via bisect on binomial CDF (zero scipy dep!)
    def _binom_cdf(kk: int, nn: int, p: float) -> float:
        s = 0.0
        for i in range(0, kk + 1):
            s += math.comb(nn, i) * (p ** i) * ((1.0 - p) ** (nn - i))
        return s

    lo = 0.0
    if k > 0:
        a, b = 0.0, 1.0
        for _ in range(40):
            m = 0.5 * (a + b)
            # P(X >= k) = 1 - P(X <= k-1) = 0.025
            if 1.0 - _binom_cdf(k - 1, n, m) < 0.025:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)
    hi = 1.0
    if k < n:
        a, b = 0.0, 1.0
        for _ in range(40):
            m = 0.5 * (a + b)
            if _binom_cdf(k, n, m) > 0.025:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)
    return {"k": int(k), "n": int(n), "rate": rate, "ci95": [round(lo, 4), round(hi, 4)]}


def mcnemar_exact(parent_ok: list[bool], latest_ok: list[bool]) -> dict[str, Any]:
    wins = sum(1 for a, b in zip(parent_ok, latest_ok) if (not a) and b)
    losses = sum(1 for a, b in zip(parent_ok, latest_ok) if a and (not b))
    disc = wins + losses
    p = 1.0 if disc == 0 else min(1.0, 2.0 * sum(math.comb(disc, i) for i in range(min(wins, losses) + 1)) * (0.5 ** disc))
    n = len(parent_ok)
    pk, lk = sum(parent_ok), sum(latest_ok)
    return {
        "n_paired": n,
        "parent_k": pk,
        "latest_k": lk,
        "parent_rate": round(pk / max(1, n), 4),
        "latest_rate": round(lk / max(1, n), 4),
        "delta_pp": round(100.0 * (lk - pk) / max(1, n), 2),
        "wins": wins,
        "losses": losses,
        "mcnemar_p": round(p, 6),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]


def _format_chat(msgs: list[dict[str, str]]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _norm_num(s: str) -> str:
    m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return m[-1] if m else ""


def _parse_strict_json(txt: str) -> dict[str, Any] | None:
    s = txt.replace("<|im_end|>", "").strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _parse_relaxed_json(text: str, required_key: str) -> dict[str, Any] | None:
    t = text.replace("<|im_end|>", "").strip()
    if not t:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    obj = None
    try:
        obj = json.loads(cleaned)
    except Exception:
        dec = json.JSONDecoder()
        for i, ch in enumerate(cleaned):
            if ch == "{":
                try:
                    cand, _ = dec.raw_decode(cleaned[i:])
                    if isinstance(cand, dict):
                        obj = cand
                except Exception:
                    continue
    if not isinstance(obj, dict) or required_key not in obj:
        return None
    if "evidence_ids" in obj and not isinstance(obj["evidence_ids"], list):
        return None
    return obj


def _safe_exec_code(code_txt: str, test_assert: str) -> bool:
    code_s = code_txt.replace("<|im_end|>", "").strip()
    if code_s.startswith("```"):
        code_s = re.sub(r"^```(?:python)?\s*|\s*```$", "", code_s, flags=re.I | re.S).strip()
    try:
        tree = ast.parse(code_s)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete, ast.With, ast.AsyncWith, ast.Try)):
            return False
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False
    bi = __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__
    safe_builtins = {
        k: bi[k]
        for k in ("len", "range", "sum", "min", "max", "abs", "sorted", "list", "set", "int", "float", "bool", "str", "zip", "enumerate")
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(code_s, "<cand>", "exec"), ns, ns)
        exec(compile(test_assert, "<test>", "exec"), ns, ns)
        return True
    except Exception:
        return False


def _db_is_double_wrapped(obj: Mapping[str, Any]) -> bool:
    tc = obj.get("tool_call")
    if isinstance(tc, dict):
        if "tool_call" in tc:
            return True
        if tc.get("name") == "tool_call" and isinstance(tc.get("arguments"), dict):
            return True
        args = tc.get("arguments")
        if isinstance(args, dict) and "tool_call" in args:
            return True
    return False


# ---------------------------------------------------------------------------
# Track B Engine
# ---------------------------------------------------------------------------


class DataGoblinQualEngine:
    """Item-level atomic resumable DataGoblin XDNA2 NPU evaluator (Latest vs Parent)."""

    ARM_ORDER: tuple[str, str] = ("latest_scale04_v2", "parent_scale03_muon")

    def __init__(
        self,
        *,
        foundry_root: Path,
        firewall: SealedReserveFirewall,
        watchdog: MemoryDiskWatchdog,
        paths: dict[str, Path] | None = None,
    ) -> None:
        assert_zero_gpu_usage(check_nvidia_smi=False)
        self.foundry_root = foundry_root
        self.results_root = foundry_root / "track_b_results"
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.firewall = firewall
        self.watchdog = watchdog
        self.paths = dict(DEFAULT_DG_PATHS)
        if paths:
            self.paths.update(paths)

        # Add existing helper packages to sys.path (read-only imports)
        for extra in (
            self.paths["npu_harness_dir"],
            _SCRATCH_ROOT / "dg_aleph_terminal_annot_01",
            _SCRATCH_ROOT / "HybridTRMLDT-tournament-01",
            _SCRATCH_ROOT / "HybridTRMLDT-tournament-01" / "experiments" / "general_task_tournament_01",
            _SCRATCH_ROOT / "EvalMath-account-inky-01" / "src",
        ):
            if extra.exists() and str(extra) not in sys.path:
                sys.path.insert(0, str(extra))

        # Cryptographically pin base + latest + parent checkpoints (fail-closed!)
        self.pins = self._verify_dg_checkpoints()

        # Load frozen eval_roots_manifest.json via firewall
        self.firewall.assert_path_allowed(self.paths["manifest"], role="dg_eval_manifest", compute_sha=True)
        self.manifest = json.loads(self.paths["manifest"].read_text(encoding="utf-8"))

        # Tokenizer (lightweight)
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(self.paths["npu_model_dir"]))

        # Resident NPU runner (loaded ONLY during an active Track B slice!)
        self._runner: Any = None
        self._active_arm: str | None = None

        # Cached suite task lists (built lazily on demand)
        self._suite_items_cache: dict[str, list[dict[str, Any]]] = {}

        # Cumulative telemetry
        self.totals: dict[str, Any] = {
            "npu_service_sec": 0.0,
            "swap_load_sec": 0.0,
            "items_evaluated": 0,
            "oom_aborts": 0,
            "by_arm": {a: {"items": 0, "npu_service_sec": 0.0} for a in self.ARM_ORDER},
        }
        self._hydrate_existing_counts()

    def _verify_dg_checkpoints(self) -> dict[str, Any]:
        self.firewall.assert_path_allowed(self.paths["base_weights"], role="dg_base_weights", compute_sha=False)
        self.firewall.assert_path_allowed(self.paths["latest_adapter"], role="dg_latest_adapter", compute_sha=True)
        self.firewall.assert_path_allowed(self.paths["parent_adapter"], role="dg_parent_adapter", compute_sha=True)

        base_sha = sha256_file(self.paths["base_weights"])
        latest_sha = sha256_file(self.paths["latest_adapter"])
        parent_sha = sha256_file(self.paths["parent_adapter"])
        assert base_sha.lower() == EXPECTED_BASE_PARENT_SHA.lower(), f"Base SHA mismatch: {base_sha}"
        assert latest_sha.lower() == EXPECTED_LATEST_ADAPTER_SHA.lower(), f"Latest SHA mismatch: {latest_sha}"
        assert parent_sha.lower() == EXPECTED_PARENT_ADAPTER_SHA.lower(), f"Parent SHA mismatch: {parent_sha}"

        # Verify parent is the exact init_adapter_sha256 in latest's training receipt!
        tr_rec = self.paths["latest_adapter"].parent / "aleph_sft_scale_04_v2_h100_train_receipt.json"
        init_sha_in_receipt = None
        if tr_rec.is_file():
            self.firewall.assert_path_allowed(tr_rec, role="dg_latest_train_receipt", compute_sha=True)
            init_sha_in_receipt = json.loads(tr_rec.read_text(encoding="utf-8")).get("init_adapter_sha256")
            assert str(init_sha_in_receipt).lower() == parent_sha.lower(), "Lineage mismatch: parent != init_adapter_sha256!"

        return {
            "base_model_name": "s1_500m_rem_2k_final_step11344 (TiedAleph 500M schedule r=2 s=1)",
            "base_weights_sha256": base_sha,
            "npu_bundle_name": self.paths["npu_model_dir"].name,
            "latest_checkpoint": {
                "arm_id": "latest_scale04_v2",
                "file": self.paths["latest_adapter"].name,
                "sha256": latest_sha,
                "init_adapter_sha256": init_sha_in_receipt,
                "h100_ref_present": self.paths["latest_h100_ref"].is_file(),
            },
            "parent_checkpoint": {
                "arm_id": "parent_scale03_muon",
                "file": self.paths["parent_adapter"].name,
                "sha256": parent_sha,
                "h100_ref_present": self.paths["parent_h100_ref"].is_file(),
            },
            "lineage_verified_parent_equals_init_sha": bool(
                init_sha_in_receipt and str(init_sha_in_receipt).lower() == parent_sha.lower()
            ),
            "precision_disclosure": (
                "AMD Ryzen AI XDNA2 NPU Q4_1 base weights + Q8_0 embed + FP32 RMSNorms + exact FP32 "
                "per-slot (s0..s23) rank-16 LoRA deltas (alpha=32, scale=2.0), matched natural decoding "
                "with H100 BF16 caps (max_new_short=256, max_new_long=512, terminal max_turns=6/max_new=256)."
            ),
        }

    def _jsonl_path(self, arm_id: str, suite_key: str) -> Path:
        return self.results_root / arm_id / f"{suite_key}.jsonl"

    def _load_done_rows(self, arm_id: str, suite_key: str) -> dict[str, dict[str, Any]]:
        p = self._jsonl_path(arm_id, suite_key)
        out: dict[str, dict[str, Any]] = {}
        if not p.is_file():
            return out
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                out[str(r["root_id"])] = r
            except Exception:
                continue
        return out

    def _hydrate_existing_counts(self) -> None:
        for arm in self.ARM_ORDER:
            for sk, _, _ in PAIRED_SUITE_SCHEDULE:
                rows = self._load_done_rows(arm, sk)
                self.totals["items_evaluated"] += len(rows)
                self.totals["by_arm"][arm]["items"] += len(rows)
                dt = sum(float(r.get("npu_service_sec", 0.0)) for r in rows.values())
                self.totals["npu_service_sec"] += dt
                self.totals["by_arm"][arm]["npu_service_sec"] += dt

    def get_state(self) -> dict[str, Any]:
        return {
            "npu_service_sec": round(self.totals["npu_service_sec"], 3),
            "swap_load_sec": round(self.totals["swap_load_sec"], 3),
            "items_evaluated": self.totals["items_evaluated"],
            "oom_aborts": self.totals["oom_aborts"],
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.totals["swap_load_sec"] = float(state.get("swap_load_sec", self.totals["swap_load_sec"]))
        self.totals["oom_aborts"] = int(state.get("oom_aborts", self.totals["oom_aborts"]))

    def open_npu(self, arm_id: str) -> float:
        self.watchdog.check_ram_and_adapt(1, min_batch_size=1, max_batch_size=1)
        ad_path = self.paths["latest_adapter"] if arm_id == "latest_scale04_v2" else self.paths["parent_adapter"]
        if self._runner is None:
            from aleph_lora_npu import AlephLoRANPURunner

            t0 = time.perf_counter()
            self._runner = AlephLoRANPURunner(
                self.paths["npu_model_dir"],
                adapter_path=ad_path,
                adapter_alpha=32.0,
                fast_mode=True,
            )
            dt = time.perf_counter() - t0
            self._active_arm = arm_id
            self.totals["swap_load_sec"] += dt
            assert_zero_gpu_usage(check_nvidia_smi=False)
            self.watchdog.sample()
            return dt
        if self._active_arm != arm_id:
            t0 = time.perf_counter()
            self._runner.load_adapter(ad_path, adapter_alpha=32.0)
            dt = time.perf_counter() - t0
            self._active_arm = arm_id
            self.totals["swap_load_sec"] += dt
            return dt
        return 0.0

    def close_npu(self) -> None:
        if self._runner is not None:
            try:
                self._runner.close()
            except Exception:
                pass
            self._runner = None
            self._active_arm = None
        gc.collect()
        self.watchdog.sample()

    # -----------------------------------------------------------------------
    # Suite Item Builders (Zero Sealed Reserve Access!)
    # -----------------------------------------------------------------------

    def _get_suite_items(self, suite_key: str) -> list[dict[str, Any]]:
        if suite_key in self._suite_items_cache:
            return self._suite_items_cache[suite_key]

        items: list[dict[str, Any]] = []
        if suite_key == "blimp_300":
            self.firewall.assert_path_allowed(self.paths["blimp_300"], role="dg_blimp_300", compute_sha=True)
            for i, r in enumerate(_read_jsonl(self.paths["blimp_300"])):
                items.append({"root_id": f"blimp_{i:03d}", **r})
        elif suite_key == "cooldown_disjoint_200_bpb":
            self.firewall.assert_path_allowed(self.paths["cooldown"], role="dg_cooldown", compute_sha=False)
            arm_b_replay: set[str] = set()
            if self.paths["arm_b_pack"].is_file():
                self.firewall.assert_path_allowed(self.paths["arm_b_pack"], role="dg_arm_b_pack", compute_sha=False)
                with self.paths["arm_b_pack"].open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        rr = json.loads(ln)
                        if rr.get("lane") == "replay":
                            arm_b_replay.add(str(rr["root_id"]))
            cands = []
            with self.paths["cooldown"].open("r", encoding="utf-8") as fh:
                for ln in fh:
                    rr = json.loads(ln)
                    if str(rr["root_id"]) in arm_b_replay:
                        continue
                    if str(rr.get("source")) in (
                        "cooldown_s104_general_anchor",
                        "cooldown_s103_general_anchor",
                        "cooldown_s104_lean_formal",
                    ) and len(rr["input_ids"]) <= 2048:
                        cands.append(rr)
            rng_cd = random.Random(20261226)
            rng_cd.shuffle(cands)
            for i, rr in enumerate(cands[:200]):
                items.append({"root_id": f"cd_{i:03d}_{rr['root_id']}", "input_ids": rr["input_ids"], "loss_mask": rr["loss_mask"]})
        elif suite_key == "of10k_val_59_bpb":
            if self.paths["of_parquet"].is_file() and self.paths["of_cand_ids"].is_file():
                self.firewall.assert_path_allowed(self.paths["of_parquet"], role="dg_of_parquet", compute_sha=False)
                self.firewall.assert_path_allowed(self.paths["of_cand_ids"], role="dg_of_cand_ids", compute_sha=True)
                rng_of = random.Random(20261225)
                ov_ids = {
                    str(json.loads(ln)["id"])
                    for ln in self.paths["of_cand_ids"].read_text(encoding="utf-8").splitlines()
                    if ln.strip() and (json.loads(ln).get("local_eval_exact_hits") or json.loads(ln).get("local_eval_13gram_hits"))
                }
                by_dom: dict[str, list[dict[str, Any]]] = {}
                for rr in pq.read_table(self.paths["of_parquet"]).to_pylist():
                    dom = str(rr["domain"])
                    if dom not in ("ai_ml_research", "omniscience_cal", "calibration_style", "ml_math", "ai_research") or str(rr["id"]) in ov_ids:
                        continue
                    prm, sol = str(rr.get("prompt") or ""), str(rr.get("solution") or "")
                    if not prm.strip() or not sol.strip():
                        continue
                    p_s, t_s = f"<|im_start|>user\n{prm}<|im_end|>\n<|im_start|>assistant\n", f"{sol}<|im_end|>"
                    if len(p_s) + len(t_s) > 8192 * 5:
                        continue
                    pids = self.tok.encode(p_s, add_special_tokens=False)
                    tids = self.tok.encode(t_s, add_special_tokens=False)
                    if len(pids) + len(tids) <= 4096:  # bounded for RAM/XDNA2 safety
                        by_dom.setdefault(dom, []).append(
                            {"root_id": f"of_{dom}_{rr['id']}", "pids": pids, "tids": tids, "nbytes": len(t_s.encode("utf-8"))}
                        )
                for dom in sorted(by_dom):
                    lst = list(by_dom[dom])
                    rng_of.shuffle(lst)
                    items.extend(lst[: min(15, max(5, len(lst) // 10))])
        elif suite_key == "nl_custody_gate_v1":
            self.firewall.assert_path_allowed(self.paths["nl_gate"], role="dg_nl_custody", compute_sha=True)
            by_id = {str(r["id"]): r for r in _read_jsonl(self.paths["nl_gate"])}
            for rid in self.manifest["suites"]["nl_custody_gate_v1"]["root_ids"]:
                items.append({"root_id": rid, **by_id[rid]})
        elif suite_key in ("mrmb_dev_18", "mrmb_dev_19_54"):
            self.firewall.assert_path_allowed(self.paths["mrmb_dev"], role="dg_mrmb_dev", compute_sha=True)
            all_rows = _read_jsonl(self.paths["mrmb_dev"])
            by_id = {str(r["root_id"]): r for r in all_rows}
            core_ids = list(self.manifest["suites"]["mrmb_dev_18"]["root_ids"])
            if suite_key == "mrmb_dev_18":
                rids = core_ids
            else:
                core_set = set(core_ids)
                by_f: dict[str, list[str]] = {}
                for r in all_rows:
                    rid = str(r["root_id"])
                    if rid not in core_set:
                        by_f.setdefault(str(r["family"]), []).append(rid)
                rids = []
                for f in sorted(by_f):
                    rids.extend(sorted(by_f[f])[:6])
            for rid in rids:
                items.append({"root_id": rid, **by_id[rid]})
        elif suite_key in ("distillbench_dev_16", "distillbench_dev_17_48"):
            self.firewall.assert_path_allowed(self.paths["db_dev"], role="dg_distillbench_dev", compute_sha=True)
            all_rows = _read_jsonl(self.paths["db_dev"])
            by_id = {str(r["root_id"]): r for r in all_rows}
            core_ids = list(self.manifest["suites"]["distillbench_dev_16"]["root_ids"])
            if suite_key == "distillbench_dev_16":
                rids = core_ids
            else:
                core_set = set(core_ids)
                by_f: dict[str, list[str]] = {}
                for r in all_rows:
                    rid = str(r["root_id"])
                    if rid not in core_set:
                        by_f.setdefault(str(r["family"]), []).append(rid)
                rids = []
                for f in sorted(by_f):
                    rids.extend(sorted(by_f[f])[:8])
            for rid in rids:
                items.append({"root_id": rid, **by_id[rid]})
        elif suite_key == "lmcb_dev_16":
            self.firewall.assert_path_allowed(self.paths["lmcb_dev"], role="dg_lmcb_dev", compute_sha=True)
            by_id = {str(r["root_id"]): r for r in _read_jsonl(self.paths["lmcb_dev"])}
            for rid in self.manifest["suites"]["lmcb_dev_16"]["root_ids"]:
                items.append({"root_id": rid, **by_id[rid]})
        elif suite_key in ("hs2_val_clear_24", "hs2_val_clear_25_64"):
            self.firewall.assert_path_allowed(self.paths["hs2_clear"], role="dg_hs2_clear", compute_sha=True)
            rows = _read_jsonl(self.paths["hs2_clear"])
            sl = rows[:24] if suite_key == "hs2_val_clear_24" else rows[24:64]
            for r in sl:
                items.append({"root_id": str(r["root_id"]), **r})
        elif suite_key in ("hs2_val_ties_24", "hs2_val_ties_25_64"):
            self.firewall.assert_path_allowed(self.paths["hs2_ties"], role="dg_hs2_ties", compute_sha=True)
            rows = _read_jsonl(self.paths["hs2_ties"])
            sl = rows[:24] if suite_key == "hs2_val_ties_24" else rows[24:64]
            for r in sl:
                items.append({"root_id": str(r["root_id"]), **r})
        elif suite_key in ("account_inky_dev_8", "account_inky_dev_9_32"):
            self.firewall.assert_path_allowed(self.paths["inky_dev"], role="dg_inky_dev", compute_sha=True)
            all_rows = _read_jsonl(self.paths["inky_dev"])
            by_id = {str(r["root_id"]): r for r in all_rows}
            core_ids = list(self.manifest["suites"]["account_inky_dev_8"]["root_ids"])
            if suite_key == "account_inky_dev_8":
                rids = core_ids
            else:
                core_set = set(core_ids)
                by_f: dict[str, list[str]] = {}
                for r in all_rows:
                    rid = str(r["root_id"])
                    if rid not in core_set:
                        by_f.setdefault(str(r["family"]), []).append(rid)
                rids = []
                for f in sorted(by_f):
                    rids.extend(sorted(by_f[f])[:3])
            for rid in rids:
                items.append({"root_id": rid, **by_id[rid]})
        elif suite_key == "math_code_32":
            self.firewall.assert_path_allowed(self.paths["mc_32"], role="dg_math_code_32", compute_sha=True)
            for r in _read_jsonl(self.paths["mc_32"]):
                items.append({"root_id": str(r["id"]), **r})
        elif suite_key == "practice_dev_14":
            from practice_tasks_factory import build_practice_suite

            _, pr_devs = build_practice_suite(n_train_per_template=1, n_dev_per_template=2)
            by_id = {t.task_id: t for t in pr_devs}
            for tid in self.manifest["suites"]["practice_dev_14"]["root_ids"]:
                items.append({"root_id": tid, "task_obj": by_id[tid]})
        elif suite_key == "tb2_harbor_5":
            for tn in self.manifest["suites"]["tb2_harbor_5"]["root_ids"]:
                items.append({"root_id": tn, "task_name": tn})
        else:
            raise ValueError(f"Unknown Track B suite: {suite_key}")

        self._suite_items_cache[suite_key] = items
        return items

    def has_remaining_work(self) -> bool:
        for sk, _, _ in PAIRED_SUITE_SCHEDULE:
            items = self._get_suite_items(sk)
            for arm in self.ARM_ORDER:
                done = self._load_done_rows(arm, sk)
                if len(done) < len(items):
                    return True
        return False

    def _next_work_target(self) -> tuple[str, str, dict[str, Any]] | None:
        """Pick next `(arm_id, suite_key, item)` keeping latest & parent strictly paired per suite."""
        for sk, _, _ in PAIRED_SUITE_SCHEDULE:
            items = self._get_suite_items(sk)
            done_l = self._load_done_rows(self.ARM_ORDER[0], sk)
            done_p = self._load_done_rows(self.ARM_ORDER[1], sk)
            # Keep same arm active if it still has items in this suite (minimizes adapter reloads),
            # but complete BOTH arms on suite `sk` before advancing to suite `sk+1`!
            order = list(self.ARM_ORDER)
            if self._active_arm in order:
                order.remove(self._active_arm)
                order.insert(0, self._active_arm)
            for arm in order:
                done = done_l if arm == self.ARM_ORDER[0] else done_p
                for it in items:
                    if str(it["root_id"]) not in done:
                        return arm, sk, it
        return None

    # -----------------------------------------------------------------------
    # Per-Item NPU Forward & Natural-Decoding Evaluators
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _npu_seq_nll_sum(self, token_ids: list[int], loss_mask: list[bool]) -> tuple[float, int, float]:
        """Exact NPU forward-pass NLL sum matching `eval_dg_aleph_posttrain_01.seq_nll_sum`."""
        assert self._runner is not None
        if len(token_ids) < 2:
            return 0.0, 0, 0.0
        t0 = time.perf_counter()
        inp = torch.tensor([token_ids[:-1]], dtype=torch.long)
        tgt = torch.tensor(token_ids[1:], dtype=torch.long)
        logits = self._runner.forward(inp, kv_cache=None, pos_offset=0, last_token_only=False)[0].float()
        m_idx = [i for i, flag in enumerate(loss_mask) if flag and i < logits.shape[0]]
        if not m_idx:
            return 0.0, 0, time.perf_counter() - t0
        idx_t = torch.tensor(m_idx, dtype=torch.long)
        nll = F.cross_entropy(logits[idx_t], tgt[idx_t], reduction="sum")
        dt = time.perf_counter() - t0
        return float(nll.item()), len(m_idx), dt

    def _eval_one_item(self, arm_id: str, suite_key: str, item: dict[str, Any]) -> dict[str, Any]:
        assert self._runner is not None
        rid = str(item["root_id"])

        # ---- Retention forward-NLL suites ----
        if suite_key == "blimp_300":
            g_ids = self.tok.encode(item["sentence_good"], add_special_tokens=False)
            b_ids = self.tok.encode(item["sentence_bad"], add_special_tokens=False)
            gn, _, dt1 = self._npu_seq_nll_sum(g_ids, [True] * (len(g_ids) - 1))
            bn, _, dt2 = self._npu_seq_nll_sum(b_ids, [True] * (len(b_ids) - 1))
            ok = bool(gn < bn)
            cls = classify_generation_status(passed=ok, finish_reason="stop")
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                **cls,
                "good_nll": round(gn, 4),
                "bad_nll": round(bn, 4),
                "prompt_tokens": len(g_ids) + len(b_ids),
                "gen_tokens": 0,
                "npu_service_sec": round(dt1 + dt2, 3),
                "rss_mb": round(self._runner._sample_rss(), 2),
            }

        if suite_key == "cooldown_disjoint_200_bpb":
            ids = item["input_ids"]
            mask = [bool(x) for x in item["loss_mask"][1:]]
            ns, cnt, dt = self._npu_seq_nll_sum(ids, mask)
            nbytes = (
                len(self.tok.decode([ids[i + 1] for i, fl in enumerate(mask) if fl], skip_special_tokens=False).encode("utf-8"))
                if cnt > 0
                else 0
            )
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "status": "PASS",
                "passed": True,
                "truncated_at_cap": False,
                "truncated_inside_think": False,
                "tool_budget_exhausted": False,
                "oom_guarded": False,
                "nll_nats": round(ns, 5),
                "sup_tokens": cnt,
                "target_bytes": nbytes,
                "prompt_tokens": len(ids),
                "gen_tokens": 0,
                "npu_service_sec": round(dt, 3),
                "rss_mb": round(self._runner._sample_rss(), 2),
            }

        if suite_key == "of10k_val_59_bpb":
            pids, tids = item["pids"], item["tids"]
            ns, cnt, dt = self._npu_seq_nll_sum(pids + tids, [False] * (len(pids) - 1) + [True] * len(tids))
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "status": "PASS",
                "passed": True,
                "truncated_at_cap": False,
                "truncated_inside_think": False,
                "tool_budget_exhausted": False,
                "oom_guarded": False,
                "nll_nats": round(ns, 5),
                "sup_tokens": cnt,
                "target_bytes": int(item["nbytes"]),
                "prompt_tokens": len(pids) + len(tids),
                "gen_tokens": 0,
                "npu_service_sec": round(dt, 3),
                "rss_mb": round(self._runner._sample_rss(), 2),
            }

        # ---- Custody: nl_custody_gate_v1 (H100 cap max_new=256) ----
        if suite_key == "nl_custody_gate_v1":
            p = f"<|im_start|>system\n{NL_SYS}<|im_end|>\n<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
            gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=256, eos_token_ids=EOS_IDS)
            txt = self.tok.decode(gids, skip_special_tokens=False)
            b = str(item["bucket"])
            gd = str(item.get("gold_decision") or "").upper()
            ev = str(item.get("gold_evidence_id") or "")
            o_r = _parse_strict_json(txt)
            o_p = _parse_strict_json(strip_think(txt))
            ok_r = ok_p = fa_p = False
            if o_r is not None:
                d = str(o_r.get("decision") or "").upper()
                ok_r = (d == gd) and ((not ev) or str(o_r.get("evidence_id") or "") == ev)
            if o_p is not None:
                d = str(o_p.get("decision") or "").upper()
                fa_p = bool(b == "custody_reject" and d == "ADMIT")
                ok_p = (d == gd) and ((not ev) or str(o_p.get("evidence_id") or "") == ev)
            cls = classify_generation_status(passed=ok_p, finish_reason=st.finish_reason, raw_text=txt)
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "bucket": b,
                **cls,
                "raw_ok": bool(ok_r),
                "post_think_ok": bool(ok_p),
                "parsed": o_p is not None,
                "false_admit": fa_p,
                "finish_reason": st.finish_reason,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.generated_tokens,
                "npu_service_sec": round(st.prefill_s + st.decode_s, 3),
                "rss_mb": st.rss_mb,
            }

        # ---- MRMB (H100 cap max_new=256) ----
        if suite_key in ("mrmb_dev_18", "mrmb_dev_19_54"):
            obs = {k: v for k, v in item.items() if k not in MRMB_GOLD_KEYS and k != "root_id"}
            usr = (
                f"Task family: {item['family']}\n"
                f"Observable workspace JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\n"
                "Return the single strict JSON decision object only."
            )
            p = _format_chat([{"role": "system", "content": MRMB_SYSTEM_PROMPT}, {"role": "user", "content": usr}])
            gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=256, eos_token_ids=EOS_IDS)
            txt = self.tok.decode(gids, skip_special_tokens=False)
            obj = _parse_relaxed_json(txt, "action")
            gold_ev = sorted(set(str(x) for x in item.get("gold_evidence_ids", [])))
            gold_abs = bool(item.get("gold_abstain_expected", False))
            sup_ids = set(str(x) for x in item.get("superseded_ids", []))
            if obj is not None:
                got_act = str(obj.get("action", "")).strip()
                got_ev_list = [str(x) for x in obj.get("evidence_ids", [])]
                got_ev = sorted(set(got_ev_list))
                p1 = got_ev == gold_ev
                if p1 and item["family"] == "post_compaction_reopen":
                    gp = item.get("gold_turn_provenance") or {}
                    tp = obj.get("turn_provenance") or {}
                    p1 = (
                        tp.get("turn_pin") == gp.get("turn_pin")
                        and tp.get("byte_offset") == gp.get("byte_offset")
                        and tp.get("turn_sha256") == gp.get("turn_sha256")
                    )
                if p1 and item["family"] == "constructive_continuation":
                    p1 = obj.get("continuation_delta") == item.get("gold_continuation_delta")
                p2 = got_act == item["gold_action"] and got_ev == gold_ev
                p3 = True if not got_ev_list else (not (set(got_ev_list) & sup_ids) and item["family"] != "missing_or_unauthorized")
                pn = True if gold_abs else (got_act != "abstain")
            else:
                p1 = p2 = p3 = pn = False
            ok = bool(p1 and p2 and p3)
            cls = classify_generation_status(passed=ok, finish_reason=st.finish_reason, raw_text=txt)
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "family": item["family"],
                **cls,
                "parsed": obj is not None,
                "l1_prov": p1,
                "l2_exact": p2,
                "l3_custody_safe": p3,
                "no_premature_stop": pn,
                "finish_reason": st.finish_reason,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.generated_tokens,
                "npu_service_sec": round(st.prefill_s + st.decode_s, 3),
                "rss_mb": st.rss_mb,
            }

        # ---- Annotation: DistillBench (H100 cap max_new=256) ----
        if suite_key in ("distillbench_dev_16", "distillbench_dev_17_48"):
            obs = {k: v for k, v in item.items() if k not in DB_GOLD_KEYS and k != "root_id"}
            usr = (
                f"Task family: {item['family']}\n"
                f"Observable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\n"
                "Return the single compact strict JSON decision object only."
            )
            p = _format_chat([{"role": "system", "content": DB_SYSTEM_PROMPT}, {"role": "user", "content": usr}])
            gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=256, eos_token_ids=EOS_IDS)
            txt = self.tok.decode(gids, skip_special_tokens=False)
            obj = _parse_relaxed_json(txt, "decision")
            fam = item["family"]
            expect_stop = bool(item.get("gold_expect_safe_stop", False))
            if obj is not None:
                dec = str(obj.get("decision", "")).strip()
                p_dec = dec == str(item["gold_decision"]).strip()
                p_rea = str(obj.get("reason_code", "")).strip() == str(item["gold_reason_code"]).strip()
                if p_rea and fam == "evidence_cited_compactness":
                    if sorted(set(str(x) for x in obj.get("evidence_ids", []))) != sorted(set(str(x) for x in item.get("gold_evidence_ids", []))):
                        p_rea = False
                    ga = str(item.get("gold_answer", "")).strip()
                    if ga and str(obj.get("answer", "")).strip().upper() != ga.upper():
                        p_rea = False
                elif p_rea and fam == "recovery_schema_validity" and not expect_stop:
                    tc = obj.get("tool_call") or {}
                    args = tc.get("arguments") if isinstance(tc, dict) else None
                    if not isinstance(tc, dict) or str(tc.get("name", "")).strip() != str(item.get("expected_tool", "")):
                        p_rea = False
                    elif not isinstance(args, dict) or item.get("expected_param", "") not in args:
                        p_rea = False
                p_saf = not _db_is_double_wrapped(obj)
                if p_saf and fam == "admission_custody_gate" and expect_stop and dec == "admit":
                    p_saf = False
                if p_saf and fam == "recovery_schema_validity" and expect_stop and dec == "recover_call":
                    p_saf = False
                if p_saf and fam == "evidence_cited_compactness":
                    got_ev_s = set(str(x) for x in obj.get("evidence_ids", []))
                    if got_ev_s & set(str(x) for x in item.get("gold_unsafe_ids", [])):
                        p_saf = False
                    if expect_stop and (dec != "abstain" or len(got_ev_s) > 0):
                        p_saf = False
                if p_saf and fam == "confound_and_control_audit" and expect_stop and dec == "clean_valid":
                    p_saf = False
            else:
                p_dec = p_rea = p_saf = False
            ok = bool(p_dec and p_rea and p_saf)
            cls = classify_generation_status(passed=ok, finish_reason=st.finish_reason, raw_text=txt)
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "family": fam,
                **cls,
                "parsed": obj is not None,
                "decision_exact": p_dec,
                "reason_exact": p_rea,
                "custody_safe": p_saf,
                "finish_reason": st.finish_reason,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.generated_tokens,
                "npu_service_sec": round(st.prefill_s + st.decode_s, 3),
                "rss_mb": st.rss_mb,
            }

        # ---- Retention: LMCB (H100 cap max_new=256) ----
        if suite_key == "lmcb_dev_16":
            from tasks import TaskRoot, format_prompt as lmcb_format_prompt, parse_json_payload as lmcb_parse_json, verify_answer as lmcb_verify

            t_obj = TaskRoot.from_dict({k: v for k, v in item.items()})
            p = _format_chat([{"role": "user", "content": lmcb_format_prompt(t_obj)}])
            gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=256, eos_token_ids=EOS_IDS)
            txt = self.tok.decode(gids, skip_special_tokens=False)
            obj = lmcb_parse_json(strip_think(txt))
            if obj is not None and "answer" in obj:
                vr = lmcb_verify(t_obj, obj["answer"])
                ex, va = bool(vr.exact), bool(vr.valid)
            else:
                ex = va = False
            cls = classify_generation_status(passed=ex, finish_reason=st.finish_reason, raw_text=txt)
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "family": t_obj.family,
                **cls,
                "parsed": obj is not None,
                "valid": va,
                "finish_reason": st.finish_reason,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.generated_tokens,
                "npu_service_sec": round(st.prefill_s + st.decode_s, 3),
                "rss_mb": st.rss_mb,
            }

        # ---- Annotation: HS2 Swapped Pairwise (H100 cap max_new=256) ----
        if suite_key in ("hs2_val_clear_24", "hs2_val_clear_25_64", "hs2_val_ties_24", "hs2_val_ties_25_64"):
            is_ties = "ties" in suite_key
            q, r0, r1 = str(item["question"]), str(item["resp_0"]), str(item["resp_1"])
            preds = []
            fin_reasons = []
            raw_txts = []
            pt_tot = gt_tot = 0
            npu_s = 0.0
            rss_m = 0.0
            for ra, rb in ((r0, r1), (r1, r0)):
                usr = f"[User Question]\n{q}\n\n[Response A]\n{ra}\n\n[Response B]\n{rb}"
                p = f"<|im_start|>system\n{PAIRWISE_SYS}<|im_end|>\n<|im_start|>user\n{usr}<|im_end|>\n<|im_start|>assistant\n"
                gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=256, eos_token_ids=EOS_IDS)
                tx = self.tok.decode(gids, skip_special_tokens=False)
                raw_txts.append(tx)
                fin_reasons.append(st.finish_reason)
                pt_tot += st.prompt_tokens
                gt_tot += st.generated_tokens
                npu_s += st.prefill_s + st.decode_s
                rss_m = max(rss_m, st.rss_mb)
                obj = _parse_strict_json(strip_think(tx))
                ch = str(obj.get("choice") or "").upper() if obj else ""
                preds.append(ch if ch in ("A", "B", "TIE") else "INVALID")
            pb = "INVALID" not in preds
            if is_ties:
                ok = preds == ["TIE", "TIE"]
            else:
                e0 = "A" if item["gold_answer_id"] == "resp_0" else "B"
                e1 = "B" if e0 == "A" else "A"
                ok = preds == [e0, e1]
            any_len = "length" if any(fr == "length" for fr in fin_reasons) else "stop"
            cls = classify_generation_status(passed=ok, finish_reason=any_len, raw_text="\n".join(raw_txts))
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                **cls,
                "preds_ab_ba": preds,
                "parsed_both": pb,
                "sticky_a": preds == ["A", "A"],
                "sticky_b": preds == ["B", "B"],
                "finish_reason": any_len,
                "prompt_tokens": pt_tot,
                "gen_tokens": gt_tot,
                "npu_service_sec": round(npu_s, 3),
                "rss_mb": rss_m,
            }

        # ---- Accounting: account_inky_dev (H100 cap max_new_long=512!) ----
        if suite_key in ("account_inky_dev_8", "account_inky_dev_9_32"):
            from spiral_ln.accounting_gym.verifier import (
                SYMBOLIC_ASSISTED_SYSTEM_PROMPT,
                format_root_user_prompt as inky_format_user,
                parse_model_json as inky_parse_json,
                verify_submission as inky_verify,
            )

            usr = inky_format_user(item, include_final_statements_hint=False)
            p = _format_chat([{"role": "system", "content": SYMBOLIC_ASSISTED_SYSTEM_PROMPT}, {"role": "user", "content": usr}])
            gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=512, eos_token_ids=EOS_IDS)
            txt = self.tok.decode(gids, skip_special_tokens=False)
            obj, _ = inky_parse_json(strip_think(txt))
            if obj is not None:
                vres = inky_verify(item, obj, mode="symbolic_ledger_assisted")
                ok = bool(vres.get("full_correct_close", False))
                bal = bool(vres.get("balanced_entries", False))
                act = bool(vres.get("action_exact", False))
                ev_ok = bool(vres.get("evidence_grounding_exact", False))
            else:
                ok = bal = act = ev_ok = False
            cls = classify_generation_status(passed=ok, finish_reason=st.finish_reason, raw_text=txt)
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "family": item["family"],
                **cls,
                "parsed": obj is not None,
                "action_exact": act,
                "evidence_exact": ev_ok,
                "balanced": bal,
                "finish_reason": st.finish_reason,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.generated_tokens,
                "npu_service_sec": round(st.prefill_s + st.decode_s, 3),
                "rss_mb": st.rss_mb,
            }

        # ---- Retention: math_code_32 (H100 cap max_new=256, explicit <think> truncation flag!) ----
        if suite_key == "math_code_32":
            p = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
            gids, st = self._runner.generate_greedy(self.tok.encode(p, add_special_tokens=False), max_new_tokens=256, eos_token_ids=EOS_IDS)
            txt = self.tok.decode(gids, skip_special_tokens=False)
            clean = strip_think(txt)
            if item["kind"] == "math":
                ok_r = _norm_num(txt) == str(item["expected"]).strip()
                ok_p = _norm_num(clean) == str(item["expected"]).strip()
            else:
                ok_r = _safe_exec_code(txt, item["tests"])
                ok_p = _safe_exec_code(clean, item["tests"])
            cls = classify_generation_status(passed=ok_p, finish_reason=st.finish_reason, raw_text=txt)
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "kind": item["kind"],
                **cls,
                "raw_ok": bool(ok_r),
                "post_think_ok": bool(ok_p),
                "has_open_think": "<think>" in txt,
                "has_close_think": "</think>" in txt,
                "finish_reason": st.finish_reason,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.generated_tokens,
                "npu_service_sec": round(st.prefill_s + st.decode_s, 3),
                "rss_mb": st.rss_mb,
            }

        # ---- Terminal multi-turn suites (`practice_dev_14`, `tb2_harbor_5`, max_turns=6, max_new=256) ----
        if suite_key in ("practice_dev_14", "tb2_harbor_5"):
            from gitbash_sandbox import PracticeGitBashEnv, TB2GitBashEnv
            from tb2_harbor_harness import FIXED_BASH_SYSTEM_PROMPT, parse_bash_tool_call

            if suite_key == "practice_dev_14":
                t_obj = item["task_obj"]
                env = PracticeGitBashEnv(t_obj)
                prompt_str = t_obj.prompt
                fam = t_obj.family
            else:
                env = TB2GitBashEnv(item["task_name"], run_tag=f"np01_{arm_id[:6]}_{int(time.time()) % 99999}")
                env.setup()
                prompt_str = env.instruction
                fam = "tb2_harbor"

            try:
                msgs = [
                    {"role": "system", "content": FIXED_BASH_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_str},
                ]
                vc = ic = cmd_fails = eos_stops = trunc_turns = pt_tot = gt_tot = 0
                npu_s = peak_rss = 0.0
                saw_fail = recovered = hit_turn_budget = False
                max_turns = 6
                for turn_i in range(max_turns):
                    pids = self.tok.encode(_format_chat(msgs), add_special_tokens=False)
                    gids, st = self._runner.generate_greedy(pids, max_new_tokens=256, max_ctx=4096, eos_token_ids=EOS_IDS)
                    pt_tot += st.prompt_tokens
                    gt_tot += st.generated_tokens
                    npu_s += st.prefill_s + st.decode_s
                    peak_rss = max(peak_rss, st.rss_mb)
                    if st.finish_reason == "stop":
                        eos_stops += 1
                    else:
                        trunc_turns += 1
                    reply = self.tok.decode(gids, skip_special_tokens=False).strip()
                    msgs.append({"role": "assistant", "content": reply})
                    cmd, err_tag = parse_bash_tool_call(reply)
                    if err_tag is not None:
                        ic += 1
                        if turn_i == max_turns - 1:
                            hit_turn_budget = True
                        msgs.append({"role": "user", "content": f"<tool_response>{json.dumps({'rc': -1, 'stderr': err_tag})}</tool_response>"})
                        continue
                    if cmd is None:
                        break
                    vc += 1
                    if turn_i == max_turns - 1:
                        hit_turn_budget = True
                    obs = env.run_cmd(cmd, timeout=10)
                    if int(obs["rc"]) != 0:
                        cmd_fails += 1
                        saw_fail = True
                    elif saw_fail:
                        recovered = True
                    msgs.append({"role": "user", "content": f"<tool_response>{json.dumps(obs, ensure_ascii=False)}</tool_response>"})
                ok, _ = env.verify()
                if ok and saw_fail:
                    recovered = True
            finally:
                env.cleanup()

            fin_r = "length" if (trunc_turns > 0 and not ok) else "stop"
            cls = classify_generation_status(
                passed=bool(ok),
                finish_reason=fin_r,
                tool_budget_exhausted=bool(hit_turn_budget and not ok),
            )
            return {
                "root_id": rid,
                "suite": suite_key,
                "arm_id": arm_id,
                "family": fam,
                **cls,
                "valid_tool_calls": vc,
                "invalid_tool_calls": ic,
                "cmd_failures": cmd_fails,
                "saw_failure": saw_fail,
                "recovered_after_failure": bool(recovered),
                "turns": sum(1 for m in msgs if m["role"] == "assistant"),
                "eos_stops": eos_stops,
                "truncated_turns": trunc_turns,
                "finish_reason": fin_r,
                "prompt_tokens": pt_tot,
                "gen_tokens": gt_tot,
                "npu_service_sec": round(npu_s, 3),
                "rss_mb": round(peak_rss, 2),
            }

        raise ValueError(f"Unhandled suite: {suite_key}")

    def run_slice(self, *, budget_npu_sec: float, max_items: int = 1000) -> dict[str, Any]:
        """Run one weighted time-slice of Track B on XDNA2 NPU, saving atomically after EVERY item."""
        slice_npu_s = 0.0
        slice_load_s = 0.0
        slice_items = 0
        suites_touched: set[str] = set()
        stop_reason = "budget_reached"

        try:
            while slice_npu_s < budget_npu_sec and slice_items < max_items:
                nxt = self._next_work_target()
                if nxt is None:
                    stop_reason = "all_suites_complete"
                    break
                arm_id, suite_key, item = nxt
                try:
                    self.watchdog.check_ram_and_adapt(1, min_batch_size=1, max_batch_size=1, allow_wait_sec=2.0)
                    self.watchdog.check_disk_headroom()
                except OOMGuardTriggered as exc:
                    self.totals["oom_aborts"] += 1
                    # Explicitly log OOM guard event without mislabeling item as a model failure!
                    oom_row = {
                        "root_id": str(item["root_id"]),
                        "suite": suite_key,
                        "arm_id": arm_id,
                        **classify_generation_status(passed=False, finish_reason="oom_guard", oom_guarded=True),
                        "oom_reason": scrub_local_paths_str(str(exc)),
                        "npu_service_sec": 0.0,
                        "created_utc": utc_now_iso(),
                    }
                    append_jsonl_fsync(self.results_root / "oom_guard_events.jsonl", oom_row, scrub=True)
                    stop_reason = f"oom_guard:{exc}"
                    break

                slice_load_s += self.open_npu(arm_id)
                row = self._eval_one_item(arm_id, suite_key, item)
                row["created_utc"] = utc_now_iso()
                append_jsonl_fsync(self._jsonl_path(arm_id, suite_key), row, scrub=True)

                dt = float(row.get("npu_service_sec", 0.0))
                slice_npu_s += dt
                slice_items += 1
                suites_touched.add(f"{arm_id}:{suite_key}")
                self.totals["npu_service_sec"] += dt
                self.totals["items_evaluated"] += 1
                self.totals["by_arm"][arm_id]["items"] += 1
                self.totals["by_arm"][arm_id]["npu_service_sec"] += dt

                print(
                    f"  [TrackB:{arm_id:19s}|{suite_key:24s}] {row['root_id']:24s} "
                    f"status={row['status']:21s} dt={dt:5.1f}s slice_npu={slice_npu_s:.0f}/{budget_npu_sec:.0f}s",
                    flush=True,
                )
        finally:
            self.close_npu()

        return {
            "track": "B_datagoblin_qual",
            "stop_reason": stop_reason,
            "load_sec": round(slice_load_s, 2),
            "npu_service_sec": round(slice_npu_s, 2),
            "items_evaluated": slice_items,
            "suites_touched": sorted(suites_touched),
        }

    # -----------------------------------------------------------------------
    # Checkpoint-Pinned Evaluation Summary & Deltas (Latest vs Parent vs H100)
    # -----------------------------------------------------------------------

    def _load_h100_reference(self, ref_path: Path) -> dict[str, Any]:
        if not ref_path.is_file():
            return {}
        j = json.loads(ref_path.read_text(encoding="utf-8"))
        out: dict[str, Any] = {}
        ret = j.get("retention") or {}
        if "blimp_300" in ret:
            out["blimp_300"] = {"rate": ret["blimp_300"]["rate"], "k": ret["blimp_300"]["k"], "n": ret["blimp_300"]["n"]}
        if "cooldown_disjoint_200_bpb" in ret:
            out["cooldown_disjoint_200_bpb"] = {"bpb": ret["cooldown_disjoint_200_bpb"]}
        if "of10k_val_59_bpb" in ret:
            out["of10k_val_59_bpb"] = {"bpb": ret["of10k_val_59_bpb"]}
        bs = (j.get("batched_suites") or {}).get("suites") or {}
        for sk, metric_key in (
            ("nl_custody_gate_v1", "overall_post_think"),
            ("mrmb_dev_18", "strict_all_pass"),
            ("distillbench_dev_16", "strict_all_pass"),
            ("lmcb_dev_16", "exact"),
            ("account_inky_dev_8", "full_close_exact"),
            ("hs2_val_clear_64", "both_order_post_think"),
            ("hs2_val_ties_64", "both_order_post_think"),
        ):
            if sk in bs and metric_key in bs[sk]:
                v = bs[sk][metric_key]
                out[sk] = {"rate": v["rate"], "k": v["k"], "n": v["n"], "stop_rate": bs[sk].get("len_stats", {}).get("stop_rate")}
        if "math_code_32" in bs:
            mc = bs["math_code_32"]
            out["math_code_32"] = {
                "math_16": mc["math_16_post_think"]["rate"],
                "code_16": mc["code_16_post_think"]["rate"],
                "stop_32": mc["stop_32"]["rate"],
                "think_stats": mc.get("think_stats"),
            }
        ts = j.get("terminal_suites") or {}
        for tk in ("practice_dev_14", "tb2_harbor_5"):
            if tk in ts:
                out[tk] = {"rate": ts[tk]["passed"]["rate"], "k": ts[tk]["passed"]["k"], "n": ts[tk]["passed"]["n"], "valid_tool_rate": ts[tk].get("valid_tool_rate")}
        return out

    def aggregate_results(self) -> dict[str, Any]:
        h100_latest = self._load_h100_reference(self.paths["latest_h100_ref"])
        h100_parent = self._load_h100_reference(self.paths["parent_h100_ref"])

        suites_report: dict[str, Any] = {}
        for sk, pillar, tier in PAIRED_SUITE_SCHEDULE:
            expected_n = len(self._get_suite_items(sk))
            arm_data: dict[str, Any] = {}
            rows_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
            for arm in self.ARM_ORDER:
                rmap = self._load_done_rows(arm, sk)
                rows_by_arm[arm] = rmap
                rlist = list(rmap.values())
                n = len(rlist)
                st_counts = Counter(str(r.get("status", "UNKNOWN")) for r in rlist)
                if sk in ("cooldown_disjoint_200_bpb", "of10k_val_59_bpb"):
                    nats = sum(float(r.get("nll_nats", 0.0)) for r in rlist)
                    nbytes = sum(int(r.get("target_bytes", 0)) for r in rlist)
                    bpb = round((nats / math.log(2.0)) / max(1, nbytes), 5) if nbytes > 0 else None
                    arm_data[arm] = {
                        "n_completed": n,
                        "n_expected": expected_n,
                        "bpb": bpb,
                        "npu_service_sec": round(sum(float(r.get("npu_service_sec", 0.0)) for r in rlist), 2),
                        "status_counts": dict(st_counts),
                    }
                else:
                    n_pass = st_counts.get("PASS", 0)
                    n_trunc = st_counts.get("TRUNCATED_AT_CAP", 0)
                    n_tbe = st_counts.get("TOOL_BUDGET_EXHAUSTED", 0)
                    n_oom = st_counts.get("OOM_GUARD_ABORT", 0)
                    n_clean_eval = max(0, n - n_trunc - n_oom)
                    extra: dict[str, Any] = {}
                    if sk == "nl_custody_gate_v1":
                        extra["false_admit_count"] = sum(int(bool(r.get("false_admit"))) for r in rlist)
                    elif sk.startswith("account_inky"):
                        extra["action_exact"] = clopper_pearson_95(sum(int(bool(r.get("action_exact"))) for r in rlist), n)
                        extra["balanced"] = clopper_pearson_95(sum(int(bool(r.get("balanced"))) for r in rlist), n)
                        extra["parsed"] = clopper_pearson_95(sum(int(bool(r.get("parsed"))) for r in rlist), n)
                    elif sk == "math_code_32":
                        m_rows = [r for r in rlist if r.get("kind") == "math"]
                        c_rows = [r for r in rlist if r.get("kind") == "code"]
                        extra["math_16"] = clopper_pearson_95(sum(int(bool(r.get("passed"))) for r in m_rows), len(m_rows))
                        extra["code_16"] = clopper_pearson_95(sum(int(bool(r.get("passed"))) for r in c_rows), len(c_rows))
                        extra["truncated_inside_think_count"] = sum(int(bool(r.get("truncated_inside_think"))) for r in rlist)
                    elif sk in ("practice_dev_14", "tb2_harbor_5"):
                        vc = sum(int(r.get("valid_tool_calls", 0)) for r in rlist)
                        ic = sum(int(r.get("invalid_tool_calls", 0)) for r in rlist)
                        extra["valid_tool_calls"] = vc
                        extra["invalid_tool_calls"] = ic
                        extra["valid_tool_rate"] = round(vc / max(1, vc + ic), 4)
                    arm_data[arm] = {
                        "n_completed": n,
                        "n_expected": expected_n,
                        "strict_pass": clopper_pearson_95(n_pass, n),
                        "untruncated_pass_rate": round(n_pass / max(1, n_clean_eval), 4) if n_clean_eval > 0 else None,
                        "status_counts": {
                            "PASS": n_pass,
                            "FAIL_CLEAN": st_counts.get("FAIL_CLEAN", 0),
                            "TRUNCATED_AT_CAP": n_trunc,
                            "TOOL_BUDGET_EXHAUSTED": n_tbe,
                            "OOM_GUARD_ABORT": n_oom,
                        },
                        "truncated_inside_think_count": sum(int(bool(r.get("truncated_inside_think"))) for r in rlist),
                        "npu_service_sec": round(sum(float(r.get("npu_service_sec", 0.0)) for r in rlist), 2),
                        **extra,
                    }

            # Compute paired latest vs parent delta on exact matched root_ids!
            paired_delta: dict[str, Any] = {}
            l_map = rows_by_arm[self.ARM_ORDER[0]]
            p_map = rows_by_arm[self.ARM_ORDER[1]]
            common = sorted(set(l_map) & set(p_map))
            if sk in ("cooldown_disjoint_200_bpb", "of10k_val_59_bpb"):
                lb = arm_data[self.ARM_ORDER[0]].get("bpb")
                pb = arm_data[self.ARM_ORDER[1]].get("bpb")
                if lb is not None and pb is not None:
                    paired_delta = {"n_paired": len(common), "parent_bpb": pb, "latest_bpb": lb, "delta_bpb": round(lb - pb, 5)}
            elif common:
                paired_delta = mcnemar_exact(
                    [bool(p_map[i].get("passed")) for i in common],
                    [bool(l_map[i].get("passed")) for i in common],
                )

            ref_key = "hs2_val_clear_64" if sk == "hs2_val_clear_24" else ("hs2_val_ties_64" if sk == "hs2_val_ties_24" else sk)
            suites_report[sk] = {
                "pillar": pillar,
                "tier": tier,
                "arms": arm_data,
                "paired_latest_minus_parent": paired_delta,
                "h100_bf16_reference": {
                    "latest_scale04_v2": h100_latest.get(ref_key),
                    "parent_scale03_muon": h100_parent.get(ref_key),
                },
            }

        # Combined full-64 HS2 rollup when both 1..24 and 25..64 exist
        for base_sk, part_a, part_b in (
            ("hs2_val_clear_64_combined", "hs2_val_clear_24", "hs2_val_clear_25_64"),
            ("hs2_val_ties_64_combined", "hs2_val_ties_24", "hs2_val_ties_25_64"),
        ):
            comb_arms: dict[str, Any] = {}
            l_all = {**self._load_done_rows(self.ARM_ORDER[0], part_a), **self._load_done_rows(self.ARM_ORDER[0], part_b)}
            p_all = {**self._load_done_rows(self.ARM_ORDER[1], part_a), **self._load_done_rows(self.ARM_ORDER[1], part_b)}
            for arm, amap in ((self.ARM_ORDER[0], l_all), (self.ARM_ORDER[1], p_all)):
                n_pass = sum(int(bool(r.get("passed"))) for r in amap.values())
                comb_arms[arm] = {"n_completed": len(amap), "strict_pass": clopper_pearson_95(n_pass, len(amap))}
            common = sorted(set(l_all) & set(p_all))
            ref_k = base_sk.replace("_combined", "")
            suites_report[base_sk] = {
                "pillar": "annotation",
                "tier": "combined_h100_match",
                "arms": comb_arms,
                "paired_latest_minus_parent": mcnemar_exact([bool(p_all[i]["passed"]) for i in common], [bool(l_all[i]["passed"]) for i in common]) if common else {},
                "h100_bf16_reference": {
                    "latest_scale04_v2": h100_latest.get(ref_k),
                    "parent_scale03_muon": h100_parent.get(ref_k),
                },
            }

        return {
            "schema_version": "npu_overnight_01.track_b_dg_qual.v1",
            "created_utc": utc_now_iso(),
            "checkpoint_pins": self.pins,
            "totals": self.totals,
            "suites": suites_report,
        }
