#!/usr/bin/env python3
"""BEHOLDER-HIVE-01 executable schema, fail-closed validator, and content-addressed shard packager.

Enforces:
  1. Explicit binding of all 10 required fields on every BEHOLDER-HIVE-01 record.
  2. Hard anti-contamination invariant: "Never mix unmeasured prose with causal labels"
     at both record level and shard level via explicit record_tier separation.
  3. Zero collisions with all 13 protected sealed reserves and BAE-CORPUS-01 excluded seed bands.
  4. Basil dual-clock invariant (has_diffusion_clock=True requires finite diff_step_t in [0, 1];
     has_diffusion_clock=False requires diff_step_t=None).
  5. Typed LSA-02 schedule-word grammar validation.
  6. Deterministic content-addressed shards (canonical JSONL + header interning of
     checkpoint_hash and lsa + SHA-256 + BLAKE3 shard IDs + Merkle root + stratified
     raw-activation audit reserve accounting).

Strictly CPU-only (0 MiB GPU VRAM).
"""
from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import blake3 as _blake3_mod
except ImportError:  # pragma: no cover
    _blake3_mod = None


SCHEMA_VERSION = "beholder.hive.01.v1"
SHARD_MANIFEST_VERSION = "beholder.hive.01.shard_manifest.v1"
HARD_INVARIANT_TEXT = "Never mix unmeasured prose with causal labels."

VALID_RECORD_TIERS: frozenset[str] = frozenset(
    {
        "CAUSAL_MEASURED_TRAJECTORY",
        "PROSE_ANNOTATION_UNMEASURED",
        "CODA_EVIDENCE_BOUND_REPORT",
    }
)

VALID_TRANSITION_CLASSES: frozenset[str] = frozenset(
    {
        "RESOLVE",
        "PRESERVE_VALID",
        "REINFORCE_WRONG",
        "REGRESS",
        "UNKNOWN",
    }
)

REQUIRED_TEN_FIELDS: tuple[str, ...] = (
    "checkpoint_hash",
    "lsa",
    "root",
    "token_span",
    "visit",
    "compressed_state",
    "successive_state_delta",
    "measured_intervention_receipt",
    "external_verifier_result",
    "uncertainty",
)

# All 13 protected sealed reserves (0 reads, 0 touches, 0 collisions permitted).
PROTECTED_SEALED_RESERVES: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)

# Exact inclusive [lo, hi] excluded / protected seed bands from BAE-CORPUS-01 + sealed reserves.
EXCLUDED_AND_SEALED_SEED_BANDS: dict[str, tuple[int, int]] = {
    "gimme_train_sft": (50001, 54096),
    "gimme_dev_eval": (61001, 61096),
    "gimme_heldout_lineage": (62001, 62096),
    "gimme_confirm_sealed": (64001, 64128),
    "gimme_ebr01_shared": (81001, 81999),
    "blc23_anchor_band": (230001, 386207),
    "bae02_train": (910001, 910096),
    "bae02_dev": (920001, 920064),
    "bae02_holdout_sealed": (930001, 930064),
    "positron03_04": (940001, 950096),
    "bae03_fresh_confirm": (970001, 970060),
    "bae04_inky": (980001, 980102),
    "bae05_nanbeige": (990001, 990160),
    "bae_corpus_01_confirm_sealed_stagecraft": (1170001, 1170128),
    "bae_corpus_01_confirm_sealed_prime": (1180001, 1180128),
}

_SEALED_SUBSTRINGS: tuple[str, ...] = (
    "confirm_sealed",
    "sealed_confirm",
    "conf_split_sealed",
    "conf_fresh_sealed",
    "72world_reserve",
    "eval_holdout_930001",
    "fresh_confirm_970001",
    "inky_eval_980001",
    "nk01_confirm",
    "nk03_confirm",
    "blc17_72world",
    "gauge05_conf",
    "basil_bae01_sealed",
    "bae05_nanbeige_confirm",
    "bae_corpus_01_confirm",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WIN_DRIVE_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")
_POSIX_HOME_RE = re.compile(r"(^|[\s\"'])/(?:Users|home)/[^\s\"']+")
_LSA_STAGE_RE = re.compile(r"^[PRABMC]\d+(?:\^\d+)?$")
_LSA_MODIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_./:-]*$")
_LSA_ANNOTATION_RE = re.compile(r"\(((?:MoE|GQA|MLA|SSM|DuoDiT)\s+[^()]+)\)$")

_FORBIDDEN_PROSE_CAUSAL_KEYS: frozenset[str] = frozenset(
    {
        "causal_label",
        "causal_effect",
        "intervention_label",
        "measured_live",
        "patch_site",
        "margin_recovery",
    }
)

_FORBIDDEN_CAUSAL_PROSE_KEYS: frozenset[str] = frozenset(
    {
        "unmeasured_prose",
        "prose_annotation",
        "prose_critique",
        "freeform_prose_label",
    }
)


class HiveSchemaError(ValueError):
    """Fail-closed validation error carrying a deterministic machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj to deterministic ASCII canonical JSON bytes."""
    try:
        text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise HiveSchemaError("NON_CANONICAL_JSON", f"Failed canonical JSON serialization: {exc}") from exc
    return text.encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blake3_bytes(data: bytes) -> tuple[str, bool]:
    """Return (hex_digest, is_native_blake3)."""
    if _blake3_mod is not None:
        return _blake3_mod.blake3(data).hexdigest(), True
    fallback = hashlib.sha256(b"BEHOLDER_HIVE_01_BLAKE3_FALLBACK:" + data).hexdigest()
    return fallback, False


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _require_nonempty_str(val: Any, field: str, code: str = "INVALID_FIELD_TYPE") -> str:
    if not isinstance(val, str) or not val.strip():
        raise HiveSchemaError(code, f"Field '{field}' must be a non-empty string.")
    return val


def _require_hex64(val: Any, field: str, code: str = "INVALID_SHA256") -> str:
    if not isinstance(val, str) or not _HEX64_RE.match(val):
        raise HiveSchemaError(code, f"Field '{field}' must be a 64-char lowercase hex SHA-256.")
    return val


def _check_no_local_paths(obj: Any, path_ctx: str = "root") -> None:
    """Reject local host absolute paths in any string key or value."""
    if isinstance(obj, str):
        if _WIN_DRIVE_PATH_RE.search(obj) or _POSIX_HOME_RE.search(obj):
            raise HiveSchemaError(
                "LOCAL_ABSOLUTE_PATH_FORBIDDEN",
                f"Local host absolute path detected at '{path_ctx}'.",
            )
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str):
                _check_no_local_paths(k, f"{path_ctx}.<key>")
            _check_no_local_paths(v, f"{path_ctx}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_no_local_paths(item, f"{path_ctx}[{i}]")


def parse_lsa_word(word: str) -> dict[str, Any]:
    """Validate and parse a typed LSA-02 schedule word.

    Accepts expressions such as:
      - 'P2 R5^4 C7'
      - 'P0 R22^2 C0 + InterLoopRMSNorm'
      - 'P4 ((A4)^2 B4 M4)^2 C8'
      - 'P2(R6)^2 C2'
      - 'P6 R12^3 C6 (MoE 26B/3.4B active)'
      - 'P4 A4 B4 M4 C8'
    """
    if not isinstance(word, str) or not word.strip():
        raise HiveSchemaError("INVALID_LSA_WORD", "LSA word must be a non-empty string.")

    raw = word.strip()
    annotation: str | None = None
    # Strip trailing prose/architecture annotation such as '(MoE 26B/3.4B active)' if it contains spaces
    m_ann = _LSA_ANNOTATION_RE.search(raw)
    if m_ann and " " in m_ann.group(1):
        prefix = raw[: m_ann.start()].strip()
        if prefix:
            annotation = m_ann.group(1).strip()
            raw = prefix

    # Split optional '+ Modifier' clauses
    parts = [p.strip() for p in raw.split("+")]
    if any(not p for p in parts):
        raise HiveSchemaError("INVALID_LSA_WORD", f"Empty '+' clause in LSA word: '{word}'.")
    schedule_expr = parts[0]
    modifiers = parts[1:]
    for mod in modifiers:
        if not _LSA_MODIFIER_RE.match(mod):
            raise HiveSchemaError("INVALID_LSA_WORD", f"Malformed LSA modifier '{mod}' in '{word}'.")

    # Tokenize schedule expression: parentheses, exponent ^N, and stage atoms [PRABMC]N
    depth = 0
    tokens: list[str] = []
    i = 0
    n = len(schedule_expr)
    while i < n:
        ch = schedule_expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            depth += 1
            tokens.append("(")
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth < 0:
                raise HiveSchemaError("INVALID_LSA_WORD", f"Unbalanced ')' in LSA word: '{word}'.")
            tokens.append(")")
            i += 1
            continue
        if ch == "^":
            j = i + 1
            while j < n and schedule_expr[j].isdigit():
                j += 1
            if j == i + 1:
                raise HiveSchemaError("INVALID_LSA_WORD", f"Missing exponent digits after '^' in '{word}'.")
            exp_val = int(schedule_expr[i + 1 : j])
            if exp_val < 1:
                raise HiveSchemaError("INVALID_LSA_WORD", f"LSA exponent must be >= 1 in '{word}'.")
            if not tokens or tokens[-1] == "(":
                raise HiveSchemaError("INVALID_LSA_WORD", f"Misplaced exponent in '{word}'.")
            tokens.append(f"^{exp_val}")
            i = j
            continue
        if ch in "PRABMC":
            j = i + 1
            while j < n and schedule_expr[j].isdigit():
                j += 1
            if j == i + 1:
                raise HiveSchemaError("INVALID_LSA_WORD", f"Stage token '{ch}' missing layer count in '{word}'.")
            tok = schedule_expr[i:j]
            tokens.append(tok)
            i = j
            continue
        raise HiveSchemaError("INVALID_LSA_WORD", f"Unexpected character '{ch}' in LSA word: '{word}'.")

    if depth != 0:
        raise HiveSchemaError("INVALID_LSA_WORD", f"Unbalanced parentheses in LSA word: '{word}'.")

    stage_tokens = [t for t in tokens if _LSA_STAGE_RE.match(t)]
    if not stage_tokens:
        raise HiveSchemaError("INVALID_LSA_WORD", f"LSA word contains no valid stage tokens: '{word}'.")

    # Reject empty '()' groups
    for idx in range(len(tokens) - 1):
        if tokens[idx] == "(" and tokens[idx + 1] == ")":
            raise HiveSchemaError("INVALID_LSA_WORD", f"Empty parentheses '()' in LSA word: '{word}'.")

    return {
        "canonical_schedule": schedule_expr,
        "stage_tokens": stage_tokens,
        "modifiers": modifiers,
        "annotation": annotation,
        "has_recurrence": any(t.startswith("^") for t in tokens) or any(t.startswith("R") for t in stage_tokens),
    }


def check_sealed_reserve_collision(
    root: Mapping[str, Any], calibration_split_id: str | None = None
) -> None:
    """Fail closed if root metadata or seed collides with any of the 13 protected reserves or excluded bands."""
    protected_lower = {name.lower() for name in PROTECTED_SEALED_RESERVES}
    candidates = [
        ("root.root_id", root.get("root_id")),
        ("root.split", root.get("split")),
        ("root.task_family", root.get("task_family")),
        ("root.independent_unit", root.get("independent_unit")),
    ]
    if calibration_split_id is not None:
        candidates.append(("uncertainty.calibration_split_id", calibration_split_id))

    for field_name, raw_val in candidates:
        if not isinstance(raw_val, str):
            continue
        low = raw_val.strip().lower()
        if low in protected_lower:
            raise HiveSchemaError(
                "SEALED_RESERVE_COLLISION",
                f"Field '{field_name}' directly matches protected sealed reserve '{raw_val}'.",
            )
        for reserve in PROTECTED_SEALED_RESERVES:
            if reserve.lower() in low:
                raise HiveSchemaError(
                    "SEALED_RESERVE_COLLISION",
                    f"Field '{field_name}' contains protected sealed reserve '{reserve}'.",
                )
        for marker in _SEALED_SUBSTRINGS:
            if marker in low:
                raise HiveSchemaError(
                    "SEALED_RESERVE_COLLISION",
                    f"Field '{field_name}' contains forbidden sealed-reserve marker '{marker}'.",
                )

    seed = root.get("seed")
    if not _is_strict_int(seed) or seed < 0:
        raise HiveSchemaError("INVALID_ROOT_SEED", "Field 'root.seed' must be a non-negative integer.")
    for band_name, (lo, hi) in EXCLUDED_AND_SEALED_SEED_BANDS.items():
        if lo <= seed <= hi:
            raise HiveSchemaError(
                "SEALED_SEED_BAND_COLLISION",
                f"Seed {seed} collides with excluded/sealed band '{band_name}' [{lo}, {hi}].",
            )


def _resolve_interned_fields(
    record: Mapping[str, Any], intern_table: Mapping[str, Any] | None
) -> dict[str, Any]:
    resolved = dict(record)
    if intern_table is None:
        return resolved

    cp_val = resolved.get("checkpoint_hash")
    if isinstance(cp_val, Mapping) and "$ref" in cp_val and len(cp_val) == 1:
        ref = cp_val["$ref"]
        checkpoints = intern_table.get("checkpoints", {})
        if not isinstance(checkpoints, Mapping) or ref not in checkpoints:
            raise HiveSchemaError("INVALID_INTERN_REF", f"Unknown checkpoint_hash $ref '{ref}'.")
        resolved["checkpoint_hash"] = copy.deepcopy(checkpoints[ref])

    lsa_val = resolved.get("lsa")
    if isinstance(lsa_val, Mapping) and "$ref" in lsa_val and len(lsa_val) == 1:
        ref = lsa_val["$ref"]
        lsas = intern_table.get("lsas", {})
        if not isinstance(lsas, Mapping) or ref not in lsas:
            raise HiveSchemaError("INVALID_INTERN_REF", f"Unknown lsa $ref '{ref}'.")
        resolved["lsa"] = copy.deepcopy(lsas[ref])

    return resolved


def validate_hive_record(
    record: Mapping[str, Any],
    *,
    allow_interned_header: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly validate a BEHOLDER-HIVE-01 record; raise HiveSchemaError on any violation."""
    if not isinstance(record, Mapping):
        raise HiveSchemaError("INVALID_RECORD_TYPE", "Hive record must be a mapping.")

    rec = _resolve_interned_fields(record, allow_interned_header)
    _check_no_local_paths(rec, "record")

    # Top-level schema metadata
    if rec.get("schema_version") != SCHEMA_VERSION:
        raise HiveSchemaError(
            "INVALID_SCHEMA_VERSION",
            f"Expected schema_version='{SCHEMA_VERSION}', got '{rec.get('schema_version')}'.",
        )
    _require_nonempty_str(rec.get("record_id"), "record_id")
    tier = rec.get("record_tier")
    if not isinstance(tier, str) or tier not in VALID_RECORD_TIERS:
        raise HiveSchemaError(
            "INVALID_RECORD_TIER",
            f"record_tier must be one of {sorted(VALID_RECORD_TIERS)}, got '{tier}'.",
        )

    # All 10 required fields must be explicitly bound as keys
    for req_field in REQUIRED_TEN_FIELDS:
        if req_field not in rec:
            raise HiveSchemaError("MISSING_REQUIRED_FIELD", f"Missing required field '{req_field}'.")

    # 1. checkpoint_hash
    cp = rec["checkpoint_hash"]
    if not isinstance(cp, Mapping):
        raise HiveSchemaError("INVALID_CHECKPOINT_HASH", "'checkpoint_hash' must be a mapping.")
    _require_hex64(cp.get("sha256"), "checkpoint_hash.sha256")
    _require_nonempty_str(cp.get("model_revision"), "checkpoint_hash.model_revision")
    if "weights_unchanged" in cp:
        if cp["weights_unchanged"] is not True:
            raise HiveSchemaError(
                "BASE_WEIGHTS_MODIFIED",
                "checkpoint_hash.weights_unchanged must be strictly True for read-only observers.",
            )

    # 2. lsa
    lsa = rec["lsa"]
    if not isinstance(lsa, Mapping):
        raise HiveSchemaError("INVALID_LSA", "'lsa' must be a mapping.")
    parse_lsa_word(lsa.get("word"))
    _require_nonempty_str(lsa.get("clock_spec"), "lsa.clock_spec")
    _require_nonempty_str(lsa.get("sharing_spec"), "lsa.sharing_spec")

    # 3. root (+ sealed reserve & seed-band checks)
    root = rec["root"]
    if not isinstance(root, Mapping):
        raise HiveSchemaError("INVALID_ROOT", "'root' must be a mapping.")
    _require_nonempty_str(root.get("root_id"), "root.root_id")
    _require_nonempty_str(root.get("task_family"), "root.task_family")
    _require_nonempty_str(root.get("split"), "root.split")
    _require_nonempty_str(root.get("independent_unit"), "root.independent_unit")

    # 4. token_span
    span = rec["token_span"]
    if not isinstance(span, Mapping):
        raise HiveSchemaError("INVALID_TOKEN_SPAN", "'token_span' must be a mapping.")
    for k in ("byte_start", "byte_end", "token_start", "token_end", "window_w"):
        if not _is_strict_int(span.get(k)):
            raise HiveSchemaError("INVALID_TOKEN_SPAN", f"token_span.{k} must be an integer.")
    if span["byte_start"] < 0 or span["byte_end"] <= span["byte_start"]:
        raise HiveSchemaError("INVALID_TOKEN_SPAN", "token_span requires 0 <= byte_start < byte_end.")
    if span["token_start"] < 0 or span["token_end"] <= span["token_start"]:
        raise HiveSchemaError("INVALID_TOKEN_SPAN", "token_span requires 0 <= token_start < token_end.")
    if span["window_w"] < 1:
        raise HiveSchemaError("INVALID_TOKEN_SPAN", "token_span.window_w must be >= 1.")
    _require_hex64(span.get("span_sha256"), "token_span.span_sha256")

    # 5. visit (Basil dual-clock invariant!)
    visit = rec["visit"]
    if not isinstance(visit, Mapping):
        raise HiveSchemaError("INVALID_VISIT", "'visit' must be a mapping.")
    for k in ("pass_idx", "visit_idx", "phys_layer"):
        if not _is_strict_int(visit.get(k)) or visit[k] < 0:
            raise HiveSchemaError("INVALID_VISIT", f"visit.{k} must be an integer >= 0.")
    _require_nonempty_str(visit.get("site_name"), "visit.site_name")
    has_diff = visit.get("has_diffusion_clock")
    if not isinstance(has_diff, bool):
        raise HiveSchemaError("INVALID_VISIT", "visit.has_diffusion_clock must be a boolean.")
    diff_t = visit.get("diff_step_t")
    if has_diff:
        if diff_t is None or not _is_finite_number(diff_t) or not (0.0 <= float(diff_t) <= 1.0):
            raise HiveSchemaError(
                "MISSING_DIFFUSION_CLOCK",
                "visit.has_diffusion_clock=True requires finite diff_step_t in [0.0, 1.0].",
            )
    else:
        if diff_t is not None:
            raise HiveSchemaError(
                "SPURIOUS_DIFFUSION_CLOCK",
                "visit.has_diffusion_clock=False requires visit.diff_step_t to be None.",
            )

    # 6. compressed_state
    cs = rec["compressed_state"]
    if not isinstance(cs, Mapping):
        raise HiveSchemaError("INVALID_COMPRESSED_STATE", "'compressed_state' must be a mapping.")
    _require_nonempty_str(cs.get("codec_id"), "compressed_state.codec_id")
    wire_bytes = cs.get("wire_bytes")
    if not _is_strict_int(wire_bytes) or wire_bytes < 0:
        raise HiveSchemaError("INVALID_COMPRESSED_STATE", "compressed_state.wire_bytes must be int >= 0.")
    code_sha = _require_hex64(cs.get("code_sha256"), "compressed_state.code_sha256")
    code_b64 = cs.get("code_b64")
    if not isinstance(code_b64, str):
        raise HiveSchemaError("INVALID_COMPRESSED_STATE", "compressed_state.code_b64 must be a string.")
    try:
        decoded_code = base64.b64decode(code_b64.encode("ascii"), validate=True) if code_b64 else b""
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise HiveSchemaError("INVALID_COMPRESSED_STATE", f"Invalid base64 in code_b64: {exc}") from exc
    if len(decoded_code) != wire_bytes:
        raise HiveSchemaError(
            "COMPRESSED_STATE_SIZE_MISMATCH",
            f"Decoded code_b64 length ({len(decoded_code)}) != wire_bytes ({wire_bytes}).",
        )
    if sha256_bytes(decoded_code) != code_sha:
        raise HiveSchemaError(
            "COMPRESSED_STATE_SHA_MISMATCH",
            "compressed_state.code_sha256 does not match decoded code_b64 payload.",
        )
    raw_audit = cs.get("raw_audit_reserve_included")
    if not isinstance(raw_audit, bool):
        raise HiveSchemaError("INVALID_COMPRESSED_STATE", "raw_audit_reserve_included must be bool.")

    nmse = cs.get("codec_measured_nmse")
    tv = cs.get("codec_measured_tv")
    if tier == "PROSE_ANNOTATION_UNMEASURED":
        if wire_bytes != 0 or nmse is not None or tv is not None or raw_audit is not False:
            raise HiveSchemaError(
                "PROSE_WITH_MEASURED_STATE",
                "PROSE_ANNOTATION_UNMEASURED cannot carry measured codec_measured_nmse/tv or activation bytes.",
            )
    else:
        if wire_bytes <= 0:
            raise HiveSchemaError(
                "INVALID_COMPRESSED_STATE",
                f"{tier} requires compressed_state.wire_bytes > 0.",
            )
        if not _is_finite_number(nmse) or float(nmse) < 0.0:
            raise HiveSchemaError("INVALID_COMPRESSED_STATE", "codec_measured_nmse must be finite float >= 0.")
        if not _is_finite_number(tv) or not (0.0 <= float(tv) <= 1.0):
            raise HiveSchemaError("INVALID_COMPRESSED_STATE", "codec_measured_tv must be finite float in [0, 1].")

    # 7. successive_state_delta
    delta = rec["successive_state_delta"]
    if not isinstance(delta, Mapping):
        raise HiveSchemaError("INVALID_STATE_DELTA", "'successive_state_delta' must be a mapping.")
    _require_nonempty_str(delta.get("delta_codec_id"), "successive_state_delta.delta_codec_id")
    d_wire = delta.get("delta_wire_bytes")
    if not _is_strict_int(d_wire) or d_wire < 0:
        raise HiveSchemaError("INVALID_STATE_DELTA", "delta_wire_bytes must be int >= 0.")
    d_sha = _require_hex64(delta.get("delta_sha256"), "successive_state_delta.delta_sha256")
    from_v = delta.get("from_visit_idx")
    to_v = delta.get("to_visit_idx")
    if not _is_strict_int(from_v) or not _is_strict_int(to_v) or from_v < 0 or to_v < 0:
        raise HiveSchemaError("INVALID_STATE_DELTA", "from_visit_idx and to_visit_idx must be int >= 0.")
    if to_v < from_v:
        raise HiveSchemaError("INVALID_STATE_DELTA", "to_visit_idx cannot be less than from_visit_idx.")
    if to_v != visit["visit_idx"]:
        raise HiveSchemaError(
            "STATE_DELTA_VISIT_MISMATCH",
            f"successive_state_delta.to_visit_idx ({to_v}) != visit.visit_idx ({visit['visit_idx']}).",
        )
    if "delta_b64" in delta and delta["delta_b64"] is not None:
        if not isinstance(delta["delta_b64"], str):
            raise HiveSchemaError("INVALID_STATE_DELTA", "delta_b64 must be a string.")
        try:
            d_raw = base64.b64decode(delta["delta_b64"].encode("ascii"), validate=True) if delta["delta_b64"] else b""
        except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
            raise HiveSchemaError("INVALID_STATE_DELTA", f"Invalid base64 in delta_b64: {exc}") from exc
        if len(d_raw) != d_wire or sha256_bytes(d_raw) != d_sha:
            raise HiveSchemaError("STATE_DELTA_SHA_MISMATCH", "delta_b64 size or SHA-256 mismatch.")

    d_rms = delta.get("delta_rms_ratio")
    if tier == "PROSE_ANNOTATION_UNMEASURED":
        if d_wire != 0 or d_rms is not None:
            raise HiveSchemaError(
                "PROSE_WITH_MEASURED_STATE",
                "PROSE_ANNOTATION_UNMEASURED cannot carry measured state-delta bytes or delta_rms_ratio.",
            )
    else:
        if not _is_finite_number(d_rms) or float(d_rms) < 0.0:
            raise HiveSchemaError("INVALID_STATE_DELTA", "delta_rms_ratio must be finite float >= 0.")

    # 8. measured_intervention_receipt & 9. external_verifier_result (+ HARD ANTI-CONTAMINATION INVARIANT)
    receipt = rec["measured_intervention_receipt"]
    evr = rec["external_verifier_result"]
    if not isinstance(evr, Mapping):
        raise HiveSchemaError("INVALID_VERIFIER_RESULT", "'external_verifier_result' must be a mapping.")
    _require_nonempty_str(evr.get("verifier_id"), "external_verifier_result.verifier_id")
    _require_nonempty_str(evr.get("verified_status"), "external_verifier_result.verified_status")
    t_class = evr.get("transition_class")
    if not isinstance(t_class, str) or t_class not in VALID_TRANSITION_CLASSES:
        raise HiveSchemaError(
            "INVALID_TRANSITION_CLASS",
            f"transition_class must be in {sorted(VALID_TRANSITION_CLASSES)}, got '{t_class}'.",
        )
    ext_checked = evr.get("externally_checked")
    if not isinstance(ext_checked, bool):
        raise HiveSchemaError("INVALID_VERIFIER_RESULT", "externally_checked must be bool.")
    inferred_prose = evr.get("inferred_from_terminal_prose")
    if not isinstance(inferred_prose, bool):
        raise HiveSchemaError("INVALID_VERIFIER_RESULT", "inferred_from_terminal_prose must be bool.")
    if inferred_prose is True:
        raise HiveSchemaError(
            "TERMINAL_PROSE_INFERRED_LABEL",
            "inferred_from_terminal_prose=True is strictly forbidden on all BEHOLDER-HIVE-01 records.",
        )

    def _validate_receipt_obj(r_obj: Any) -> None:
        if not isinstance(r_obj, Mapping):
            raise HiveSchemaError("INVALID_INTERVENTION_RECEIPT", "measured_intervention_receipt must be a mapping.")
        if r_obj.get("measured_live") is not True:
            raise HiveSchemaError(
                "UNMEASURED_INTERVENTION_RECEIPT",
                "measured_intervention_receipt.measured_live must be strictly True.",
            )
        _require_nonempty_str(r_obj.get("patch_site"), "measured_intervention_receipt.patch_site")
        _require_nonempty_str(
            r_obj.get("counterfactual_root_id"),
            "measured_intervention_receipt.counterfactual_root_id",
        )
        if not _is_finite_number(r_obj.get("margin_recovery")):
            raise HiveSchemaError("INVALID_INTERVENTION_RECEIPT", "margin_recovery must be a finite float.")
        if not isinstance(r_obj.get("verdict_flip"), bool):
            raise HiveSchemaError("INVALID_INTERVENTION_RECEIPT", "verdict_flip must be bool.")
        tv_shift = r_obj.get("tv_shift")
        if not _is_finite_number(tv_shift) or not (0.0 <= float(tv_shift) <= 1.0):
            raise HiveSchemaError("INVALID_INTERVENTION_RECEIPT", "tv_shift must be finite float in [0.0, 1.0].")
        _require_hex64(r_obj.get("receipt_sha256"), "measured_intervention_receipt.receipt_sha256")

    if tier == "PROSE_ANNOTATION_UNMEASURED":
        # HARD INVARIANT: Never mix unmeasured prose with causal labels.
        if receipt is not None:
            raise HiveSchemaError(
                "PROSE_WITH_CAUSAL_RECEIPT",
                "PROSE_ANNOTATION_UNMEASURED must have measured_intervention_receipt=None.",
            )
        for bad_k in _FORBIDDEN_PROSE_CAUSAL_KEYS:
            if bad_k in rec and rec[bad_k] is not None:
                raise HiveSchemaError(
                    "PROSE_WITH_CAUSAL_LABEL",
                    f"PROSE_ANNOTATION_UNMEASURED cannot carry forbidden causal key '{bad_k}'.",
                )
        prose_meta = rec.get("prose_annotation")
        if isinstance(prose_meta, Mapping):
            for bad_k in _FORBIDDEN_PROSE_CAUSAL_KEYS:
                if bad_k in prose_meta and prose_meta[bad_k] is not None:
                    raise HiveSchemaError(
                        "PROSE_WITH_CAUSAL_LABEL",
                        f"PROSE_ANNOTATION_UNMEASURED.prose_annotation cannot carry '{bad_k}'.",
                    )
        if t_class != "UNKNOWN":
            raise HiveSchemaError(
                "PROSE_WITH_CAUSAL_LABEL",
                f"PROSE_ANNOTATION_UNMEASURED cannot assert causal transition_class='{t_class}'; must be 'UNKNOWN'.",
            )
        if ext_checked is not False:
            raise HiveSchemaError(
                "PROSE_WITH_CAUSAL_LABEL",
                "PROSE_ANNOTATION_UNMEASURED must have external_verifier_result.externally_checked=False.",
            )

    elif tier == "CAUSAL_MEASURED_TRAJECTORY":
        for bad_k in _FORBIDDEN_CAUSAL_PROSE_KEYS:
            if bad_k in rec and rec[bad_k] is not None:
                raise HiveSchemaError(
                    "CAUSAL_MIXED_WITH_UNMEASURED_PROSE",
                    f"CAUSAL_MEASURED_TRAJECTORY cannot carry unmeasured prose key '{bad_k}'.",
                )
        if receipt is None:
            raise HiveSchemaError(
                "MISSING_INTERVENTION_RECEIPT",
                "CAUSAL_MEASURED_TRAJECTORY requires a non-null measured_intervention_receipt.",
            )
        _validate_receipt_obj(receipt)
        if ext_checked is not True:
            raise HiveSchemaError(
                "MISSING_EXTERNAL_VERIFIER",
                "CAUSAL_MEASURED_TRAJECTORY requires external_verifier_result.externally_checked=True.",
            )

    elif tier == "CODA_EVIDENCE_BOUND_REPORT":
        digests = rec.get("source_record_digests")
        if not isinstance(digests, list) or len(digests) == 0:
            raise HiveSchemaError(
                "CODA_MISSING_SOURCE_DIGESTS",
                "CODA_EVIDENCE_BOUND_REPORT requires non-empty 'source_record_digests' list.",
            )
        for idx, dg in enumerate(digests):
            _require_hex64(dg, f"source_record_digests[{idx}]", code="CODA_INVALID_SOURCE_DIGEST")

        head_refs = rec.get("head_measurement_refs")
        if not isinstance(head_refs, list) or len(head_refs) == 0:
            raise HiveSchemaError(
                "CODA_MISSING_HEAD_REFS",
                "CODA_EVIDENCE_BOUND_REPORT requires non-empty 'head_measurement_refs' list.",
            )
        for idx, href in enumerate(head_refs):
            if isinstance(href, str):
                if not href.strip():
                    raise HiveSchemaError("CODA_INVALID_HEAD_REF", f"Empty head_measurement_refs[{idx}].")
            elif isinstance(href, Mapping):
                _require_nonempty_str(
                    href.get("head_id"),
                    f"head_measurement_refs[{idx}].head_id",
                    code="CODA_INVALID_HEAD_REF",
                )
                _require_hex64(
                    href.get("metric_sha256"),
                    f"head_measurement_refs[{idx}].metric_sha256",
                    code="CODA_INVALID_HEAD_REF",
                )
            else:
                raise HiveSchemaError(
                    "CODA_INVALID_HEAD_REF",
                    f"head_measurement_refs[{idx}] must be string or mapping.",
                )
        if receipt is not None:
            _validate_receipt_obj(receipt)

    # 10. uncertainty (+ calibration split sealed check & OOD abstention check)
    unc = rec["uncertainty"]
    if not isinstance(unc, Mapping):
        raise HiveSchemaError("INVALID_UNCERTAINTY", "'uncertainty' must be a mapping.")
    c_prob = unc.get("calibrated_prob")
    if not _is_finite_number(c_prob) or not (0.0 <= float(c_prob) <= 1.0):
        raise HiveSchemaError("INVALID_UNCERTAINTY", "uncertainty.calibrated_prob must be float in [0.0, 1.0].")
    _require_nonempty_str(unc.get("brier_head_ref"), "uncertainty.brier_head_ref")
    s_score = unc.get("support_score")
    if not _is_finite_number(s_score) or not (0.0 <= float(s_score) <= 1.0):
        raise HiveSchemaError("INVALID_UNCERTAINTY", "uncertainty.support_score must be float in [0.0, 1.0].")
    in_sup = unc.get("in_support")
    abstained = unc.get("abstained_unknown")
    if not isinstance(in_sup, bool) or not isinstance(abstained, bool):
        raise HiveSchemaError("INVALID_UNCERTAINTY", "in_support and abstained_unknown must be booleans.")
    if in_sup is False and abstained is False:
        raise HiveSchemaError(
            "OOD_WITHOUT_ABSTENTION",
            "Out-of-support record (in_support=False) must set abstained_unknown=True.",
        )
    cal_split = _require_nonempty_str(unc.get("calibration_split_id"), "uncertainty.calibration_split_id")

    # Check sealed reserves & excluded seed bands across root and calibration split
    check_sealed_reserve_collision(root, calibration_split_id=cal_split)

    # Verify JSON-canonicalizability (rejects NaN/Inf anywhere in extra fields)
    canonical_json_bytes(rec)
    return rec


def _merkle_root_sha256(hex_digests: Sequence[str]) -> str:
    """Compute a deterministic domain-separated binary Merkle root over hex SHA-256 leaf digests."""
    if not hex_digests:
        return sha256_bytes(b"BEHOLDER_HIVE_01_EMPTY_MERKLE")
    level = [sha256_bytes(b"LEAF:" + h.encode("ascii")) for h in hex_digests]
    while len(level) > 1:
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(sha256_bytes(b"NODE:" + left.encode("ascii") + b":" + right.encode("ascii")))
        level = nxt
    return level[0]


def _compute_shard_digests(
    *,
    shard_tier: str,
    intern_table: Mapping[str, Any],
    raw_audit_reserve_fraction: float,
    payload_sha256: str,
    payload_blake3: str,
    records_merkle_sha256: str,
) -> tuple[str, str, str, bool]:
    header_obj = {
        "schema_version": SCHEMA_VERSION,
        "shard_manifest_version": SHARD_MANIFEST_VERSION,
        "shard_tier": shard_tier,
        "intern_table": intern_table,
        "raw_audit_reserve_fraction": round(float(raw_audit_reserve_fraction), 6),
        "payload_sha256": payload_sha256,
        "payload_blake3": payload_blake3,
        "records_merkle_sha256": records_merkle_sha256,
    }
    h_bytes = canonical_json_bytes(header_obj)
    s_sha = sha256_bytes(h_bytes)
    s_b3, b3_native = blake3_bytes(h_bytes)
    shard_id = f"bh01_{s_b3[:16]}_{s_sha[:16]}"
    return shard_id, s_sha, s_b3, b3_native


def validate_shard_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate structural integrity and cryptographic self-consistency of a shard manifest."""
    if not isinstance(manifest, Mapping):
        raise HiveSchemaError("INVALID_MANIFEST", "Shard manifest must be a mapping.")
    _check_no_local_paths(manifest, "manifest")

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise HiveSchemaError("INVALID_MANIFEST", "Manifest schema_version mismatch.")
    if manifest.get("shard_manifest_version") != SHARD_MANIFEST_VERSION:
        raise HiveSchemaError("INVALID_MANIFEST", "Manifest shard_manifest_version mismatch.")
    if manifest.get("hard_invariant") != HARD_INVARIANT_TEXT:
        raise HiveSchemaError("INVALID_MANIFEST", "Manifest missing hard_invariant declaration.")

    shard_tier = manifest.get("shard_tier")
    if not isinstance(shard_tier, str) or shard_tier not in VALID_RECORD_TIERS:
        raise HiveSchemaError("INVALID_MANIFEST", f"Invalid shard_tier '{shard_tier}'.")

    _require_nonempty_str(manifest.get("shard_id"), "manifest.shard_id", code="INVALID_MANIFEST")
    _require_nonempty_str(manifest.get("shard_label"), "manifest.shard_label", code="INVALID_MANIFEST")
    _require_nonempty_str(manifest.get("producer_adapter"), "manifest.producer_adapter", code="INVALID_MANIFEST")
    _require_nonempty_str(manifest.get("payload_filename"), "manifest.payload_filename", code="INVALID_MANIFEST")

    for hfield in ("shard_sha256", "shard_blake3", "payload_sha256", "payload_blake3", "records_merkle_sha256"):
        _require_hex64(manifest.get(hfield), f"manifest.{hfield}", code="INVALID_MANIFEST")

    n_rec = manifest.get("n_records")
    n_roots = manifest.get("n_independent_roots")
    if not _is_strict_int(n_rec) or n_rec < 1:
        raise HiveSchemaError("INVALID_MANIFEST", "manifest.n_records must be int >= 1.")
    if not _is_strict_int(n_roots) or n_roots < 1 or n_roots > n_rec:
        raise HiveSchemaError("INVALID_MANIFEST", "manifest.n_independent_roots must be in [1, n_records].")

    frac = manifest.get("raw_audit_reserve_fraction")
    if not _is_finite_number(frac) or not (0.0 <= float(frac) <= 1.0):
        raise HiveSchemaError("INVALID_MANIFEST", "raw_audit_reserve_fraction must be in [0.0, 1.0].")
    r_cnt = manifest.get("raw_audit_reserve_count")
    if not _is_strict_int(r_cnt) or not (0 <= r_cnt <= n_rec):
        raise HiveSchemaError("INVALID_MANIFEST", "raw_audit_reserve_count must be in [0, n_records].")

    intern_table = manifest.get("intern_table")
    if not isinstance(intern_table, Mapping):
        raise HiveSchemaError("INVALID_MANIFEST", "manifest.intern_table must be a mapping.")
    if not isinstance(intern_table.get("checkpoints"), Mapping) or not isinstance(intern_table.get("lsas"), Mapping):
        raise HiveSchemaError("INVALID_MANIFEST", "intern_table must contain 'checkpoints' and 'lsas' mappings.")

    seal_check = manifest.get("seal_check")
    if (
        not isinstance(seal_check, Mapping)
        or seal_check.get("protected_reserves_checked") != len(PROTECTED_SEALED_RESERVES)
        or seal_check.get("collisions") != 0
    ):
        raise HiveSchemaError("INVALID_MANIFEST", "Manifest seal_check failed or incomplete.")

    # Verify shard_id / shard_sha256 / shard_blake3 binding
    exp_id, exp_sha, exp_b3, _ = _compute_shard_digests(
        shard_tier=shard_tier,
        intern_table=intern_table,
        raw_audit_reserve_fraction=float(frac),
        payload_sha256=manifest["payload_sha256"],
        payload_blake3=manifest["payload_blake3"],
        records_merkle_sha256=manifest["records_merkle_sha256"],
    )
    if manifest["shard_sha256"] != exp_sha or manifest["shard_blake3"] != exp_b3 or manifest["shard_id"] != exp_id:
        raise HiveSchemaError(
            "SHARD_MANIFEST_DIGEST_MISMATCH",
            "Manifest shard_id/shard_sha256/shard_blake3 does not match canonical header binding.",
        )

    return dict(manifest)


def pack_content_addressed_shard(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path | str,
    *,
    shard_label: str = "shard",
    raw_audit_reserve_fraction: float = 0.05,
    producer_adapter: str = "unknown",
) -> dict[str, Any]:
    """Validate, tier-isolate, intern, content-address, and write a BEHOLDER-HIVE-01 shard."""
    if not records:
        raise HiveSchemaError("EMPTY_SHARD", "Cannot pack an empty shard.")
    if not _is_finite_number(raw_audit_reserve_fraction) or not (0.0 <= float(raw_audit_reserve_fraction) <= 1.0):
        raise HiveSchemaError("INVALID_RESERVE_FRACTION", "raw_audit_reserve_fraction must be in [0.0, 1.0].")

    validated: list[dict[str, Any]] = [validate_hive_record(r) for r in records]
    tiers = {r["record_tier"] for r in validated}
    if len(tiers) != 1:
        raise HiveSchemaError(
            "MIXED_TIER_SHARD_FORBIDDEN",
            f"Hard invariant violation: cannot mix record tiers {sorted(tiers)} inside one shard.",
        )
    shard_tier = next(iter(tiers))

    # Intern checkpoint_hash and lsa into shard header
    cp_key_to_ref: dict[bytes, str] = {}
    lsa_key_to_ref: dict[bytes, str] = {}
    checkpoints_table: dict[str, Any] = {}
    lsas_table: dict[str, Any] = {}

    interned_lines: list[bytes] = []
    raw_uninterned_bytes = 0
    record_digests: list[str] = []
    independent_units: set[str] = set()
    reserve_record_ids: list[str] = []
    reserve_strata: dict[str, dict[str, int]] = {}

    for rec in validated:
        raw_line = canonical_json_bytes(rec)
        raw_uninterned_bytes += len(raw_line) + 1
        record_digests.append(sha256_bytes(raw_line))
        independent_units.add(rec["root"]["independent_unit"])

        stratum_key = f"{rec['root']['task_family']}::{rec['root']['split']}"
        st = reserve_strata.setdefault(stratum_key, {"total": 0, "raw_audit_reserve": 0})
        st["total"] += 1
        if rec["compressed_state"]["raw_audit_reserve_included"]:
            reserve_record_ids.append(rec["record_id"])
            st["raw_audit_reserve"] += 1

        cp_bytes = canonical_json_bytes(rec["checkpoint_hash"])
        if cp_bytes not in cp_key_to_ref:
            ref = f"cp_{len(cp_key_to_ref)}"
            cp_key_to_ref[cp_bytes] = ref
            checkpoints_table[ref] = copy.deepcopy(rec["checkpoint_hash"])
        cp_ref = cp_key_to_ref[cp_bytes]

        lsa_bytes = canonical_json_bytes(rec["lsa"])
        if lsa_bytes not in lsa_key_to_ref:
            ref = f"lsa_{len(lsa_key_to_ref)}"
            lsa_key_to_ref[lsa_bytes] = ref
            lsas_table[ref] = copy.deepcopy(rec["lsa"])
        lsa_ref = lsa_key_to_ref[lsa_bytes]

        compact_rec = copy.deepcopy(rec)
        compact_rec["checkpoint_hash"] = {"$ref": cp_ref}
        compact_rec["lsa"] = {"$ref": lsa_ref}
        interned_lines.append(canonical_json_bytes(compact_rec))

    intern_table = {"checkpoints": checkpoints_table, "lsas": lsas_table}
    payload_bytes = b"\n".join(interned_lines) + b"\n"
    payload_sha256 = sha256_bytes(payload_bytes)
    payload_blake3, blake3_native = blake3_bytes(payload_bytes)
    merkle_root = _merkle_root_sha256(record_digests)

    shard_id, shard_sha256, shard_blake3, _ = _compute_shard_digests(
        shard_tier=shard_tier,
        intern_table=intern_table,
        raw_audit_reserve_fraction=float(raw_audit_reserve_fraction),
        payload_sha256=payload_sha256,
        payload_blake3=payload_blake3,
        records_merkle_sha256=merkle_root,
    )

    n_records = len(validated)
    reserve_count = len(reserve_record_ids)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "shard_manifest_version": SHARD_MANIFEST_VERSION,
        "hard_invariant": HARD_INVARIANT_TEXT,
        "shard_id": shard_id,
        "shard_label": shard_label,
        "producer_adapter": producer_adapter,
        "shard_tier": shard_tier,
        "payload_filename": "records.jsonl",
        "shard_sha256": shard_sha256,
        "shard_blake3": shard_blake3,
        "blake3_native": blake3_native,
        "payload_sha256": payload_sha256,
        "payload_blake3": payload_blake3,
        "records_merkle_sha256": merkle_root,
        "n_records": n_records,
        "n_independent_roots": len(independent_units),
        "raw_audit_reserve_fraction": round(float(raw_audit_reserve_fraction), 6),
        "raw_audit_reserve_count": reserve_count,
        "raw_audit_reserve_actual_fraction": round(reserve_count / float(n_records), 6),
        "raw_audit_reserve_record_ids": reserve_record_ids,
        "raw_audit_reserve_strata": dict(sorted(reserve_strata.items())),
        "byte_stats": {
            "raw_uninterned_jsonl_bytes": raw_uninterned_bytes,
            "interned_jsonl_bytes": len(payload_bytes),
            "interning_bytes_saved": raw_uninterned_bytes - len(payload_bytes),
            "interned_checkpoints": len(checkpoints_table),
            "interned_lsas": len(lsas_table),
        },
        "intern_table": intern_table,
        "seal_check": {
            "protected_reserves_checked": len(PROTECTED_SEALED_RESERVES),
            "excluded_seed_bands_checked": len(EXCLUDED_AND_SEALED_SEED_BANDS),
            "collisions": 0,
        },
    }
    validate_shard_manifest(manifest)

    shard_dir = Path(output_dir) / shard_label
    shard_dir.mkdir(parents=True, exist_ok=True)
    records_path = shard_dir / "records.jsonl"
    manifest_path = shard_dir / "manifest.json"
    records_path.write_bytes(payload_bytes)
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    return manifest


def unpack_and_verify_shard(
    shard_dir_or_manifest: Path | str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load, cryptographically verify, de-intern, and re-validate every record in a shard."""
    p = Path(shard_dir_or_manifest)
    if p.is_dir():
        manifest_path = p / "manifest.json"
        shard_dir = p
    else:
        manifest_path = p
        shard_dir = p.parent

    if not manifest_path.is_file():
        raise HiveSchemaError("MISSING_MANIFEST", f"Shard manifest not found: {manifest_path.name}")
    try:
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HiveSchemaError("CORRUPT_MANIFEST_JSON", f"Failed to parse manifest JSON: {exc}") from exc

    manifest = validate_shard_manifest(manifest_raw)

    payload_name = manifest["payload_filename"]
    if "/" in payload_name or "\\" in payload_name or ".." in payload_name:
        raise HiveSchemaError("INVALID_PAYLOAD_FILENAME", "payload_filename must be a plain basename.")
    payload_path = shard_dir / payload_name
    if not payload_path.is_file():
        raise HiveSchemaError("MISSING_PAYLOAD", f"Shard payload file missing: {payload_name}")

    payload_bytes = payload_path.read_bytes()
    actual_sha = sha256_bytes(payload_bytes)
    actual_b3, _ = blake3_bytes(payload_bytes)
    if actual_sha != manifest["payload_sha256"]:
        raise HiveSchemaError("PAYLOAD_SHA256_MISMATCH", "records.jsonl SHA-256 tamper detected.")
    if actual_b3 != manifest["payload_blake3"]:
        raise HiveSchemaError("PAYLOAD_BLAKE3_MISMATCH", "records.jsonl BLAKE3 tamper detected.")

    lines = payload_bytes.decode("utf-8").splitlines()
    if len(lines) != manifest["n_records"]:
        raise HiveSchemaError(
            "RECORD_COUNT_MISMATCH",
            f"Expected {manifest['n_records']} records, found {len(lines)}.",
        )

    intern_table = manifest["intern_table"]
    unpacked: list[dict[str, Any]] = []
    record_digests: list[str] = []
    independent_units: set[str] = set()
    reserve_count = 0

    for idx, line in enumerate(lines):
        try:
            raw_rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HiveSchemaError("CORRUPT_RECORD_JSON", f"Invalid JSON on line {idx}: {exc}") from exc
        rec = validate_hive_record(raw_rec, allow_interned_header=intern_table)
        if rec["record_tier"] != manifest["shard_tier"]:
            raise HiveSchemaError(
                "SHARD_TIER_MISMATCH",
                f"Record {idx} tier '{rec['record_tier']}' != manifest shard_tier '{manifest['shard_tier']}'.",
            )
        unpacked.append(rec)
        record_digests.append(sha256_bytes(canonical_json_bytes(rec)))
        independent_units.add(rec["root"]["independent_unit"])
        if rec["compressed_state"]["raw_audit_reserve_included"]:
            reserve_count += 1

    actual_merkle = _merkle_root_sha256(record_digests)
    if actual_merkle != manifest["records_merkle_sha256"]:
        raise HiveSchemaError("MERKLE_ROOT_MISMATCH", "Recomputed records Merkle root does not match manifest.")
    if len(independent_units) != manifest["n_independent_roots"]:
        raise HiveSchemaError("ROOT_COUNT_MISMATCH", "Independent root count mismatch.")
    if reserve_count != manifest["raw_audit_reserve_count"]:
        raise HiveSchemaError("RESERVE_COUNT_MISMATCH", "raw_audit_reserve_count mismatch.")

    return manifest, unpacked
