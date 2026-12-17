"""Check a full finite transformer evaluator inside Lean's kernel.

Only the exact integer deployment JSON is certified. Python proposes every
intermediate state and output, then Lean recomputes the state/output equalities.
Both successful contracts and exact counterexample sets are kernel-checked.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

HERE = Path(__file__).resolve().parent
DOMAIN = list(itertools.product((0, 1), repeat=3))
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
REQUIRED_LEAN_VERSION = "4.19.0"
BASE_THEOREMS = [
    "model_well_formed", "clean_logit_table", "interchange_logit_table",
    "clean_wrong_exact", "interchange_wrong_exact",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _integer(x: Any) -> bool:
    return type(x) is int


def _vector(x: Any, n: int) -> bool:
    return isinstance(x, list) and len(x) == n and all(_integer(v) for v in x)


def _matrix(x: Any, r: int, c: int) -> bool:
    return isinstance(x, list) and len(x) == r and all(_vector(v, c) for v in x)


def validate_model(model: dict[str, Any]) -> None:
    if not isinstance(model, dict):
        raise ValueError("model must be a JSON object")
    expected = {
        "schema": "LVMI01/integer-transformer/v1", "depth": 2,
        "d_model": 4, "d_ff": 8, "n_tokens": 4,
        "attention": "uniform_qk_zero", "activation": "relu",
        "arithmetic": "unbounded_integer_floor_division",
    }
    for key, value in expected.items():
        if model.get(key) != value or (isinstance(value, int) and not _integer(model.get(key))):
            raise ValueError(f"unsupported {key}: {model.get(key)!r}")
    if not _integer(model.get("scale")) or model["scale"] <= 0:
        raise ValueError("scale must be a positive integer")
    if model.get("architecture") not in ("tied", "untied"):
        raise ValueError("architecture must be tied or untied")
    blocks = model.get("blocks")
    required = 1 if model["architecture"] == "tied" else 2
    if not isinstance(blocks, list) or len(blocks) != required:
        raise ValueError(f"architecture requires {required} stored blocks")
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"block {index} must be a JSON object")
        for key, r, c in (("attention_weight", 4, 4), ("mlp_in_weight", 8, 4), ("mlp_out_weight", 4, 8)):
            if not _matrix(block.get(key), r, c):
                raise ValueError(f"block {index}: {key} must be integer {r} by {c}")
        for key, n in (("attention_bias", 4), ("mlp_in_bias", 8), ("mlp_out_bias", 4)):
            if not _vector(block.get(key), n):
                raise ValueError(f"block {index}: {key} must be integer vector length {n}")
    if not _vector(model.get("head_weight"), 4) or not _integer(model.get("head_bias")):
        raise ValueError("invalid scalar affine head")


def affine(scale: int, weights: list[list[int]], bias: list[int], x: list[int]) -> list[int]:
    return [sum(w * z for w, z in zip(row, x)) // scale + b for row, b in zip(weights, bias)]


def run_block(scale: int, block: dict[str, Any], states: list[list[int]]) -> list[list[int]]:
    mean = [sum(row[j] for row in states) // 4 for j in range(4)]
    attention = affine(scale, block["attention_weight"], block["attention_bias"], mean)
    result = []
    for token in states:
        residual = [a + b for a, b in zip(token, attention)]
        hidden = [max(0, z) for z in affine(scale, block["mlp_in_weight"], block["mlp_in_bias"], residual)]
        delta = affine(scale, block["mlp_out_weight"], block["mlp_out_bias"], hidden)
        result.append([a + b for a, b in zip(residual, delta)])
    return result


def embed(scale: int, bits: tuple[int, int, int]) -> list[list[int]]:
    a, b, n = (scale * (2 * bit - 1) for bit in bits)
    return [[a, 0, 0, 0], [0, b, 0, 0], [0, 0, n, 0], [0, 0, 0, scale]]


def exact_tables(model: dict[str, Any]) -> dict[str, Any]:
    validate_model(model)
    scale = model["scale"]
    first, second = model["blocks"][0], model["blocks"][-1]
    first_states = [run_block(scale, first, embed(scale, bits)) for bits in DOMAIN]

    def read(states: list[list[int]]) -> int:
        final = run_block(scale, second, states)
        return sum(w * x for w, x in zip(model["head_weight"], final[3])) // scale + model["head_bias"]

    clean = [read(state) for state in first_states]
    interchange = []
    for base in first_states:
        for donor in first_states:
            patched = [row[:] for row in base]
            patched[3][0] = donor[3][0]
            interchange.append(read(patched))
    clean_targets = [a ^ b for a, b, _ in DOMAIN]
    patch_targets = [donor[0] ^ base[1] for base in DOMAIN for donor in DOMAIN]
    clean_wrong = [i for i, (z, y) in enumerate(zip(clean, clean_targets)) if int(z > 0) != y]
    patch_wrong = [i for i, (z, y) in enumerate(zip(interchange, patch_targets)) if int(z > 0) != y]
    return {
        "first_states": first_states, "clean_logits": clean, "interchange_logits": interchange,
        "clean_targets": clean_targets, "interchange_targets": patch_targets,
        "task_wrong_indices": clean_wrong, "interchange_wrong_indices": patch_wrong,
        "clean_signed_margins": [(2 * y - 1) * z for y, z in zip(clean_targets, clean)],
        "interchange_signed_margins": [(2 * y - 1) * z for y, z in zip(patch_targets, interchange)],
    }


def lean_literal(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(lean_literal(v) for v in value) + "]"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return f"({value})" if value < 0 else str(value)
    raise TypeError(type(value))


def lean_bits(index: int) -> str:
    return "⟨" + ", ".join("true" if b else "false" for b in DOMAIN[index]) + "⟩"


def _block_literal(block: dict[str, Any]) -> str:
    fields = (("attentionWeight", "attention_weight"), ("attentionBias", "attention_bias"),
              ("mlpInWeight", "mlp_in_weight"), ("mlpInBias", "mlp_in_bias"),
              ("mlpOutWeight", "mlp_out_weight"), ("mlpOutBias", "mlp_out_bias"))
    return "{\n" + ",\n".join(f"  {lean} := {lean_literal(block[python])}" for lean, python in fields) + "\n}"


def render_certificate(model: dict[str, Any], tables: dict[str, Any], model_sha: str,
                       semantics_text: str | None = None) -> tuple[str, list[str]]:
    semantics = (HERE / "formal" / "Factory.lean").read_text() if semantics_text is None else semantics_text
    parts = [semantics, "\nset_option maxRecDepth 30000\nset_option maxHeartbeats 50000000\nnamespace LVMI01.Checked\n",
             f"-- Exact deployment model SHA-256: {model_sha}\n",
             "def firstBlock : Block := " + _block_literal(model["blocks"][0]) + "\n"]
    if model["architecture"] == "tied":
        parts.append("def secondBlock : Block := firstBlock\n")
    else:
        parts.append("def secondBlock : Block := " + _block_literal(model["blocks"][1]) + "\n")
    parts.append("def model : Model := {\n" +
                 f"  scale := {model['scale']}, first := firstBlock, second := secondBlock,\n" +
                 f"  headWeight := {lean_literal(model['head_weight'])}, headBias := {lean_literal(model['head_bias'])},\n" +
                 f"  tied := {lean_literal(model['architecture'] == 'tied')}\n}}\n")
    parts.append("theorem model_well_formed : wellFormed model = true := by decide\n")
    for i, state in enumerate(tables["first_states"]):
        parts.append(f"theorem first_{i} : firstState model {lean_bits(i)} = {lean_literal(state)} := by decide\n")
    for i, logit in enumerate(tables["clean_logits"]):
        parts.append(f"theorem clean_{i} : cleanLogit model {lean_bits(i)} = {lean_literal(logit)} := by\n"
                     f"  unfold cleanLogit\n  rw [first_{i}]\n  decide\n")
    for i, logit in enumerate(tables["interchange_logits"]):
        base, donor = divmod(i, 8)
        lemmas = f"first_{base}" + (f", first_{donor}" if base != donor else "")
        parts.append(f"theorem interchange_{i} : interchangeLogit model {lean_bits(base)} {lean_bits(donor)} = {lean_literal(logit)} := by\n"
                     f"  unfold interchangeLogit\n  rw [{lemmas}]\n  decide\n")
    clean_lemmas = ", ".join(f"clean_{i}" for i in range(8))
    patch_lemmas = ", ".join(f"interchange_{i}" for i in range(64))
    parts.append(f"theorem clean_logit_table : cleanLogits model = {lean_literal(tables['clean_logits'])} := by\n"
                 f"  simp only [cleanLogits, domain, List.map_cons, List.map_nil, {clean_lemmas}]\n")
    parts.append(f"theorem interchange_logit_table : interchangeLogits model = {lean_literal(tables['interchange_logits'])} := by\n"
                 f"  simp only [interchangeLogits, domain, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, {patch_lemmas}]\n  rfl\n")
    clean_wrong_list = "[" + ", ".join(lean_bits(i) for i in tables["task_wrong_indices"]) + "]"
    patch_wrong_list = "[" + ", ".join(f"({lean_bits(i // 8)}, {lean_bits(i % 8)})" for i in tables["interchange_wrong_indices"]) + "]"
    parts.append(f"theorem clean_wrong_exact : cleanWrong model = {clean_wrong_list} := by\n"
                 f"  simp [cleanWrong, domain, predicts, target, {clean_lemmas}]\n")
    parts.append(f"theorem interchange_wrong_exact : interchangeWrong model = {patch_wrong_list} := by\n"
                 f"  simp [interchangeWrong, domain, predicts, interchangeTarget, {patch_lemmas}]\n")
    required = list(BASE_THEOREMS)
    if not tables["task_wrong_indices"]:
        parts.append("theorem clean_contract (x : Bits) : predicts (cleanLogit model x) = target x := by\n"
                     "  cases x with\n  | mk a b n =>\n    cases a <;> cases b <;> cases n <;>\n"
                     f"      simp only [{clean_lemmas}] <;> decide\n")
        required.append("clean_contract")
    if not tables["interchange_wrong_indices"]:
        parts.append("theorem interchange_contract (base donor : Bits) :\n"
                     "    predicts (interchangeLogit model base donor) = interchangeTarget base donor := by\n"
                     "  cases base with\n  | mk a b n =>\n    cases donor with\n    | mk c d z =>\n"
                     "      cases a <;> cases b <;> cases n <;> cases c <;> cases d <;> cases z <;>\n"
                     f"        simp only [{patch_lemmas}] <;> decide\n")
        required.append("interchange_contract")
    parts.extend(f"#print axioms {name}\n" for name in required)
    parts.append("end LVMI01.Checked\n")
    return "\n".join(parts), required


def audit_axioms(log: str, required: list[str]) -> tuple[bool, dict[str, list[str]], list[str]]:
    found: dict[str, list[str]] = {}
    for name, payload in re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", log):
        found[name] = [x.strip() for x in payload.split(",") if x.strip()]
    for name in re.findall(r"'([^']+)' does not depend on any axioms", log):
        found[name] = []
    errors = []
    for name in required:
        full_name = "LVMI01.Checked." + name
        if full_name not in found:
            errors.append(f"missing axiom report: {full_name}")
        elif set(found[full_name]) - ALLOWED_AXIOMS:
            errors.append(f"unapproved axioms: {full_name}: {found[full_name]}")
    if "sorryAx" in log or "ofReduceBool" in log:
        errors.append("forbidden proof axiom present")
    return not errors, found, errors


def certify_model(model_path: Path, output_dir: Path, lean_executable: str, timeout: int = 240) -> dict[str, Any]:
    model_path, output_dir = Path(model_path).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "certificate.json").exists():
        raise FileExistsError(f"certificate already exists: {output_dir}")
    # Parse, hash and render the same immutable byte snapshots. A concurrent
    # edit of an input path cannot change the meaning of an issued receipt.
    model_bytes = model_path.read_bytes()
    semantics_bytes = (HERE / "formal" / "Factory.lean").read_bytes()
    semantics_text = semantics_bytes.decode("utf-8")
    (output_dir / "model.snapshot.json").write_bytes(model_bytes)
    receipt: dict[str, Any] = {
        "schema": "LVMI01/certificate/v1", "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "semantics_sha256": hashlib.sha256(semantics_bytes).hexdigest(),
        "scope": "all 8 Boolean inputs and all 64 query-coordinate donor interventions at two visits",
        "deployment_semantics": "unbounded integer floor arithmetic with uniform Q=K=0 attention",
        "float_backend_equivalence": "outside Lean certificate scope",
        "training_algorithm_verification": "outside Lean certificate scope",
        "success_criterion": "class 1 iff integer logit > 0; class 0 includes zero",
        "lean_returncode": None,
        "required_lean_version": REQUIRED_LEAN_VERSION,
        "lean_version": None,
        "executable_sha256": None,
        "olean_exists": False,
        "olean_sha256": None,
    }
    try:
        model = json.loads(model_bytes)
        tables = exact_tables(model)
        source, required = render_certificate(model, tables, receipt["model_sha256"], semantics_text=semantics_text)
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        receipt.update(status="INVALID_MODEL", error=str(exc), accepted=False)
        (output_dir / "certificate.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        return receipt
    source_path = output_dir / "Certificate.lean"
    source_bytes = source.encode("utf-8")
    source_path.write_bytes(source_bytes)
    receipt.update({k: v for k, v in tables.items() if k != "first_states"})
    receipt.update(source_sha256=hashlib.sha256(source_bytes).hexdigest(), required_theorems=required,
                   clean_cases=8, interchange_cases=64,
                   zero_logit_count=sum(z == 0 for z in tables["clean_logits"] + tables["interchange_logits"]))
    start = time.monotonic()
    env = os.environ.copy()
    env.pop("LEAN_PATH", None)
    env.pop("LEAN_SRC_PATH", None)
    executable_path = Path(shutil.which(str(lean_executable)) or str(lean_executable)).resolve()
    olean_path = output_dir / "Checked.olean"
    # An interrupted former attempt must not donate a stale compiled object.
    if olean_path.exists():
        olean_path.unlink()
    command = [str(executable_path), "-o", str(olean_path), str(source_path)]
    receipt["command"] = [Path(lean_executable).name, "-o", "Checked.olean", "Certificate.lean"]
    try:
        receipt["executable_sha256"] = sha256(executable_path)
        version = subprocess.run([str(executable_path), "--version"], cwd=output_dir, env=env,
                                 capture_output=True, text=True, timeout=min(timeout, 15))
        receipt["lean_version"] = (version.stdout + version.stderr).strip()
        receipt["version_returncode"] = version.returncode
        version_match = re.search(r"\bversion\s+(\d+\.\d+\.\d+)\b", receipt["lean_version"])
        if version.returncode != 0 or not version_match or version_match.group(1) != REQUIRED_LEAN_VERSION:
            log = receipt["lean_version"] + "\nExpected Lean version " + REQUIRED_LEAN_VERSION + "\n"
            receipt.update(status="TOOLCHAIN_MISMATCH", accepted=False, kernel_checked=False)
        else:
            result = subprocess.run(command, cwd=output_dir, env=env, capture_output=True, text=True, timeout=timeout)
            log = result.stdout + result.stderr
            receipt["lean_returncode"] = result.returncode
            valid_axioms, axioms, errors = audit_axioms(log, required)
            receipt.update(axioms=axioms, axiom_audit_errors=errors)
            receipt["olean_exists"] = olean_path.is_file() and olean_path.stat().st_size > 0
            if receipt["olean_exists"]:
                receipt["olean_sha256"] = sha256(olean_path)
            provenance_ok = (sha256(source_path) == receipt["source_sha256"] and
                             sha256(executable_path) == receipt["executable_sha256"] and
                             sha256(output_dir / "model.snapshot.json") == receipt["model_sha256"])
            receipt["provenance_stable"] = provenance_ok
            checked = result.returncode == 0 and valid_axioms and receipt["olean_exists"] and provenance_ok
            if checked:
                passed = not tables["task_wrong_indices"] and not tables["interchange_wrong_indices"]
                receipt.update(status="EXACT_FINITE_DOMAIN" if passed else "CERTIFIED_COUNTEREXAMPLES",
                               accepted=passed, kernel_checked=True)
            else:
                receipt.update(status="LEAN_REJECTED" if provenance_ok else "PROVENANCE_MISMATCH",
                               accepted=False, kernel_checked=False)
    except subprocess.TimeoutExpired as exc:
        def decoded(x: str | bytes | None) -> str:
            return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
        log = decoded(exc.stdout) + decoded(exc.stderr) + f"\nTIMEOUT after {timeout} seconds\n"
        receipt.update(status="LEAN_TIMEOUT", accepted=False, kernel_checked=False)
    except OSError as exc:
        log = str(exc) + "\n"
        receipt.update(status="LEAN_UNAVAILABLE", accepted=False, kernel_checked=False)
    receipt["elapsed_seconds"] = time.monotonic() - start
    (output_dir / "lean.log").write_text(log)
    receipt["log_sha256"] = sha256(output_dir / "lean.log")
    (output_dir / "certificate.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    result = certify_model(args.model, args.out, args.lean, args.timeout)
    print(json.dumps({k: result[k] for k in ("status", "accepted", "model_sha256", "lean_returncode")}, indent=2))
    return 0 if result.get("kernel_checked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
