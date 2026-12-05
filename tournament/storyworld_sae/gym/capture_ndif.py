"""Prompt-only Inkling captures using the official nnsight 0.8 visit API.

Native imports are lazy. ``--dry-run`` validates public inputs without a model,
credentials, torch, or a network request. The output contract is shared with trace.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace

SCHEMA = "swl01/activation-capture/v1"
SPLITS = {"train", "calibration", "evaluation"}
PUBLIC_FIELDS = {"case_id", "root_id", "split", "model_input", "presentation", "evidence_stage", "target_query"}
DEFAULT_VISITS = (12, 17, 24, 29, 36, 41, 42, 44, 46, 47)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def json_sha256(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def read_public_rows(path):
    rows, seen, root_splits = [], set(), {}
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: expected an object")
        extra = set(row) - PUBLIC_FIELDS
        if extra:
            raise ValueError(f"line {line_number}: fields outside public schema: {sorted(extra)}")
        for field in ("case_id", "root_id", "model_input"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"line {line_number}: missing nonempty {field}")
        if row.get("split") not in SPLITS:
            raise ValueError(f"line {line_number}: invalid split")
        if row["case_id"] in seen:
            raise ValueError("duplicate case_id")
        root = row["root_id"]
        if root in root_splits and root_splits[root] != row["split"]:
            raise ValueError("generator root crosses splits")
        root_splits[root] = row["split"]
        seen.add(row["case_id"])
        rows.append(row)
    if not rows:
        raise ValueError("public question file is empty")
    return rows


def visit_address(config, visit):
    """Return physical layer and zero-based invocation from actual model config."""
    if isinstance(config, dict):
        config = SimpleNamespace(**config)
    n = config.num_hidden_layers
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    if any(type(x) is not int for x in (n, start, end, passes)) or not 0 <= start < end <= n or passes < 1:
        raise ValueError("invalid loop configuration")
    total = n + (end - start) * (passes - 1)
    if type(visit) is not int or not 0 <= visit < total:
        raise ValueError(f"visit must lie in [0, {total})")
    if visit < start:
        return visit, 0
    if visit < start + (end - start) * passes:
        offset = visit - start
        return start + offset % (end - start), offset // (end - start)
    return visit - (end - start) * (passes - 1), 0


def visit_records(config, visits):
    visits = list(visits)
    if not visits or visits != sorted(set(visits)):
        raise ValueError("visits must be unique and in execution order")
    return [{"visit": v, "physical_layer": visit_address(config, v)[0],
             "pass": visit_address(config, v)[1], "hook": "layer_input"} for v in visits]


def tokenize_rows(rows, tokenizer, max_tokens=8192):
    inputs, metadata = [], []
    for row in rows:
        ids = tokenizer.encode(row["model_input"], add_special_tokens=False)
        if not ids or len(ids) > max_tokens:
            raise ValueError(f"case {row['case_id']}: token length {len(ids)} exceeds accepted range")
        item = {key: value for key, value in row.items() if key != "model_input"}
        item.update(read_position=len(ids) - 1, token_count=len(ids),
                    prompt_sha256=sha256_bytes(row["model_input"].encode()),
                    token_ids_sha256=json_sha256(ids))
        inputs.append(ids)
        metadata.append(item)
    return inputs, metadata


def tokenizer_fingerprint(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    payload = {"class": type(tokenizer).__name__, "special_tokens": tokenizer.special_tokens_map,
               "backend": backend.to_str() if backend is not None else tokenizer.get_vocab()}
    return json_sha256(payload)


def _ndif_batch(model, inputs, addresses, score_token_ids, top_k):
    # This function references only public token IDs, hook addresses and public
    # readout choices. Oracle rows and training targets never enter its scope.
    import nnsight
    import torch
    tensors = [(torch.tensor([ids], dtype=torch.long), len(ids) - 1) for ids in inputs]
    with model.session(remote=True):
        captured = nnsight.save([])
        for ids, position in tensors:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                hidden, visit_top_ids, visit_top_probs, visit_scores, dtypes = [], [], [], [], []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        h = model.model.language_model.layers[layer].input[0, position]
                        hidden.append(h.detach().clone().float().cpu())
                        dtypes.append(str(h.dtype))
                        if top_k or score_token_ids:
                            probabilities = model.lm_head(model.model.language_model.norm(h)).float().softmax(-1)
                            if top_k:
                                values, indices = probabilities.topk(top_k)
                                visit_top_ids.append(indices.detach().cpu())
                                visit_top_probs.append(values.detach().cpu())
                            if score_token_ids:
                                visit_scores.append(probabilities[score_token_ids].detach().cpu())
                final_probabilities = model.output.logits[0, position].float().softmax(-1)
                final_values, final_indices = final_probabilities.topk(max(top_k, 1))
                result = {"hidden": hidden, "activation_dtypes": dtypes,
                          "visit_top_ids": visit_top_ids, "visit_top_probs": visit_top_probs,
                          "visit_scores": visit_scores,
                          "final_top_ids": final_indices.detach().cpu(),
                          "final_top_probs": final_values.detach().cpu(),
                          "final_scores": final_probabilities[score_token_ids].detach().cpu()}
            captured.append(result)
    return captured


def write_capture(output_dir, activations, manifest, **extra_arrays):
    import numpy as np
    h = np.asarray(activations)
    if h.dtype.kind != "f" or h.ndim != 3 or min(h.shape) < 1 or not np.isfinite(h).all():
        raise ValueError("capture must be finite floating [cases, visits, hidden]")
    if len(manifest.get("rows", [])) != h.shape[0] or len(manifest.get("visits", [])) != h.shape[1]:
        raise ValueError("capture/manifest shape mismatch")
    if "targets" in extra_arrays:
        raise ValueError("targets belong in a separate evaluator-owned artifact")
    for key, value in extra_arrays.items():
        arr = np.asarray(value)
        if arr.dtype.kind == "O" or arr.shape[0] != h.shape[0] or not np.isfinite(arr).all():
            raise ValueError(f"invalid extra array {key}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "capture.pending.npz"
    stored = h.astype(np.float32)
    if not np.isfinite(stored).all():
        raise ValueError("activation values overflow float32 storage")
    np.savez_compressed(temporary, activations=stored, **extra_arrays)
    target = output / "capture.npz"
    temporary.replace(target)
    manifest = dict(manifest, schema=SCHEMA, shape=list(h.shape), storage_dtype="float32",
                    capture_sha256=file_sha256(target))
    (output / "manifest.pending.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (output / "manifest.pending.json").replace(output / "manifest.json")
    return manifest


def capture(rows, output_dir, *, model_id, revision=None, visits=DEFAULT_VISITS,
            batch_size=8, max_tokens=8192, score_token_ids=(), top_k=10):
    import numpy as np
    import nnsight
    import torch
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    if batch_size < 1 or max_tokens < 1 or top_k < 0:
        raise ValueError("invalid capture size")
    if not importlib.metadata.version("nnsight").startswith("0.8."):
        raise RuntimeError("this runner uses the documented nnsight 0.8 API; use the challenge lockfile")
    revision_args = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **revision_args)
    token_lists, row_metadata = tokenize_rows(rows, tokenizer, max_tokens)
    model = TransformersModel(model_id, **revision_args)
    config = model.config.text_config
    records = visit_records(config, visits)
    addresses = [(r["physical_layer"], r["pass"]) for r in records]
    vocab_size = config.vocab_size
    score_token_ids = list(score_token_ids)
    if len(set(score_token_ids)) != len(score_token_ids) or any(type(x) is not int or not 0 <= x < vocab_size for x in score_token_ids) or top_k > vocab_size:
        raise ValueError("invalid requested readout tokens")
    all_results = []
    manifest = {"schema": SCHEMA, "model_id": model_id, "requested_revision": revision,
                "observed_config_revision": getattr(model.config, "_commit_hash", None),
                "checkpoint_sha256": None, "provenance_status": "remote_id_only",
                "qualification_status": "checkpoint_identity_unverified",
                "tokenizer_sha256": tokenizer_fingerprint(tokenizer), "source_sha256": file_sha256(__file__),
                "execution": "native_ndif_capture", "read_policy": "prompt_only_final_token",
                "hook_path": "model.model.language_model.layers[physical_layer].input[0, read_position]",
                "loop_config": {k: getattr(config, k) for k in ("num_hidden_layers", "loop_layer_index_start", "loop_layer_index_end", "loop_num_passes")},
                "versions": {p: importlib.metadata.version(p) for p in ("nnsight", "torch", "transformers", "numpy")},
                "visits": records, "rows": [], "target_names": [],
                "score_token_ids": score_token_ids, "expected_cases": len(rows), "complete": False,
                "bpd_weight_maps": {"status": "unavailable", "reason": "NDIF model weights are unavailable for direct reading"}}
    for start in range(0, len(rows), batch_size):
        batch = _ndif_batch(model, token_lists[start:start + batch_size], addresses, score_token_ids, top_k)
        if len(batch) != len(token_lists[start:start + batch_size]):
            raise RuntimeError("NDIF returned an incomplete batch")
        all_results.extend(batch)
        hidden = np.stack([torch.stack(r["hidden"]).numpy() for r in all_results])
        extra = {"final_top_ids": np.stack([r["final_top_ids"].numpy() for r in all_results]),
                 "final_top_probs": np.stack([r["final_top_probs"].numpy() for r in all_results])}
        if top_k:
            extra["visit_top_ids"] = np.stack([torch.stack(r["visit_top_ids"]).numpy() for r in all_results])
            extra["visit_top_probs"] = np.stack([torch.stack(r["visit_top_probs"]).numpy() for r in all_results])
        if score_token_ids:
            extra["visit_score_probs"] = np.stack([torch.stack(r["visit_scores"]).numpy() for r in all_results])
            extra["final_score_probs"] = np.stack([r["final_scores"].numpy() for r in all_results])
        manifest.update(rows=row_metadata[:len(all_results)], complete=len(all_results) == len(rows),
                        native_activation_dtypes=sorted({dtype for r in all_results for dtype in r["activation_dtypes"]}))
        manifest = write_capture(output_dir, hidden, manifest, **extra)
        print(f"Captured {len(all_results)}/{len(rows)} public cases", flush=True)
    return manifest


def capture_paired_edit(model, token_ids, *, physical_layer, invocation, delta,
                        score_token_ids=(), sham_atol=1e-6, dose_tolerance=0.01):
    """Run one residual addition at one invocation; return native dose/readout evidence.

    This Python entry point accepts a delta prepared by trace.py. Persistent
    shared-weight edits require the separate source-locked local adapter.
    """
    import nnsight
    import torch
    config = model.config.text_config
    total_visits = config.num_hidden_layers + (config.loop_layer_index_end - config.loop_layer_index_start) * (config.loop_num_passes - 1)
    if (physical_layer, invocation) not in {visit_address(config, v) for v in range(total_visits)}:
        raise ValueError("edit address is not an actual model invocation")
    if type(physical_layer) is not int or type(invocation) is not int:
        raise ValueError("edit address needs integer layer and invocation")
    score_token_ids = list(score_token_ids)
    if len(set(score_token_ids)) != len(score_token_ids) or any(type(t) is not int or not 0 <= t < config.vocab_size for t in score_token_ids):
        raise ValueError("invalid public score token IDs")
    ids = torch.tensor([token_ids], dtype=torch.long)
    position = len(token_ids) - 1
    delta = torch.as_tensor(delta, dtype=torch.float32).detach().cpu()
    if delta.ndim != 1 or delta.numel() != config.hidden_size or not torch.isfinite(delta).all() or position < 0:
        raise ValueError("edit needs one finite hidden-width vector and nonempty prompt")
    with model.session(remote=True):
        measurements = nnsight.save({"sham_hook_count": 0, "edit_hook_count": 0, "hook_events": []})
        with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}):
            clean_p = model.output.logits[0, position].float().softmax(-1).detach()
        with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as sham_trace:
            for _ in sham_trace.iter[invocation]:
                measurements["sham_hook_count"] += 1
                sham_h = model.model.language_model.layers[physical_layer].input[0, position].detach().clone()
                model.model.language_model.layers[physical_layer].input[0, position] = sham_h + torch.zeros_like(sham_h)
                sham_after = model.model.language_model.layers[physical_layer].input[0, position].detach().clone()
                measurements["sham_write_l2"] = (sham_after.float() - sham_h.float()).norm().cpu()
            sham_p = model.output.logits[0, position].float().softmax(-1).detach()
        with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as edit_trace:
            for _ in edit_trace.iter[invocation]:
                measurements["edit_hook_count"] += 1
                measurements["hook_events"].append({"physical_layer": physical_layer, "pass": invocation,
                                                   "hook": "layer_input", "read_position": position, "edited": True})
                before = model.model.language_model.layers[physical_layer].input[0, position].detach().clone()
                cast_delta = delta.to(device=before.device, dtype=before.dtype)
                model.model.language_model.layers[physical_layer].input[0, position] = before + cast_delta
                after = model.model.language_model.layers[physical_layer].input[0, position].detach().clone()
                delivered = after.float() - before.float()
                measurements["activation_before"] = before.float().cpu()
                measurements["activation_after"] = after.float().cpu()
                measurements["native_dtype"] = str(before.dtype)
                measurements["delivered_l2"] = delivered.norm().cpu()
                measurements["requested_l2"] = delta.norm().cpu()
                measurements["baseline_activation_max_abs"] = (before.float() - sham_h.float()).abs().max().cpu()
            edited_p = model.output.logits[0, position].float().softmax(-1).detach()
            measurements["full_head_width"] = clean_p.shape[-1]
            measurements["clean_full_probs"] = clean_p.cpu()
            measurements["sham_full_probs"] = sham_p.cpu()
            measurements["edited_full_probs"] = edited_p.cpu()
            measurements["sham_full_head_max_abs"] = (clean_p - sham_p).abs().max().cpu()
            measurements["edited_full_head_max_abs"] = (clean_p - edited_p).abs().max().cpu()
            measurements["edited_full_head_l1"] = (clean_p - edited_p).abs().sum().cpu()
            measurements["score_token_ids"] = list(score_token_ids)
            measurements["clean_score_probs"] = clean_p[list(score_token_ids)].cpu()
            measurements["edited_score_probs"] = edited_p[list(score_token_ids)].cpu()
    measurements["sham_parity_pass"] = (float(measurements["sham_full_head_max_abs"]) <= sham_atol
                                          and float(measurements["sham_write_l2"]) <= sham_atol
                                          and float(measurements["baseline_activation_max_abs"]) <= sham_atol)
    requested = float(measurements["requested_l2"])
    measurements["dose_pass"] = abs(float(measurements["delivered_l2"]) - requested) <= dose_tolerance * max(requested, 1e-12)
    measurements["hook_count_pass"] = measurements["sham_hook_count"] == 1 and measurements["edit_hook_count"] == 1
    measurements["eligible"] = measurements["sham_parity_pass"] and measurements["dose_pass"] and measurements["hook_count_pass"]
    measurements["intervention_kind"] = "activation_at_invocation"
    measurements["physical_layer"] = physical_layer
    measurements["pass"] = invocation
    measurements["read_position"] = position
    return measurements


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-id", default=os.getenv("MODEL_ID"))
    parser.add_argument("--revision")
    parser.add_argument("--visits", default=",".join(map(str, DEFAULT_VISITS)))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--score-token-ids", default="")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    rows = read_public_rows(args.questions)
    visits = [int(v) for v in args.visits.split(",") if v]
    if not visits or visits != sorted(set(visits)) or any(v < 0 for v in visits):
        parser.error("visits must be sorted, unique, nonnegative")
    if args.dry_run:
        output = Path(args.out)
        output.mkdir(parents=True, exist_ok=True)
        plan = {"schema": "swl01/capture-plan/v1", "status": "validated_inputs_only",
                "question_file_sha256": file_sha256(args.questions), "cases": len(rows),
                "roots": len({r["root_id"] for r in rows}), "splits": sorted({r["split"] for r in rows}),
                "requested_visits": visits, "model_id": args.model_id, "requested_revision": args.revision,
                "native_execution": False, "remaining_checks": ["tokenizer", "deployed model loop config", "remote invocation", "checkpoint identity"]}
        (output / "capture-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan, indent=2))
        return
    if not args.model_id:
        parser.error("provide --model-id or MODEL_ID")
    capture(rows, args.out, model_id=args.model_id, revision=args.revision, visits=visits,
            batch_size=args.batch_size, max_tokens=args.max_tokens, top_k=args.top_k,
            score_token_ids=[int(t) for t in args.score_token_ids.split(",") if t])


if __name__ == "__main__":
    main()
