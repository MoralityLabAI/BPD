"""Freeze an E2-to-E1 edit panel, execute native forwards, and score head effects.

Feature selection sees train/calibration targets. Planning and native execution
accept only public prompts and frozen numerical artifacts. Outcome labels enter
the optional score phase after complete intervention receipts exist.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import numpy as np

from .analyze import _identity, _observable_hashes, load_targets, write_json
from .capture_ndif import (capture_paired_edit, json_sha256, read_public_rows,
                          sha256_bytes, tokenize_rows, tokenizer_fingerprint, visit_address)
from .sae import TopKSAE
from .trace import (file_sha256, load_capture, matched_deltas, projection_donor_delta,
                    sae_donor_delta, select_sae_features)

SOURCE_FILES = ("intervene.py", "sae.py", "trace.py", "analyze.py", "capture_ndif.py")


def source_hashes():
    return {name: file_sha256(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def frozen_bundle(directory):
    directory = Path(directory)
    frozen = json.loads((directory / "frozen.json").read_text())
    if frozen.get("schema") != "swl01/frozen-probes/v1":
        raise ValueError("unknown frozen representation schema")
    for name, digest in frozen["artifacts_sha256"].items():
        if Path(name).name != name or file_sha256(directory/name) != digest:
            raise ValueError("frozen representation bytes changed")
    return frozen


def visit_index(frozen, visit):
    indices = [i for i, value in enumerate(frozen["visits"]) if value["address"]["visit"] == visit]
    if len(indices) != 1:
        raise ValueError("choose one actual captured visit ID")
    return indices[0]


def select_features(frozen_dir, captures, manifest, out, *, visit, targets=None,
                    target_name=None, feature_ids=None, feature_count=1):
    """Create the feature-selection artifact before any evaluation inspection."""
    frozen_dir, out = Path(frozen_dir), Path(out)
    frozen = frozen_bundle(frozen_dir)
    h, meta = load_capture(captures, manifest)
    if file_sha256(captures) != frozen["source_capture_sha256"] or _identity(meta) != frozen["identity"]:
        raise ValueError("feature selection must use the frozen train/calibration capture")
    if {r["split"] for r in meta["rows"]} != {"train", "calibration"}:
        raise ValueError("feature selection requires train/calibration only")
    v = visit_index(frozen, visit)
    sae = TopKSAE.load(frozen_dir/f"sae_{v}.npz")
    if feature_ids is None:
        if targets is None or target_name is None or file_sha256(targets) != frozen["source_targets_sha256"]:
            raise ValueError("semantic selection needs the original fit targets and one target name")
        y, names = load_targets(targets, meta["rows"])
        if target_name not in names:
            raise ValueError("unknown semantic target")
        feature_ids, selection = select_sae_features(sae, h[:, v], y[:, names.index(target_name)],
                                                    meta["rows"], feature_count)
    else:
        feature_ids = list(feature_ids)
        if not feature_ids or any(type(i) is not int or not 0 <= i < len(sae.decoder) for i in feature_ids) or len(set(feature_ids)) != len(feature_ids):
            raise ValueError("explicit feature IDs must be unique valid coordinates")
        selection = {"selection": "explicit_feature_list_frozen_before_evaluation", "feature_ids": feature_ids}
    artifact = {"schema": "swl01/feature-selection/v1", "frozen_sha256": file_sha256(frozen_dir/"frozen.json"),
                "visit_index": v, "address": frozen["visits"][v]["address"], "feature_ids": feature_ids,
                "selection": selection, "target_name": target_name,
                "source_capture_sha256": file_sha256(captures),
                "exposure_root_ids": frozen["exposure_root_ids"], "source_hashes": source_hashes(),
                "native_execution": False}
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, artifact)
    return artifact


def plan(frozen_dir, selection_file, captures, manifest, questions, out, *,
         recipient_id, donor_id, requested_l2, minimum_retained_fraction=.5, noise_seed=0):
    frozen_dir, out = Path(frozen_dir), Path(out)
    frozen = frozen_bundle(frozen_dir)
    selection = json.loads(Path(selection_file).read_text())
    if selection.get("schema") != "swl01/feature-selection/v1" or selection["frozen_sha256"] != file_sha256(frozen_dir/"frozen.json"):
        raise ValueError("feature selection is not bound to this frozen fit")
    if selection["source_hashes"] != source_hashes():
        raise ValueError("feature-selection source changed")
    h, meta = load_capture(captures, manifest)
    rows = meta["rows"]
    if {r["split"] for r in rows} != {"evaluation"} or _identity(meta) != frozen["identity"]:
        raise ValueError("plan requires a separate evaluation capture with the frozen model/source identity")
    if {r["root_id"] for r in rows} & set(frozen["exposure_root_ids"]):
        raise ValueError("evaluation root was exposed during fitting or feature selection")
    for key in ("prompt_sha256", "token_ids_sha256"):
        exposed = frozen.get(f"exposure_{key}", [])
        observed = _observable_hashes(rows, key)
        if not exposed or not observed or set(exposed) & set(observed):
            raise ValueError(f"interventions require complete disjoint {key} guards")
    row_ids = [r["case_id"] for r in rows]
    if recipient_id not in row_ids or donor_id not in row_ids:
        raise ValueError("pair case IDs must occur in the evaluation capture")
    ri, di = row_ids.index(recipient_id), row_ids.index(donor_id)
    recipient, donor = rows[ri], rows[di]
    if recipient.get("evidence_stage") != 1 or donor.get("evidence_stage") != 2:
        raise ValueError("this preregistered panel requires an E1 recipient and E2 donor")
    if any(recipient.get(k) != donor.get(k) or recipient.get(k) is None for k in ("root_id", "presentation", "target_query")):
        raise ValueError("donor and recipient must share root, presentation and query")
    public = {r["case_id"]: r for r in read_public_rows(questions)}
    for row in (recipient, donor):
        item = public.get(row["case_id"])
        if item is None or sha256_bytes(item["model_input"].encode()) != row["prompt_sha256"]:
            raise ValueError("public prompt differs from captured bytes")
        if any(item.get(k) != row.get(k) for k in ("root_id", "split", "presentation", "evidence_stage", "target_query")):
            raise ValueError("public case metadata differs from capture")
    v = selection["visit_index"]
    if frozen["visits"][v]["address"] != selection["address"] or meta["visits"][v] != selection["address"]:
        raise ValueError("selected physical visit changed")
    if selection["address"]["hook"] != "layer_input":
        raise ValueError("native panel currently requires a layer_input hook")
    sae = TopKSAE.load(frozen_dir/f"sae_{v}.npz")
    clean, source = h[ri, v].astype(float), h[di, v].astype(float)
    with np.load(frozen_dir/f"basis_{v}.npz", allow_pickle=False) as basis:
        directions = {"sae_donor": sae_donor_delta(sae, clean, source, selection["feature_ids"]),
                      "pca_donor": projection_donor_delta(clean, source, basis["pca"]),
                      "random_projected_donor": projection_donor_delta(clean, source, basis["random"]),
                      "residual_transfer": (source-sae.reconstruct(source))-(clean-sae.reconstruct(clean))}
    noise = np.random.default_rng(noise_seed).normal(size=clean.shape)
    directions["isotropic_noise"] = noise / np.linalg.norm(noise) * np.linalg.norm(source-clean)
    deltas, dose = matched_deltas(directions, requested_l2, minimum_retained_fraction=minimum_retained_fraction)
    deltas["sham"] = np.zeros_like(clean)
    out.mkdir(parents=True, exist_ok=False)
    arrays = {f"delta_{name}": delta for name, delta in deltas.items()}
    arrays.update({f"raw_{name}": delta for name, delta in directions.items()})
    arrays.update(recipient_activation=clean, donor_activation=source)
    np.savez_compressed(out/"deltas.npz", **arrays)
    receipt = {"schema": "swl01/intervention-plan/v1", "native_execution": False,
               "intervention_kind": "activation_at_invocation", "evidence_scope": "final_prompt_token_full_head_effects",
               "frozen_sha256": file_sha256(frozen_dir/"frozen.json"), "selection_sha256": file_sha256(selection_file),
               "fit_capture_sha256": frozen["source_capture_sha256"], "evaluation_capture_sha256": file_sha256(captures),
               "evaluation_manifest_sha256": file_sha256(manifest), "public_questions_sha256": file_sha256(questions),
               "identity": frozen["identity"], "provenance_status": meta["provenance_status"],
               "address": selection["address"], "feature_ids": selection["feature_ids"],
               "recipient": recipient, "donor": donor, "public_recipient": public[recipient_id],
               "noise_seed": noise_seed, "dose": dose, "arms": list(deltas), "deltas_file": "deltas.npz",
               "deltas_sha256": file_sha256(out/"deltas.npz"), "source_hashes": source_hashes(),
               "task_action_scoring": "requires_a_separate_validated_answer_protocol"}
    receipt["plan_sha256"] = json_sha256(receipt)
    write_json(out/"plan.json", receipt)
    return receipt


def load_plan(path):
    path = Path(path)
    value = json.loads(path.read_text())
    digest = value.pop("plan_sha256", None)
    if value.get("schema") != "swl01/intervention-plan/v1" or digest != json_sha256(value):
        raise ValueError("intervention plan digest mismatch")
    value["plan_sha256"] = digest
    if value["source_hashes"] != source_hashes():
        raise ValueError("intervention source bytes changed")
    name = value["deltas_file"]
    if Path(name).name != name or file_sha256(path.parent/name) != value["deltas_sha256"]:
        raise ValueError("frozen physical deltas changed")
    with np.load(path.parent/name, allow_pickle=False) as f:
        arrays = {key: f[key] for key in f.files}
    for arm in value["arms"]:
        delta = arrays[f"delta_{arm}"]
        if delta.shape != arrays["recipient_activation"].shape or delta.ndim != 1 or not np.isfinite(delta).all():
            raise ValueError("invalid frozen physical edit")
        expected = 0. if arm == "sham" else value["dose"]["common_l2"]
        if not np.isclose(np.linalg.norm(delta), expected, rtol=1e-8, atol=1e-12):
            raise ValueError("frozen arm dose differs from the matched panel")
    return value, arrays


def _native_context(model_id, revision):
    if not importlib.metadata.version("nnsight").startswith("0.8."):
        raise RuntimeError("native execution requires the challenge nnsight 0.8 environment")
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    kw = {"revision": revision} if revision else {}
    return TransformersModel(model_id, **kw), AutoTokenizer.from_pretrained(model_id, **kw)


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def execute(plan_file, out, *, model_id, revision=None, dry_run=False,
            baseline_atol=1e-6, context_factory=None, runner=None):
    """Execute one frozen pair. Injectable callables exist for contract tests."""
    panel, arrays = load_plan(plan_file)
    if not np.isfinite(baseline_atol) or baseline_atol < 0:
        raise ValueError("baseline tolerance must be finite and nonnegative")
    if not panel["dose"]["eligible"]:
        raise ValueError("ineligible matched panel: insufficient common physical support")
    if model_id != panel["identity"]["model_id"] or revision != panel["identity"]["requested_revision"]:
        raise ValueError("execution model/revision differs from frozen capture")
    if panel["identity"]["source_sha256"] != source_hashes()["capture_ndif.py"]:
        raise ValueError("native adapter source differs from capture source")
    if panel["identity"]["checkpoint_sha256"] is not None:
        raise ValueError("remote execution cannot verify a local checkpoint digest; use the local adapter")
    if dry_run:
        return {"schema": "swl01/intervention-dry-run/v1", "native_execution": False,
                "plan_sha256": panel["plan_sha256"], "arms": panel["arms"], "status": "frozen_inputs_validated"}
    fixture = context_factory is not None or runner is not None
    model, tokenizer = (context_factory or _native_context)(model_id, revision)
    if tokenizer_fingerprint(tokenizer) != panel["identity"]["tokenizer_sha256"]:
        raise ValueError("execution tokenizer differs from captured tokenizer")
    observed = getattr(model.config, "_commit_hash", None)
    if observed != panel["identity"]["observed_config_revision"]:
        raise ValueError("observed model revision differs from capture")
    token_lists, metadata = tokenize_rows([panel["public_recipient"]], tokenizer)
    for key in ("prompt_sha256", "token_ids_sha256", "read_position"):
        if metadata[0][key] != panel["recipient"][key]:
            raise ValueError(f"execution recipient {key} differs from capture")
    address = panel["address"]
    if visit_address(model.config.text_config, address["visit"]) != (address["physical_layer"], address["pass"]):
        raise ValueError("deployed physical visit mapping differs from frozen plan")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    summary = {"schema": "swl01/intervention-run/v1", "complete": False, "native_execution": not fixture,
               "execution": "contract_fixture" if fixture else "native_ndif", "plan_sha256": panel["plan_sha256"],
               "plan_file_sha256": file_sha256(plan_file), "source_hashes": source_hashes(),
               "provenance_status": panel["provenance_status"], "recipient": panel["recipient"], "donor": panel["donor"],
               "address": address, "feature_ids": panel["feature_ids"], "dose": panel["dose"], "arms": [],
               "comparison_eligible": False, "task_action_scoring": panel["task_action_scoring"]}
    write_json(out/"run.json", summary)
    for arm in panel["arms"]:
        measurements = (runner or capture_paired_edit)(model, token_lists[0], physical_layer=address["physical_layer"],
                                                       invocation=address["pass"], delta=arrays[f"delta_{arm}"])
        stored = {}
        receipt = {"arm": arm}
        for key, val in measurements.items():
            if hasattr(val, "detach") or isinstance(val, (np.ndarray, np.generic)):
                arr = _numpy(val)
                if arr.ndim:
                    stored[key] = arr
                else:
                    receipt[key] = arr.item()
            else:
                receipt[key] = val
        for key in ("clean_full_probs", "sham_full_probs", "edited_full_probs"):
            p = stored.get(key)
            if p is None or p.shape != (model.config.text_config.vocab_size,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1., atol=1e-5):
                raise ValueError("native runner must preserve a full normalized vocabulary distribution")
        if any(stored[key].shape != arrays["recipient_activation"].shape or not np.isfinite(stored[key]).all()
               for key in ("activation_before", "activation_after")):
            raise ValueError("native activation width changed")
        baseline_difference = float(np.max(np.abs(stored["activation_before"].astype(float)-arrays["recipient_activation"])))
        delivered = float(np.linalg.norm(stored["activation_after"].astype(float)-stored["activation_before"].astype(float)))
        expected = 0. if arm == "sham" else panel["dose"]["common_l2"]
        receipt["delivered_l2"] = delivered
        receipt["matched_panel_dose_pass"] = abs(delivered-expected) <= .01*max(expected, 1e-12)
        receipt["full_distribution_sham_pass"] = float(np.max(np.abs(stored["clean_full_probs"]-stored["sham_full_probs"]))) <= 1e-6
        receipt["single_hook_pass"] = receipt.get("sham_hook_count") == 1 and receipt.get("edit_hook_count") == 1
        receipt["captured_baseline_max_abs"] = baseline_difference
        receipt["captured_baseline_pass"] = baseline_difference <= baseline_atol
        receipt["eligible"] = bool(receipt.get("eligible") and receipt["captured_baseline_pass"]
                                   and receipt["matched_panel_dose_pass"] and receipt["full_distribution_sham_pass"]
                                   and receipt["single_hook_pass"])
        stored["planned_delta"] = arrays[f"delta_{arm}"]
        np.savez_compressed(out/f"{arm}.npz", **stored)
        receipt.update(arrays_file=f"{arm}.npz", arrays_sha256=file_sha256(out/f"{arm}.npz"))
        summary["arms"].append(receipt)
        write_json(out/"run.json", summary)
    summary["complete"] = True
    summary["comparison_eligible"] = all(r["eligible"] for r in summary["arms"])
    write_json(out/"run.json", summary)
    return summary


def score_run(run_dir, out, targets=None):
    """Score observed head changes. Optional labels describe the oracle change."""
    run_dir, out = Path(run_dir), Path(out)
    run = json.loads((run_dir/"run.json").read_text())
    if run.get("schema") != "swl01/intervention-run/v1" or not run.get("complete"):
        raise ValueError("score only complete intervention receipts")
    scores = []
    for arm in run["arms"]:
        path = run_dir/arm["arrays_file"]
        if file_sha256(path) != arm["arrays_sha256"]:
            raise ValueError("intervention distribution bytes changed")
        with np.load(path, allow_pickle=False) as f:
            p, q = f["clean_full_probs"].astype(float), f["edited_full_probs"].astype(float)
            p, q = p/p.sum(), q/q.sum()
            kl = float(np.sum(p*np.log(np.maximum(p, 1e-300)/np.maximum(q, 1e-300))))
            scores.append({"arm": arm["arm"], "eligible": arm["eligible"],
                           "full_head_l1": float(np.abs(p-q).sum()), "kl_clean_to_edited": kl,
                           "clean_argmax_token_id": int(p.argmax()), "edited_argmax_token_id": int(q.argmax()),
                           "delivered_l2": arm["delivered_l2"]})
    result = {"schema": "swl01/intervention-effects/v1", "run_sha256": file_sha256(run_dir/"run.json"),
              "plan_sha256": run["plan_sha256"], "native_execution": run["native_execution"],
              "comparison_eligible": run["comparison_eligible"], "scores": scores,
              "outcome_scope": "first_response_token_full_vocabulary_distribution",
              "task_action_accuracy": None, "scientific_winner": None}
    if targets is not None:
        with np.load(targets, allow_pickle=False) as f:
            ids = f["case_ids"].astype(str).tolist()
            names = f["target_names"].astype(str).tolist()
            y = f["targets"]
        if len(ids) != len(set(ids)) or y.shape != (len(ids), len(names)) or not np.isfinite(y).all():
            raise ValueError("invalid evaluator target file")
        ri, di = ids.index(run["recipient"]["case_id"]), ids.index(run["donor"]["case_id"])
        result["oracle_reference"] = {"targets_sha256": file_sha256(targets), "target_names": names,
                                      "recipient": y[ri].tolist(), "donor": y[di].tolist(),
                                      "donor_minus_recipient": (y[di]-y[ri]).tolist(),
                                      "interpretation": "oracle reference only; these values do not score the next-token distribution"}
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    s = commands.add_parser("select")
    for flag in ("frozen", "captures", "manifest", "out"):
        s.add_argument(f"--{flag}", required=True)
    s.add_argument("--visit", type=int, required=True)
    s.add_argument("--targets")
    s.add_argument("--target-name")
    s.add_argument("--feature-ids")
    s.add_argument("--feature-count", type=int, default=1)
    p = commands.add_parser("plan")
    for flag in ("frozen", "selection", "captures", "manifest", "questions", "out", "recipient", "donor"):
        p.add_argument(f"--{flag}", required=True)
    p.add_argument("--requested-l2", type=float, required=True)
    p.add_argument("--minimum-retained-fraction", type=float, default=.5)
    p.add_argument("--noise-seed", type=int, default=0)
    e = commands.add_parser("execute")
    for flag in ("plan", "out", "model-id"):
        e.add_argument(f"--{flag}", required=True)
    e.add_argument("--revision")
    e.add_argument("--dry-run", action="store_true")
    q = commands.add_parser("score")
    q.add_argument("--run", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--targets")
    a = parser.parse_args()
    if a.phase == "select":
        ids = None if a.feature_ids is None else [int(x) for x in a.feature_ids.split(",")]
        value = select_features(a.frozen, a.captures, a.manifest, a.out, visit=a.visit,
                                targets=a.targets, target_name=a.target_name, feature_ids=ids, feature_count=a.feature_count)
    elif a.phase == "plan":
        value = plan(a.frozen, a.selection, a.captures, a.manifest, a.questions, a.out,
                     recipient_id=a.recipient, donor_id=a.donor, requested_l2=a.requested_l2,
                     minimum_retained_fraction=a.minimum_retained_fraction, noise_seed=a.noise_seed)
    elif a.phase == "execute":
        value = execute(a.plan, a.out, model_id=a.model_id, revision=a.revision, dry_run=a.dry_run)
    else:
        value = score_run(a.run, a.out, a.targets)
    print(json.dumps({"schema": value["schema"], "native_execution": value.get("native_execution", False), "out": a.out}))


if __name__ == "__main__":
    main()
