"""Replay frozen Inkling query operators and residual readouts on two development cohorts."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import importlib.util
import json
import random
import sys
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.sparse.linalg import eigsh
import torch
from safetensors.numpy import load as load_bytes
from safetensors.torch import load_file

VISITS = (11, 12, 17, 23, 24, 29, 35, 36, 41)
READOUT_LAYERS = (11, 17)
SEEDS = (215, 216, 217, 218)
VOCAB = 200058
RANK = 8
TOL = 1e-7


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path):
    return json.loads(path.read_bytes())


def read_rows(data):
    return [json.loads(line) for line in data.splitlines()]


def write_rows(path, rows):
    path.write_bytes(b"".join(encoded(row) + b"\n" for row in rows))
    return {"rows": len(rows), "sha256": sha(path)}


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def new_cohort(native, old):
    trace_source = old / "outputs/SQUID/tools/lens_trace.py"
    trace = import_path("squid_lens_trace", trace_source)
    assert trace.VISITS == VISITS
    run_path = native / "squid-run.json"
    run = read(run_path)
    trace_path = native / "activations.lens"
    native_summary = read(native / "summary.json")
    assert sha(trace_path) == native_summary["squid"]["trace_sha256"]
    plan_path = native / "reader-plan.json"
    plan = read(plan_path)
    assert plan["status"] == "development_only"
    assert set(plan["root_prompts"]) == set(run["roots"])
    records, h, q, vectors = [], [], [], {}
    with trace_path.open("rb") as stream:
        assert stream.read(8) == trace.MAGIC
        for i, root in enumerate(run["roots"]):
            vectors_path = native / f"vectors_{root}.npz"
            vectors[root] = sha(vectors_path)
            with np.load(vectors_path) as bank:
                ids = bank["input_ids"].tolist()
            receipt = trace.read_record(stream, ids)
            assert receipt["sequence"] == i + 1
            end = stream.tell()
            stream.seek(receipt["payload_offset"])
            hi, qi = [], []
            for _ in VISITS:
                hi.append(np.frombuffer(stream.read(2304 * 4), "<f4"))
                qi.append(np.frombuffer(stream.read(2304 * 2), "<f2"))
            stream.seek(end)
            h.append(hi)
            q.append(qi)
            records.append(dict(root=root, family=root, native_token=receipt["token"],
                                native_logprob=receipt["logprob"], label_ids=[receipt["token"]],
                                prompt_ids_sha256=receipt["prompt_ids_sha256"],
                                prompt_sha256=digest(plan["root_prompts"][root].encode()),
                                capture_sha256=receipt["payload_sha256"]))
        assert stream.read(1) == b""
    assert len(records) == 8
    return records, torch.tensor(np.array(h)), torch.tensor(np.array(q)).float(), {
        "trace_sha256": sha(trace_path), "trace_reader_sha256": sha(trace_source),
        "run_sha256": sha(run_path), "plan_sha256": sha(plan_path),
        "vectors_sha256s": vectors, "model_sha256": run["model_sha256_prior"],
        "binary_sha256": run["binary_sha256"], "token_file_sha256_reported": run["tokens_sha256"],
        "endpoint": "rank of the captured native final greedy token; descriptive fidelity only",
    }


def prior_cohort(bpd, fit, tokenizer, native_sha):
    capture = bpd / "local_capture/evidence"
    manifest_path = capture / "capture.json"
    manifest = read(manifest_path)
    archive_path = capture / "development.zip"
    archive_hash = sha(archive_path)
    assert archive_hash == manifest["archives"]["development"]["sha256"]
    assert manifest["source"]["identity"]["native_sha256"] == native_sha
    assert manifest["source"]["identity"]["tokenizer_sha256"] == sha(tokenizer)
    assert tuple(manifest["visits"]) == VISITS

    ladder = bpd / "lens_ladder/evidence"
    prior_path = ladder / "development-ranks.jsonl"
    receipt_path = ladder / "development-receipt.json"
    receipt = read(receipt_path)
    assert receipt["split"] == "development" and receipt["ranks_sha256"] == sha(prior_path)
    assert receipt["freeze_sha256"] == sha(ladder / "fit/freeze.json")
    prior_rows = read_rows(prior_path.read_bytes())
    allowed = {row["root"] for row in prior_rows}
    assert len(allowed) == receipt["roots"] == 92

    # Recover the registered labels using only the published development generator
    # seeds. Never open the mixed split root file or excluded tensors.
    generator_path = bpd / "corpus.py"
    corpus = import_path("bpd_corpus", generator_path)
    worlds = {}
    for i in range(manifest["archives"]["development"]["roots"]):
        family = corpus.FAMILIES[(512 + 128 + i) % len(corpus.FAMILIES)]
        seed = int(digest(f"INK-BPD-LENS-01/development/{i}".encode())[:16], 16)
        world, prompt, target, _, _ = corpus.task(family, random.Random(seed))
        root = digest(encoded([family, world]))
        prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                  "<|message_user|><|content_text|>" + prompt + " Answer with the integer only."
                  "<|end_message|><|message_model|>")
        worlds[root] = (family, digest(prompt.encode()), target)
    assert len(worlds) == 128

    labels = fit.numeric_tokens(tokenizer)
    records, h, q = [], [], []
    with zipfile.ZipFile(archive_path) as archive:
        index_bytes = archive.read("index.jsonl")
        index = read_rows(index_bytes)
        assert len(index) == 128 and all(row["split"] == "development" for row in index)
        assert {row["root_id"] for row in index} == set(worlds)
        for row in index:
            root = row["root_id"]
            if root not in allowed:
                continue
            family, prompt_hash, target = worlds[root]
            assert family == row["family"] and prompt_hash == row["prompt_hash"]
            tensor_bytes = archive.read(row["tensor"])
            assert digest(tensor_bytes) == row["tensor_sha256"]
            vals = load_bytes(tensor_bytes)
            h.append(vals["hidden"])
            q.append(vals["query"])
            records.append(dict(root=root, family=family, native_token=row["completion_token_ids"][0],
                                verified_intermediate=target,
                                label_ids=[i for i in labels.get(str(target), []) if i < VOCAB],
                                prompt_sha256=prompt_hash, capture_sha256=row["raw_payload_sha256"],
                                capture_tensor_sha256=row["tensor_sha256"]))
    assert {row["root"] for row in records} == allowed
    freeze = read(ladder / "fit/freeze.json")
    assert freeze["excluded_root_count"] == 86 and allowed.isdisjoint(freeze["trained_roots"])
    return records, torch.tensor(np.array(h)), torch.tensor(np.array(q)).float(), {
        "archive_sha256": archive_hash, "capture_manifest_sha256": sha(manifest_path),
        "index_sha256": digest(index_bytes), "allowlist_sha256": digest(encoded(sorted(allowed))),
        "development_roots": 128, "omitted_archive_roots": 36, "protocol_exclusions_across_splits": 86,
        "prior_ranks_sha256": sha(prior_path), "prior_receipt_sha256": sha(receipt_path),
        "corpus_generator_sha256": sha(generator_path), "tokenizer_sha256": sha(tokenizer),
        "model_sha256": native_sha,
        "endpoint": "rank of the best token decoding to the verified intermediate integer; unrepresentable is a miss",
    }


def describe_file(path, receipt_path, expected_sha, old):
    actual = sha(path)
    assert actual == expected_sha, (path, actual, expected_sha)
    return {"path_in_old_workspace": path.relative_to(old).as_posix(),
            "sha256": actual, "receipt_sha256": sha(receipt_path)}


def query_operators(native_tensor, bpd, old, native_sha, sources, eligibility):
    layers = {layer: {} for layer in (11, 12, 17)}
    fitted = bpd / "native_optimizer/evidence"
    for name, subdir, sites in (("native_optimizer_cpu", ".", (11, 17)),
                                ("native_optimizer_cuda", "cuda", (11, 17)),
                                ("native_optimizer_cuda_layer12", "cuda-layer12", (12,))):
        path = fitted / subdir / "fit.safetensors"
        receipt_path = path.with_suffix(".json")
        info = read(receipt_path)
        assert info["identity"]["checkpoint_sha256"] == native_sha
        sources[name] = describe_file(path, receipt_path, info["fit_sha256"], old)
        state = load_file(path, device="cpu")
        for layer in sites:
            prefix = f"model.layers.{layer}.self_attn.q_proj.linear."
            v, u = (state[prefix + k].float() for k in ("V", "U"))
            assert v.shape == (2304, 8) and u.shape == (8, 3072)
            assert torch.linalg.matrix_rank(v) == torch.linalg.matrix_rank(u) == RANK
            layers[layer][name] = (v, u)
        eligibility[name] = {"query_layers": list(sites), "nominal_rank": RANK,
                             "token": "V/U are query coordinates, with no vocabulary decoder"}
    site = bpd / "site17/evidence"
    site_receipt = site / "freeze.json"
    info = read(site_receipt)
    path = site / "factors/fitted-factors.safetensors"
    sources["site17_float_factors"] = describe_file(path, site_receipt, info["factors_sha256"], old)
    assert info["rank"] == RANK
    state = load_file(path, device="cpu")
    v, u = state["input_rows"].float().T, state["output_basis"].float().T
    assert torch.linalg.matrix_rank(v) == torch.linalg.matrix_rank(u) == RANK
    layers[17]["site17_float_factors"] = (v, u)
    path = site / "factors/site17-learned.safetensors"
    site_live = site / "squid-live.json"
    overlay_sha = "337f5307b9c700c7e412664f825a128e35b6705c51119075ab291b5e1687824a"
    sources["site17_bf16_overlay"] = describe_file(path, site_live, overlay_sha, old)
    overlay = load_file(path, device="cpu")["model.llm.layers.17.attn.wq_du.weight"].T.contiguous()
    exported = (state["output_basis"] @ state["input_rows"]).bfloat16().T
    assert torch.equal(exported, overlay)
    assert digest(overlay.T.contiguous().view(torch.uint8).numpy().tobytes()) == info["effective_weight_sha256"]
    eligibility["site17_float_factors"] = {"query_layers": [17], "nominal_rank": RANK,
                                          "token": "query coordinates only"}
    eligibility["site17_bf16_overlay"] = {"query_layers": [17], "comparison_only": True,
                                         "related_to": "site17_float_factors",
                                         "reason": "same operator rounded to BF16; rounding need not preserve exact rank"}

    result, svd_diagnostics = {}, {}
    for layer, factors in layers.items():
        print("Assembling query comparators at layer", layer, flush=True)
        w = native_tensor(f"model.llm.layers.{layer}.attn.wq_du.weight").float().T
        assert w.shape == (2304, 3072)
        gram = w.double() @ w.double().T
        start = np.random.default_rng(7124 + layer).normal(size=2304)
        vals, vectors = eigsh(gram.numpy(), k=RANK + 1, which="LA", v0=start, tol=1e-11)
        assert np.all(np.diff(vals) >= 0)
        basis = torch.from_numpy(vectors[:, 1:].copy())
        eig = torch.from_numpy(vals[1:].copy())
        svd_diagnostics[layer] = {"sigma8": float(eig[0].sqrt()), "sigma9": float(vals[0] ** 0.5),
                                  "max_eigen_residual": float((gram @ basis - basis * eig).norm(dim=0).max())}
        assert svd_diagnostics[layer]["max_eigen_residual"] < 1e-7
        svd = basis.float()
        arms = {"svd8": (svd, svd.T @ w)}
        for seed in SEEDS:
            rng = torch.Generator(device="cpu").manual_seed(seed + 100 * layer)
            plane = torch.linalg.qr(torch.randn((2304, RANK), generator=rng)).Q
            arms[f"random_native_{seed}"] = (plane, plane.T @ w)
        for name, (v, u) in factors.items():
            arms[name] = (v, u)
            basis, upper = torch.linalg.qr(v)
            arms[name + "/native_in_subspace"] = (basis, basis.T @ w)
            for seed in SEEDS:
                random_plane = arms[f"random_native_{seed}"][0]
                arms[f"{name}/random_map_{seed}"] = (random_plane, upper @ u)
        primary = {"svd8": arms["svd8"], **factors}
        matrices = {name: v.double() @ u.double() for name, (v, u) in primary.items()}
        if layer == 17:
            matrices["site17_bf16_overlay"] = overlay.double()
        svd_diagnostics[layer]["operator_differences"] = {
            a + " vs " + b: float((matrices[a] - matrices[b]).norm() / matrices[b].norm())
            for a, b in combinations(matrices, 2)
        }
        result[layer] = (w, arms, overlay.float() if layer == 17 else None)
    return result, svd_diagnostics


def query_rows(records, inputs, operators):
    rows = []
    for index, visit in enumerate(VISITS):
        layer = 6 + (visit - 6) % 12
        x = inputs[:, index]
        w, arms, overlay = operators[layer]
        native = x @ w
        estimates = {"native_full": (native, None)}
        for name, (v, u) in arms.items():
            basis = torch.linalg.qr(v).Q
            coordinates = x @ basis
            norms = coordinates.norm(dim=-1)
            projected = coordinates @ basis.T
            assert (norms > 0).all()
            estimates[name] = ((x @ v) @ u, ((norms / x.norm(dim=-1)).square(),
                                             ((projected / norms[:, None]) @ w).norm(dim=-1)))
        if overlay is not None:
            estimates["site17_bf16_overlay"] = (x @ overlay, None)
        for i, r in enumerate(records):
            measured = {}
            for name, (predicted, diagnostics) in estimates.items():
                truth = native[i]
                pred = predicted[i]
                arm = {"relative_l2": float((pred - truth).norm() / truth.norm()),
                       "cosine": float(torch.nn.functional.cosine_similarity(pred, truth, dim=0))}
                if diagnostics is not None:
                    fraction, delta = diagnostics
                    arm.update(input_energy_fraction=float(fraction[i]), unit_source_native_query_delta=float(delta[i]))
                measured[name] = arm
            rows.append(dict(root=r["root"], family=r["family"], capture_sha256=r["capture_sha256"],
                             layer=layer, visit=visit, pass_no=1 + (visit - 6) // 12,
                             native_query_l2=float(native[i].norm()), arms=measured))
    return rows


def translated(state, x, j, fit):
    zero = torch.zeros(len(x), dtype=torch.long)
    yield "ladder/native_L0", x
    yield "ladder/prior", x + state["prior.b"][j]
    yield "ladder/L2", x + fit.predict(state, f"L2.{j}", x, zero)
    yield "ladder/L3", x + fit.predict(state, "L3", x, zero + j)
    for name in ("bpd", "svd", "random"):
        f = fit.predict(state, name + ".bridge", x, zero)
        offset = f - state[f"{name}.square_center.{j}"]
        yield f"ladder/{name}.L4", x + fit.predict(state, f"{name}.L4", f, zero)
        yield f"ladder/{name}.L5", x + fit.predict(state, f"{name}.L5.{j}", f, zero)
        yield f"ladder/{name}.L6", x + fit.predict(state, f"{name}.L6.{j}", torch.cat((f, offset.square()), 1), zero)
        if name == "bpd":
            yield "ladder/permuted.L5", x + fit.predict(state, f"permuted.L5.{j}", f, zero)


def readout_rows(cohorts, native_tensor, bpd, fit, old, native_sha, tokenizer, sources, eligibility):
    ladder = bpd / "lens_ladder/evidence/fit"
    acq = bpd / "acquisition/evidence/fit"
    ladder_meta, acq_meta = (read(p / "freeze.json") for p in (ladder, acq))
    for meta in (ladder_meta, acq_meta):
        assert meta["native_sha256"] == native_sha and meta["tokenizer_sha256"] == sha(tokenizer)
    allowlist = {r["root"] for r in cohorts["historical_development"][0]}
    assert allowlist.isdisjoint(ladder_meta["trained_roots"])
    acquisition = {}
    for file, h in acq_meta["files"].items():
        path = acq / file
        name = "acquisition/" + path.stem
        assert allowlist.isdisjoint(acq_meta["samples"][path.stem]), name
        sources[name] = describe_file(path, acq / "freeze.json", h, old)
        acquisition[name] = load_file(path, device="cpu")
        eligibility[name] = {"token_layers": list(READOUT_LAYERS), "fit_members": len(acq_meta["samples"][path.stem]),
                             "capacity": "visit-specific rank-bounded affine correction; acquisition arms share family and recipe"}

    head = native_tensor("model.llm.unembed.weight")[:VOCAB]
    norm = native_tensor("model.llm.norm.weight").float()
    assert tuple(head.shape) == (VOCAB, 2304) and head.dtype == torch.bfloat16
    all_rows = {cohort: [] for cohort in cohorts}
    for layer in READOUT_LAYERS:
        path = ladder / f"layer{layer}.safetensors"
        sources[f"ladder/layer{layer}"] = describe_file(path, ladder / "freeze.json", ladder_meta["files"][path.name], old)
        state = load_file(path, device="cpu")
        for pass_index in range(3):
            visit = layer + 12 * pass_index
            for cohort, (records, hidden, _, _) in cohorts.items():
                x = hidden[:, VISITS.index(visit)]
                arms = dict(translated(state, x, pass_index, fit))
                for name, model in acquisition.items():
                    xm, ym, basis, dual = (model[f"{visit}.{key}"] for key in ("xm", "ym", "basis", "dual"))
                    assert basis.shape == dual.shape and basis.shape[1] == x.shape[1]
                    arms[name] = x + ((x - xm) @ basis.T) @ dual + ym
                    eligibility[name].setdefault("factor_rows_by_visit", {})[visit] = basis.shape[0]
                measured = [{} for _ in records]
                for name, transformed in arms.items():
                    for start in range(0, len(records), 32):
                        z = transformed[start:start + 32].bfloat16().float()
                        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
                        z = (norm * z).bfloat16()
                        logits = torch.nn.functional.linear(z, head).float()
                        assert torch.isfinite(logits).all()
                        for i, row in enumerate(logits, start):
                            target = records[i]["label_ids"]
                            rank, tie = None, None
                            if target:
                                threshold = row[target].max()
                                rank = 1 + int((row > threshold).sum())
                                tie = int((row == threshold).sum())
                            measured[i][name] = {"rank": rank, "at_target_score_ties": tie,
                                                 "top1_token": int(row.argmax()),
                                                 "top1_is_target": int(row.argmax()) in target}
                for i, r in enumerate(records):
                    all_rows[cohort].append(dict(root=r["root"], family=r["family"], capture_sha256=r["capture_sha256"],
                                                 layer=layer, visit=visit, pass_no=pass_index + 1, arms=measured[i]))
                print("token-scored", cohort, visit, len(arms), flush=True)
    return all_rows


def mean_by_root(rows, value):
    groups = defaultdict(list)
    for row in rows:
        groups[row["root"]].append(value(row))
    return {root: mean(vals) for root, vals in groups.items()}


def close_sign(value, tolerance):
    return 1 if value > tolerance else -1 if value < -tolerance else 0


def query_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["layer"]].append(row)
    result = {}
    for layer, group in groups.items():
        assert all(set(r["arms"]) == set(group[0]["arms"]) for r in group)
        per_root = {arm: mean_by_root(group, lambda r: r["arms"][arm]["relative_l2"])
                    for arm in group[0]["arms"]}
        arms = {arm: {"mean_relative_l2": mean(values.values()), "roots": len(values),
                      "mean_cosine": mean(r["arms"][arm]["cosine"] for r in group)}
                for arm, values in per_root.items()}
        pairs = {}
        for a, b in combinations(sorted(per_root), 2):
            deltas = [per_root[b][r] - per_root[a][r] for r in per_root[a]]
            signs = Counter(close_sign(d, TOL) for d in deltas)
            pairs[a + " vs " + b] = {"mean_l2_advantage_first": mean(deltas),
                                      "root_wins_first": signs[1], "root_losses_first": signs[-1],
                                      "root_ties": signs[0]}
        result[layer] = {"arms": arms, "pairs": pairs}
    return result


def token_stats(rows):
    assert all(set(r["arms"]) == set(rows[0]["arms"]) for r in rows)
    families = {r["root"]: r["family"] for r in rows}
    counts = Counter(families.values())
    per_root, arms, pairs = {}, {}, {}
    for arm in rows[0]["arms"]:
        by_root = mean_by_root(rows, lambda r: 1 / r["arms"][arm]["rank"] if r["arms"][arm]["rank"] else 0)
        per_root[arm] = by_root
        hit_rows = [r for r in rows if (r["arms"][arm]["rank"] or VOCAB + 1) <= 10]
        arms[arm] = {"family_macro_mrr": sum(value / counts[families[root]] for root, value in by_root.items()) / len(counts),
                     "root_macro_mrr": mean(by_root.values()),
                     "top10_rows": len(hit_rows), "top10_roots": len({r["root"] for r in hit_rows}),
                     "target_top1_rows": sum(r["arms"][arm]["top1_is_target"] for r in rows),
                     "best_rank1_rows_including_ties": sum(r["arms"][arm]["rank"] == 1 for r in rows)}
    for a, b in combinations(sorted(per_root), 2):
        deltas = {root: per_root[a][root] - per_root[b][root] for root in families}
        signs = Counter(close_sign(d, 1e-14) for d in deltas.values())
        pairs[a + " vs " + b] = {
            "family_macro_mrr_delta": sum(value / counts[families[root]] for root, value in deltas.items()) / len(counts),
            "root_wins_first": signs[1], "root_losses_first": signs[-1], "root_ties": signs[0]}
    return {"roots_per_family": counts, "arms": arms, "pairs": pairs}


def ladder_parity(bpd, measured):
    prior = bpd / "lens_ladder/evidence/development-ranks.jsonl"
    expected = {(r["root"], r["visit"], "ladder/" + r["arm"].replace("L0", "native_L0")): r["rank"]
                for r in read_rows(prior.read_bytes()) if r["arm"] != "L1"}
    replayed = {(r["root"], r["visit"], arm): values["rank"] for r in measured
                for arm, values in r["arms"].items() if arm.startswith("ladder/")}
    assert set(expected) == set(replayed)
    changed = [key for key, rank in replayed.items() if rank != expected[key]]
    both_ranked = [key for key in changed if expected[key] is not None and replayed[key] is not None]
    return {"rows_compared": len(expected), "exact_rank_matches": len(expected) - len(changed),
            "maximum_absolute_rank_difference": max((abs(replayed[key] - expected[key]) for key in both_ranked), default=0),
            "rank_differences_by_arm": Counter(key[-1] for key in changed),
            "top10_status_changes": sum(((replayed[key] or VOCAB + 1) <= 10) !=
                                        ((expected[key] or VOCAB + 1) <= 10) for key in changed)}


@torch.inference_mode()
def run(args):
    old = args.old.resolve()
    native = args.sprint.resolve() / "outputs/native"
    out = args.sprint.resolve() / "outputs/tournament/ram"
    out.mkdir(parents=True, exist_ok=True)
    bpd = old / "outputs/BPD/mechinterp/bpd/experiments/inkling_loop_lens"
    fit_source = bpd / "lens_ladder/fit.py"
    fit = import_path("bpd_ladder_fit", fit_source)
    print("Hashing native BF16/NVFP4 shard", flush=True)
    native_sha = sha(args.shard)
    assert native_sha == read(native / "summary.json")["native_packed_shard_sha256"]
    print("Verified native shard; loading development captures", flush=True)
    sources, eligibility = {}, {
        "ladder": {"token_layers": [11, 17], "physical_layer12": "no saved readout",
                   "arms": "native head, fixed prior, full affine L2/L3, matched eight-feature BPD/SVD/random L4-L6, label-permuted L5"},
        "L1": {"status": "excluded", "reason": "requires singleton model coda execution; no fitted readout artifact"},
        "native_optimizer_ci": {"status": "excluded", "reason": "predicts component importance under separate fit coordinates; no token decoding"},
        "query_source_dose": {"valid_for": "factorized input planes only", "source_l2": 1},
    }
    cohorts = {
        "current_native_dev": new_cohort(native, old),
        "historical_development": prior_cohort(bpd, fit, args.tokenizer, native_sha),
    }
    print("Verified both development cohorts", flush=True)
    summary = {"device": "CPU", "torch": str(torch.__version__), "threads": torch.get_num_threads(),
               "scorer_sha256": sha(Path(__file__)), "ladder_formula_source_sha256": sha(fit_source),
               "native_shard_sha256": native_sha, "sources": sources, "eligibility": eligibility,
               "random_orientation_base_seeds": SEEDS, "query_root_mean_tie_tolerance": TOL,
               "token_root_mean_tie_tolerance": 1e-14, "cohorts": {}}
    def native_tensor(name):
        return fit.native_tensor(args.shard, name)

    operators, summary["svd"] = query_operators(native_tensor, bpd, old, native_sha, sources, eligibility)
    for cohort, (records, hidden, q, provenance) in cohorts.items():
        assert hidden.shape == q.shape == (len(records), 9, 2304)
        assert native_sha == provenance["model_sha256"]
        stem = cohort.replace("_", "-")
        qrows = query_rows(records, q, operators)
        assert len(qrows) == len(records) * len(VISITS)
        summary["cohorts"][cohort] = {**provenance, "roots": len(records),
                                    "token_unrepresentable_roots": sum(not r["label_ids"] for r in records),
                                    "cohort_file": write_rows(out / f"{stem}-roots.jsonl", records),
                                    "query_file": write_rows(out / f"{stem}-query.jsonl", qrows),
                                    "query_summary": query_stats(qrows)}
        print("query-scored", cohort, len(qrows), flush=True)
    token_rows = readout_rows(cohorts, native_tensor, bpd, fit, old, native_sha, args.tokenizer, sources, eligibility)
    for cohort, rows in token_rows.items():
        stem = cohort.replace("_", "-")
        assert len(rows) == len(cohorts[cohort][0]) * 6
        summary["cohorts"][cohort].update(token_file=write_rows(out / f"{stem}-token.jsonl", rows),
                                          token_summary=token_stats(rows))
    summary["cohorts"]["historical_development"]["prior_cuda_rank_parity"] = ladder_parity(
        bpd, token_rows["historical_development"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sprint", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--shard", type=Path, default=Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors"))
    parser.add_argument("--tokenizer", type=Path, default=Path.home() / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/tokenizer.json")
    torch.set_num_threads(4)
    run(parser.parse_args())
