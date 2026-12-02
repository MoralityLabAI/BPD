"""Frozen token campaign: finish every fit before confirmation evaluation."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

from .episodes import generate_episodes, generate_adversarial_episodes
from .groups import make_group
from .operators import digest_json
from .protocol import load_protocol, load_manifest


def _fit_job(job):
    from .token_train import train_token
    destination,family,parameter,arm,seed,config,manifest=job
    group=make_group(family,parameter)
    out=Path(destination)/"tokens"/"fits"/group.name/arm/f"seed-{seed}"
    if (out/"fit.json").exists():
        raise FileExistsError(f"Fit already exists: {out}")
    row=train_token(group,manifest,arm,seed,config,out)
    row["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    return row


def train_campaign(destination, workers=4):
    destination=Path(destination).resolve()
    protocol=load_protocol(destination)
    index=destination/"tokens"/"fit_index.json"
    if index.exists():
        raise FileExistsError("Training index already exists")
    index.parent.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for family,parameter in protocol["base_groups"]:
        manifest=load_manifest(destination,family,parameter,protocol["primary_split_seed"])
        for seed in protocol["token_initialization_seeds"]:
            for arm in protocol["token_arms"]:
                jobs.append((str(destination),family,parameter,arm,seed,protocol["token_config"],manifest))
    rows=[]
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures=[executor.submit(_fit_job,job) for job in jobs]
        for future in as_completed(futures):
            row=future.result()
            row["checkpoint"]=str(Path(row["checkpoint"]).relative_to(destination))
            (destination/Path(row["checkpoint"]).parent/"fit.json").write_text(json.dumps(row,indent=2)+"\n")
            rows.append(row)
            print(f"fit {len(rows)}/{len(jobs)} {row['group']} {row['arm']} seed={row['seed']} dev={row['dev']['accuracy']:.3f}",flush=True)
    rows.sort(key=lambda r:(r["group"],r["arm"],r["seed"]))
    for family,parameter in protocol["base_groups"]:
        group=make_group(family,parameter)
        for seed in protocol["token_initialization_seeds"]:
            paired=[r for r in rows if r["group"]==group.name and r["seed"]==seed]
            if len({r["initial_state_sha256"] for r in paired})!=1 or len({r["batch_ids_sha256"] for r in paired})!=1:
                raise AssertionError("Paired initialization or batch order differs")
    result={"schema":"md02.token-fit-index.v1","protocol_sha256":protocol["sha256"],
            "status":"all_fits_frozen_before_confirmation","count":len(rows),
            "workers":workers,"wall_seconds":time.perf_counter()-started,"rows":rows}
    result["sha256"]=digest_json(result)
    index.write_text(json.dumps(result,indent=2)+"\n")
    return result


def preflight_campaign(destination, protocol, index):
    """Validate the complete fit grid and receipts before reading model scores."""
    from .token_train import load_token, _hash_array
    destination=Path(destination).resolve()
    if digest_json({k:v for k,v in index.items() if k!="sha256"})!=index.get("sha256"):
        raise ValueError("Fit index hash mismatch")
    expected={(family,parameter,arm,int(seed))
        for family,parameter in protocol["base_groups"]
        for arm in protocol["token_arms"] for seed in protocol["token_initialization_seeds"]}
    rows=index.get("rows",[])
    if index.get("count")!=len(expected) or len(rows)!=len(expected):
        raise ValueError("Incomplete frozen fit index")
    if index.get("protocol_sha256")!=protocol["sha256"] or index.get("status")!="all_fits_frozen_before_confirmation":
        raise ValueError("Mismatched or unfrozen fit index")
    actual=[(r["family"],r["parameter"],r["arm"],r["seed"]) for r in rows]
    if len(set(actual))!=len(actual) or set(actual)!=expected:
        raise ValueError("Fit grid contains duplicate, missing, or unexpected runs")
    resolved=[]
    for fit in rows:
        cfg=protocol["token_config"]
        if fit["config"]!=cfg or fit["evaluated_partitions"]!=["train","dev"] or fit["checkpoint_selection"]!="fixed_final_update":
            raise ValueError("Fit configuration or evaluation contract changed")
        if fit["history"][-1]["step"]!=cfg["steps"]:
            raise ValueError("Fit ended before the registered final step")
        group=make_group(fit["family"],fit["parameter"])
        if fit["group"]!=group.name:
            raise ValueError("Fit group name mismatch")
        manifest=load_manifest(destination,group.family,group.parameter,protocol["primary_split_seed"])
        ids=np.array(manifest["train"],dtype=np.int64)
        rng=np.random.default_rng(20000+int(fit["seed"]))
        batches=ids[rng.integers(0,len(ids),size=(cfg["steps"],cfg["batch"]))]
        counts=np.bincount(batches.ravel(),minlength=group.order**2)
        warm=math.ceil(cfg["steps"]*cfg["warm_fraction"])
        aux=batches[warm:].ravel() if fit["arm"]!="ce" else np.array([],dtype=np.int64)
        expected_receipts={
            "training_examples":int(batches.size),"batch_ids_sha256":_hash_array(batches),
            "train_pair_ids_sha256":_hash_array(ids),"train_unique_pair_ids":np.flatnonzero(counts).tolist(),
            "train_pair_counts":counts.tolist(),"auxiliary_pair_ids_sha256":_hash_array(aux),
            "auxiliary_unique_pair_ids":np.unique(aux).tolist(),
        }
        if any(fit.get(k)!=v for k,v in expected_receipts.items()):
            raise ValueError("Training receipt differs from registered train-only batches")
        path=(destination/fit["checkpoint"]).resolve()
        if not path.is_relative_to(destination):
            raise ValueError("Checkpoint path leaves the campaign directory")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=fit["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after the fit index was frozen")
        model,checkpoint=load_token(path)
        expected_metadata={"family":group.family,"parameter":group.parameter,"order":group.order,
            "dim":group.dim,"arm":fit["arm"],"seed":fit["seed"],"config":cfg,
            "manifest_sha256":manifest["sha256"]}
        if any(checkpoint.get(k)!=v for k,v in expected_metadata.items()):
            raise ValueError("Checkpoint metadata differs from its registered fit")
        if sum(p.numel() for p in model.parameters())!=fit["parameters"]:
            raise ValueError("Checkpoint parameter count mismatch")
        resolved.append((fit,path))
    for family,parameter in protocol["base_groups"]:
        for seed in protocol["token_initialization_seeds"]:
            paired=[r for r in rows if r["family"]==family and r["parameter"]==parameter and r["seed"]==seed]
            if len({r["initial_state_sha256"] for r in paired})!=1 or len({r["batch_ids_sha256"] for r in paired})!=1:
                raise ValueError("Matched arms used different initial weights or batches")
    return resolved


def evaluate_discrete_table(table, group, episodes):
    """Exact replay of a deterministic pair model's discrete feedback loop."""
    table=np.asarray(table)
    if table.shape!=(group.order,group.order) or not np.issubdtype(table.dtype,np.integer):
        raise ValueError("Expected an integer transition table")
    if np.any(table<0) or np.any(table>=group.order):
        raise ValueError("Prediction outside the group")
    rows=[]
    for episode in episodes:
        state=episode["initial"]
        trace=[state]
        for value in episode["operands"]:
            state=int(table[state,value])
            trace.append(state)
        correct=[a==b for a,b in zip(trace,episode["trace"])]
        rows.append({"id":episode["id"],"length":len(episode["operands"]),
                     "family_tag":episode.get("family_tag","random"),
                     "final_correct":bool(correct[-1]),"trace_correct":all(correct),
                     "first_failure_step":next((i for i,v in enumerate(correct) if not v),None),
                     "target":episode["target"],"prediction":state})
    by_length={}
    for length in sorted({r["length"] for r in rows}):
        chosen=[r for r in rows if r["length"]==length]
        by_length[str(length)]={"count":len(chosen),
            "final_accuracy":sum(r["final_correct"] for r in chosen)/len(chosen),
            "trace_accuracy":sum(r["trace_correct"] for r in chosen)/len(chosen),
            "first_failure_mean":float(np.mean([r["first_failure_step"] for r in chosen if r["first_failure_step"] is not None])) if any(r["first_failure_step"] is not None for r in chosen) else None}
    by_family={}
    for tag in sorted({r["family_tag"] for r in rows}):
        selected=[r for r in rows if r["family_tag"]==tag]
        by_family[tag]={"count":len(selected),
            "final_accuracy":sum(r["final_correct"] for r in selected)/len(selected),
            "trace_accuracy":sum(r["trace_correct"] for r in selected)/len(selected)}
    return {"count":len(rows),"by_length":by_length,"by_family":by_family,
            "first_errors":[r for r in rows if not r["final_correct"]][:5]}


def evaluate_campaign(destination):
    import torch
    from .token_train import load_token,evaluate_token,predict_pairs,rollout_token
    torch.set_num_threads(1)
    destination=Path(destination).resolve()
    protocol=load_protocol(destination)
    output=destination/"tokens"/"confirmation.json"
    if output.exists():
        raise FileExistsError("Token confirmation already exists")
    index=json.loads((destination/"tokens"/"fit_index.json").read_text())
    resolved=preflight_campaign(destination,protocol,index)
    expected=len(resolved)
    rows=[]
    started=time.perf_counter()
    for fit,checkpoint_path in resolved:
        group=make_group(fit["family"],fit["parameter"])
        manifest=load_manifest(destination,fit["family"],fit["parameter"],protocol["primary_split_seed"])
        model,checkpoint=load_token(checkpoint_path)
        if checkpoint["manifest_sha256"]!=manifest["sha256"]:
            raise ValueError("Checkpoint belongs to a different split")
        if not set(fit["train_unique_pair_ids"]).issubset(set(manifest["train"])) or not set(fit["auxiliary_unique_pair_ids"]).issubset(set(manifest["train"])):
            raise ValueError("Forbidden target participated in a fit")
        depth=fit["config"]["depth"]
        metrics=evaluate_token(model,group,manifest["confirm"],depth,include_predictions=True)
        ids=np.arange(group.order**2)
        pairs=np.column_stack((ids//group.order,ids%group.order))
        batched_table=np.array(predict_pairs(model,pairs,depth),dtype=np.int64).reshape(group.order,group.order)
        # Enumerate every cell with the same batch-one execution used during
        # direct free-running inference. Near-tied floating-point argmaxes can
        # otherwise depend on GEMM batch shape.
        table=np.array([predict_pairs(model,pairs[i:i+1],depth)[0]
                        for i in range(len(pairs))],dtype=np.int64).reshape(group.order,group.order)
        batch_disagreements=np.flatnonzero(table.ravel()!=batched_table.ravel())
        episodes=generate_episodes(group,manifest,"confirm",tuple(protocol["sequence_lengths"]),
            protocol["token_sequence_examples_per_length"],protocol["sequence_seed"])
        length_only=generate_episodes(group,manifest,"train",tuple(protocol["sequence_lengths"]),
            protocol["token_sequence_examples_per_length"],protocol["sequence_seed"]+1)
        adversarial=generate_adversarial_episodes(group,manifest,"confirm")
        probe=episodes[0]
        actual=rollout_token(model,probe["operands"],probe["initial"],depth)
        state=probe["initial"]
        replay=[state]
        for value in probe["operands"]:
            state=int(table[state,value]);replay.append(state)
        if replay!=actual["trace"]:
            raise AssertionError("Cached transition table differs from direct model recurrence")
        table_path=checkpoint_path.parent/"predicted_table.npy"
        np.save(table_path,table,allow_pickle=False)
        sequences=evaluate_discrete_table(table,group,episodes)
        longest=str(max(protocol["sequence_lengths"]))
        row={"group":group.name,"family":group.family,"parameter":group.parameter,
             "arm":fit["arm"],"seed":fit["seed"],"parameters":fit["parameters"],
             "train":fit["train"],"dev":fit["dev"],"confirm":metrics,"bank":fit["bank"],
             "sequences":sequences,"length_only":evaluate_discrete_table(table,group,length_only),
             "adversarial":evaluate_discrete_table(table,group,adversarial),
             "hidden_depth_sweep":{str(d):evaluate_token(model,group,manifest["confirm"],d) for d in protocol["hidden_depth_sweep"]},
             "rollout_kind":"discrete_symbol_feedback_with_exact_cached_transition_table",
             "rollout_equivalence_checked":True,
             "policy_table_batch_one_cells":int(group.order**2),
             "batch_shape_argmax_disagreements":int(len(batch_disagreements)),
             "first_batch_shape_disagreement_pair_ids":batch_disagreements[:10].tolist(),
             "fit_seconds":fit["fit_wall_seconds"],"training_examples":fit["training_examples"],
             "checkpoint_sha256":fit["checkpoint_sha256"],"table_sha256":hashlib.sha256(table_path.read_bytes()).hexdigest(),
             "forbidden_optimization_targets":0,
             "learner_pass":metrics["accuracy"]>=protocol["gates"]["token_learner_pair_accuracy_min"] and sequences["by_length"][longest]["final_accuracy"]>=protocol["gates"]["token_learner_longest_final_accuracy_min"]}
        rows.append(row)
        print(f"confirm {len(rows)}/{expected} {group.name} {row['arm']} seed={row['seed']} exact={metrics['accuracy']:.3f}",flush=True)
    result={"schema":"md02.token-confirmation.v1","protocol_sha256":protocol["sha256"],
            "fit_index_sha256":index["sha256"],"count":len(rows),"rows":rows,
            "wall_seconds":time.perf_counter()-started,"torch":torch.__version__,
            "trained_before_confirmation":True}
    output.write_text(json.dumps(result,indent=2)+"\n")
    return result
