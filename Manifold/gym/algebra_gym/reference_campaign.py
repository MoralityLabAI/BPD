"""Evaluate frozen exact, fitted, and deliberately deficient references."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from .episodes import generate_episodes, generate_adversarial_episodes
from .groups import make_group
from .operators import (fit_bilinear, CoordinateOracle, ReverseOrderOracle,
                        ConstantIdentity, TrainLookup, evaluate_pairs, evaluate_episodes)
from .protocol import load_protocol, load_manifest
from .splits import make_split


def peak_rss_mib():
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss/(1024**2 if sys.platform == "darwin" else 1024)


def run_reference_campaign(destination):
    destination=Path(destination)
    protocol=load_protocol(destination)
    output=destination/"reference"
    if (output/"results.json").exists():
        raise FileExistsError("Reference confirmation already exists")
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    rows=[]
    main_models={}
    main_manifests={}
    for family,parameter in protocol["base_groups"]:
        group=make_group(family,parameter)
        for seed in protocol["coordinate_split_seeds"]:
            manifest=load_manifest(destination,family,parameter,seed)
            t=time.perf_counter()
            model=fit_bilinear(group,manifest)
            fit_seconds=time.perf_counter()-t
            model.save(output/f"{group.name}-{seed}.npz")
            episodes=generate_episodes(group,manifest,"confirm",
                tuple(protocol["sequence_lengths"]), protocol["sequence_examples_per_length"],
                protocol["sequence_seed"]+seed)
            row={"group":group.name,"family":family,"parameter":parameter,"split_seed":seed,
                 "fit_seconds":fit_seconds,"parameters":model.parameters,"fit":model.metadata,
                 "pairs":{p:evaluate_pairs(model,group,manifest[p]) for p in ("train","dev","confirm")},
                 "sequences":evaluate_episodes(model,group,episodes),
                 "manifest_sha256":manifest["sha256"]}
            rows.append(row)
            if seed == protocol["primary_split_seed"]:
                main_models[family]=model
                main_manifests[family]=manifest
            print(f"reference {group.name} split={seed} pair={row['pairs']['confirm']['accuracy']:.3f}",flush=True)
    controls=[]
    for family,parameter in protocol["base_groups"]:
        group=make_group(family,parameter)
        manifest=main_manifests[family]
        random_episodes=generate_episodes(group,manifest,"confirm",tuple(protocol["sequence_lengths"]),
            protocol["sequence_examples_per_length"],protocol["sequence_seed"])
        length_only=generate_episodes(group,manifest,"train",tuple(protocol["sequence_lengths"]),
            protocol["sequence_examples_per_length"],protocol["sequence_seed"]+1)
        adversarial=generate_adversarial_episodes(group,manifest,"confirm")
        coordinate_oracle=CoordinateOracle(group)
        oracle_all=evaluate_pairs(coordinate_oracle,group,list(range(group.order**2)))
        candidates={"coordinate_oracle":coordinate_oracle,"fitted_bilinear":main_models[family],
                    "constant_identity":ConstantIdentity(group),"train_lookup":TrainLookup(group,manifest),
                    "reverse_order":ReverseOrderOracle(group)}
        for arm,model in candidates.items():
            controls.append({"group":group.name,"arm":arm,
                "all_pairs":evaluate_pairs(model,group,list(range(group.order**2))),
                "confirmation_pairs":evaluate_pairs(model,group,manifest["confirm"]),
                "sequences":evaluate_episodes(model,group,random_episodes),
                "length_only":evaluate_episodes(model,group,length_only),
                "adversarial":evaluate_episodes(model,group,adversarial)})
        assert oracle_all["accuracy"] == 1.0
    transfers=[]
    for family,parameter in protocol["coordinate_transfer_groups"]:
        group=make_group(family,parameter)
        manifest=make_split(group,protocol["primary_split_seed"])
        model=main_models[family]
        episodes=generate_episodes(group,manifest,"confirm",tuple(protocol["sequence_lengths"]),
            protocol["sequence_examples_per_length"],protocol["sequence_seed"]+parameter)
        transfers.append({"group":group.name,"source_group":model.metadata["group"],
            "training_updates_on_target_group":0,
            "all_pairs":evaluate_pairs(model,group,list(range(group.order**2))),
            "sequences":evaluate_episodes(model,group,episodes),
            "manifest":manifest})
    wall=time.perf_counter()-started
    rss=peak_rss_mib()
    gates=protocol["gates"]
    longest=str(max(protocol["sequence_lengths"]))
    status={
        "all_training_features_full_rank":all(r["fit"]["rank"]==r["fit"]["feature_columns"] for r in rows),
        "all_learned_pair_gates":all(r["pairs"]["confirm"]["accuracy"]>=gates["bilinear_confirmation_pair_accuracy_min"] for r in rows),
        "all_learned_sequence_gates":all(r["sequences"]["by_length"][longest]["final_accuracy"]>=gates["bilinear_longest_final_accuracy_min"] and r["sequences"]["by_length"][longest]["trace_accuracy"]>=gates["bilinear_longest_trace_accuracy_min"] for r in rows),
        "all_coordinate_transfer_gates":all(r["all_pairs"]["accuracy"]>=gates["bilinear_transfer_pair_accuracy_min"] and r["sequences"]["by_length"][longest]["trace_accuracy"]>=gates["bilinear_longest_trace_accuracy_min"] for r in transfers),
        "all_exact_oracles":all(r["all_pairs"]["accuracy"]==1 and all(v["trace_accuracy"]==1 for name in ("sequences","length_only","adversarial") for v in r[name]["by_length"].values()) for r in controls if r["arm"]=="coordinate_oracle"),
        "all_learned_adversarial_gates":all(v["trace_accuracy"]>=gates["bilinear_adversarial_trace_accuracy_min"] for r in controls if r["arm"]=="fitted_bilinear" for v in r["adversarial"]["by_family"].values()),
        "noncommutative_wrong_order_detected":all(r["all_pairs"]["accuracy"]<=gates["wrong_order_D11_accuracy_max"] for r in controls if r["group"]=="D11" and r["arm"]=="reverse_order"),
        "zero_forbidden_targets_used_in_fitting":all(r["fit"]["development_targets_used"]==0 and r["fit"]["confirmation_targets_used"]==0 for r in rows),
        "rss_within_budget":rss<=gates["reference_peak_rss_mib_max"],
        "wall_within_budget":wall<=gates["reference_wall_seconds_max"],
    }
    result={"schema":"md02.reference-results.v1","protocol_sha256":protocol["sha256"],
        "status":"passed" if all(status.values()) else "failed","gates":status,
        "wall_seconds":wall,"peak_rss_mib":rss,"rows":rows,"controls":controls,"transfers":transfers,
        "runtime":{"python":sys.version,"numpy":np.__version__}}
    (output/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
