"""Freeze and verify a finite, reviewable CPU campaign before confirmation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .groups import make_group
from .operators import digest_json
from .splits import make_split, validate_split

BASE_GROUPS = (("cyclic", 23), ("xor", 4), ("dihedral", 11))
TRANSFER_GROUPS = (("cyclic", 29), ("cyclic", 31), ("dihedral", 13))
SPLIT_SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)


def source_hashes():
    root = Path(__file__).parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("*.py"))}


def freeze_campaign(destination, token_config, token_arms, token_seeds=(0,1,2,3,4)):
    destination = Path(destination)
    if (destination / "protocol.json").exists():
        raise FileExistsError("Frozen protocol already exists; choose a new campaign directory")
    destination.mkdir(parents=True, exist_ok=True)
    manifest_dir = destination / "manifests"
    manifest_dir.mkdir(exist_ok=True)
    manifests = []
    for family, parameter in BASE_GROUPS:
        group = make_group(family, parameter)
        for seed in SPLIT_SEEDS:
            split = make_split(group, seed)
            path = manifest_dir / f"{group.name}-{seed}.json"
            path.write_text(json.dumps(split, indent=2)+"\n")
            manifests.append({"path":str(path.relative_to(destination)),"sha256":split["sha256"],
                              "group":group.name,"family":family,"parameter":parameter,"seed":seed})
    protocol = {
        "schema": "md02.campaign.v1",
        "client_date": "2026-12-03",
        "stage": "configuration_frozen_before_confirmation",
        "source_sha256": source_hashes(),
        "base_groups": [list(x) for x in BASE_GROUPS],
        "coordinate_transfer_groups": [list(x) for x in TRANSFER_GROUPS],
        "manifests": manifests,
        "primary_split_seed": SPLIT_SEEDS[0],
        "coordinate_split_seeds": list(SPLIT_SEEDS),
        "token_initialization_seeds": list(token_seeds),
        "token_arms":list(token_arms),
        "token_config": dict(token_config),
        "hidden_depth_sweep": [1,2,4,8],
        "sequence_lengths": [2,4,8,16,32],
        "sequence_examples_per_length": 64,
        "sequence_seed": 71203,
        "token_sequence_examples_per_length": 32,
        "checkpoint_selection": "fixed_final_update",
        "training_contract": "Only training pair targets enter any optimized loss. Development traces use train+dev cells. Confirmation begins after this file is frozen.",
        "coordinate_contract": "Canonical input coordinates supplied. Bilinear coefficients learned by least squares from train targets. Continuous recurrence; decode only for scoring.",
        "token_contract": "Learned symbol and geometric banks. Auxiliary arms receive canonical coordinate anchors for symbols in training triples. Main predictions use classifier head.",
        "gates": {
            "oracle_pair_accuracy": 1.0,
            "oracle_sequence_accuracy": 1.0,
            "bilinear_confirmation_pair_accuracy_min": .99,
            "bilinear_longest_final_accuracy_min": .95,
            "bilinear_longest_trace_accuracy_min": .95,
            "bilinear_transfer_pair_accuracy_min": .99,
            "bilinear_adversarial_trace_accuracy_min": 1.0,
            "wrong_order_D11_accuracy_max": .90,
            "all_forbidden_training_pair_accesses": 0,
            "reference_peak_rss_mib_max": 1536,
            "reference_wall_seconds_max": 180,
            "token_learner_pair_accuracy_min": .95,
            "token_learner_longest_final_accuracy_min": .90,
        },
        "interpretation": "Evaluator, bilinear reference, and token learners receive separate pass/fail statuses. Frozen thresholds remain unchanged after confirmation.",
    }
    protocol["sha256"] = digest_json(protocol)
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    return protocol


def load_protocol(destination, verify_source=True):
    destination = Path(destination)
    protocol = json.loads((destination/"protocol.json").read_text())
    payload = {k:v for k,v in protocol.items() if k != "sha256"}
    if digest_json(payload) != protocol.get("sha256"):
        raise ValueError("Protocol hash mismatch")
    if verify_source and protocol["source_sha256"] != source_hashes():
        raise ValueError("Source changed after freeze; create a new versioned campaign")
    for record in protocol["manifests"]:
        manifest = json.loads((destination/record["path"]).read_text())
        group = make_group(record["family"],record["parameter"])
        validate_split(group, manifest)
        if manifest["sha256"] != record["sha256"]:
            raise ValueError("A frozen manifest changed")
    return protocol


def load_manifest(destination, family, parameter, seed):
    group=make_group(family,parameter)
    manifest=json.loads((Path(destination)/"manifests"/f"{group.name}-{seed}.json").read_text())
    validate_split(group,manifest)
    return manifest
