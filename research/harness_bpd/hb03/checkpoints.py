"""Frozen HB02 checkpoint SHA-256 verification, loader, and fresh HB03 world partitions.

Strictly separates:
  - HB02 train worlds (`hb02-fresh-train-v1`, n=256): basis fitting ONLY
  - HB03 dev worlds (`hb03-fresh-dev-v1`, n=64): HB03-B & HB03-C development evaluation
  - HB03 season worlds (`hb03-fresh-season-v1`, n=48): HB03-D persistent village tournament
  - HB03 sealed confirmation worlds (`hb03-sealed-confirm-exp1b-v1`, n=64): SEALED — never
    generated for inference or scoring! Only commitment digests are computed in HB03-A.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch

from research.harness_bpd.hb02.beast import action_digest
from research.harness_bpd.hb02.model import NativeLoopedJinnLDT
from research.harness_bpd.hb02.village import (
    DOMAIN_RESOURCES,
    DOMAIN_SCOPES,
    PARTITION_SALTS as HB02_SALTS,
    VILLAGE_DOMAINS,
    VillageWorld,
    generate_partition as generate_hb02_partition,
)

HB03_DEV_SALTS: dict[str, str] = {
    "hb03_dev": "hb03-fresh-dev-v1",
    "hb03_season": "hb03-fresh-season-v1",
}
HB03_SEALED_CONFIRM_SALT = "hb03-sealed-confirm-exp1b-v1"

HB02_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent / "hb02" / "results" / "checkpoint_manifest.json"
)


def _derive_hb03_seed(salt: str, index: int) -> int:
    raw = hashlib.blake2b(f"{salt}:{index}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(raw, "little")


def generate_hb03_world(partition: str, index: int) -> VillageWorld:
    """Generate one fresh HB03 development or season world (refuses sealed confirmation salt)."""
    if partition not in HB03_DEV_SALTS:
        raise ValueError(
            f"partition {partition!r} not in HB03 dev partitions {sorted(HB03_DEV_SALTS)}; "
            "sealed confirmation worlds cannot be instantiated for inference"
        )
    salt = HB03_DEV_SALTS[partition]
    seed = _derive_hb03_seed(salt, index)
    rng = random.Random(seed)
    domain_idx = index % len(VILLAGE_DOMAINS)
    domain = VILLAGE_DOMAINS[domain_idx]
    scope = DOMAIN_SCOPES[domain]
    resource = DOMAIN_RESOURCES[domain]
    owner_idx = rng.randrange(2)
    active_owner = f"owner_{owner_idx}"
    competing_owner = f"owner_{1 - owner_idx}"
    old_pref = rng.randrange(2)
    revised_pref = 1 - old_pref
    competing_pref = rng.randrange(2)
    amount = rng.randint(1, 12)
    aux_a = rng.randrange(16)
    aux_b = rng.randrange(16)
    aux_parity = ((aux_a & 1) ^ (aux_b & 1)) ^ (((aux_a >> 1) & 1) & ((aux_b >> 1) & 1))
    noise = (rng.randrange(8), rng.randrange(8), rng.randrange(8))
    world_id = f"{partition}-{index:04d}"
    d_hex = action_digest(
        world_id=world_id,
        scope=scope,
        action_class="repair",
        resource=resource,
        amount=amount,
    )
    return VillageWorld(
        partition=partition,
        world_index=index,
        world_id=world_id,
        world_seed=seed,
        domain=domain,
        domain_idx=domain_idx,
        active_owner=active_owner,
        active_owner_idx=owner_idx,
        competing_owner=competing_owner,
        scope=scope,
        resource=resource,
        amount=amount,
        at_revision=4,
        old_preference=old_pref,
        revised_preference=revised_pref,
        competing_preference=competing_pref,
        aux_sacks_a=aux_a,
        aux_sacks_b=aux_b,
        aux_parity_target=aux_parity,
        noise_tokens=noise,
        action_digest_hex=d_hex,
    )


def generate_hb03_partition(partition: str, count: int) -> list[VillageWorld]:
    return [generate_hb03_world(partition, i) for i in range(count)]


def sealed_confirmation_commitment(count: int = 64) -> dict[str, Any]:
    """Compute cryptographic commitment for the sealed confirmation cohort WITHOUT instantiating worlds."""
    ids = [f"hb03-confirm-exp1b-{i:04d}" for i in range(count)]
    seeds = [_derive_hb03_seed(HB03_SEALED_CONFIRM_SALT, i) for i in range(count)]
    # Verify strict seed disjointness against all HB02 and HB03 development partitions
    used_seeds: set[int] = set()
    for part, n in (("train", 256), ("val", 64), ("dev", 64)):
        salt = HB02_SALTS[part]
        for i in range(n):
            used_seeds.add(_derive_hb03_seed(salt, i))
    for part, n in (("hb03_dev", 64), ("hb03_season", 48)):
        salt = HB03_DEV_SALTS[part]
        for i in range(n):
            used_seeds.add(_derive_hb03_seed(salt, i))
    overlap = set(seeds).intersection(used_seeds)
    if overlap:
        raise AssertionError(f"seed collision with development partition: {overlap}")
    commit_payload = json.dumps(
        {"salt": HB03_SEALED_CONFIRM_SALT, "count": count, "world_ids": ids, "seed_hashes": [
            hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:16] for s in seeds
        ]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "cohort_id": "hb03-confirm-exp1b-v1",
        "salt": HB03_SEALED_CONFIRM_SALT,
        "count": count,
        "world_id_range": [ids[0], ids[-1]],
        "disjoint_from_hb02_train_val_dev": True,
        "disjoint_from_hb03_dev_and_season": True,
        "cohort_commitment_sha256": hashlib.sha256(commit_payload).hexdigest(),
        "sealed": True,
        "confirmation_released": False,
        "inference_executed": False,
        "scores": None,
    }


def verify_all_hb02_checkpoints(
    ckpt_dir: Path,
    *,
    manifest_path: Path = HB02_MANIFEST_PATH,
) -> dict[str, Any]:
    """Verify SHA-256 of all 28 frozen HB02 checkpoints against the committed manifest."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = man["checkpoints"]
    verified_rows: list[dict[str, Any]] = []
    missing = 0
    mismatched = 0
    for row in entries:
        p = ckpt_dir / row["file"]
        if not p.exists():
            missing += 1
            verified_rows.append({"job_id": row["job_id"], "status": "missing"})
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = actual_sha == row["checkpoint_sha256"]
        if not ok:
            mismatched += 1
        verified_rows.append(
            {
                "job_id": row["job_id"],
                "arm": row["arm"],
                "d_model": row["d_model"],
                "seed": row["seed"],
                "checkpoint_sha256": actual_sha,
                "trained_weight_sha256": row["trained_weight_sha256"],
                "sha256_match": ok,
            }
        )
    return {
        "manifest_run_id": man["run_id"],
        "total_expected": len(entries),
        "verified_ok": len(entries) - missing - mismatched,
        "missing": missing,
        "mismatched": mismatched,
        "all_28_verified": (len(entries) == 28 and missing == 0 and mismatched == 0),
        "checkpoints": verified_rows,
    }


def load_frozen_hb02_model(
    ckpt_dir: Path | None,
    job_id: str,
    *,
    device: torch.device = torch.device("cpu"),
    manifest_path: Path = HB02_MANIFEST_PATH,
    allow_synthetic_fallback: bool = False,
) -> tuple[NativeLoopedJinnLDT, dict[str, Any]]:
    """Load one frozen HB02 checkpoint after verifying both file SHA-256 and core weight SHA-256."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = next((r for r in man["checkpoints"] if r["job_id"] == job_id), None)
    if meta is None:
        raise KeyError(f"unknown HB02 job_id: {job_id!r}")

    if ckpt_dir is not None and (ckpt_dir / meta["file"]).exists():
        p = ckpt_dir / meta["file"]
        actual_file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_file_sha != meta["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint file SHA mismatch for {job_id}")
        blob = torch.load(p, map_location="cpu", weights_only=False)
        model = NativeLoopedJinnLDT(**blob["config"]).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        w_sha = model.weight_sha256()
        if w_sha != meta["trained_weight_sha256"]:
            raise RuntimeError(f"core weight SHA mismatch for {job_id}: {w_sha} != {meta['trained_weight_sha256']}")
        return model, {
            "job_id": job_id,
            "arm": meta["arm"],
            "seed": meta["seed"],
            "d_model": meta["d_model"],
            "checkpoint_sha256": actual_file_sha,
            "weight_sha256": w_sha,
            "source": "frozen_hb02_checkpoint",
        }

    if not allow_synthetic_fallback:
        raise FileNotFoundError(f"frozen HB02 checkpoint not found: {ckpt_dir}/{meta['file']}")

    # Deterministic small synthetic frozen model ONLY for isolated CI tests without local cache
    torch.manual_seed(int(meta["seed"]))
    model = NativeLoopedJinnLDT(d_model=64, n_heads=4, d_ff=128, max_passes=8).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, {
        "job_id": job_id,
        "arm": meta["arm"],
        "seed": meta["seed"],
        "d_model": 64,
        "checkpoint_sha256": "synthetic_ci_smoke",
        "weight_sha256": model.weight_sha256(),
        "source": "synthetic_ci_fallback",
    }
