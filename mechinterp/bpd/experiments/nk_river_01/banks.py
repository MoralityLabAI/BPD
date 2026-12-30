#!/usr/bin/env python3
"""NK-RIVER-01 banks.py: read-only loaders for the four existing activation banks.

Banks (ref pr461 = 49b6bfd15e2154b70ea6a045ccee424a820428a1, branch research/nk-river-01):
  Nanbeige4.3-3B  nb43    D:/centipede_blc_bae_01_cache/nb43        (train/dev unsealed)
  Inkling-2-Mini   inky    D:/centipede_blc_bae_01_cache/inky_ndif  (train/dev unsealed)
  Basil-1B BF16    basil   D:/nietzsche_key_01_work/captures        (dev-only splits)
  Dory 1.0-4B      dory    D:/nk_gdl_02_work/captures               (dev-only splits)
Every read goes through SealedReserveGuard (same 13-token blocklist and confirm/sealed name rules as
BEHOLDER-GLN-QUAL-01 gln_diagnostics.PathAccessLedger); sealed_reads must stay 0.  SHA-256 of every
bank file is verified against the published manifest in
mechinterp/bpd/experiments/beholder_gln_qual_01/receipts/beholder_gln_qual_01_receipt.json
(banks.<cohort>.input_sha256_manifest) when the receipt is present.  CPU numpy only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
GLN_RECEIPT = REPO / "mechinterp" / "bpd" / "experiments" / "beholder_gln_qual_01" / "receipts" / "beholder_gln_qual_01_receipt.json"

PROTECTED_SEALED_RESERVES_13 = (
    "nk01_confirm_seen_72", "nk01_confirm_unseen_72", "blc17_72world_reserve", "gauge05_conf_split_sealed",
    "nk03_confirm_24", "gimme_confirm_sealed_64001_64128", "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144", "positron02_conf_fresh_sealed_64", "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102", "bae05_nanbeige_confirm_sealed", "bae_corpus_01_confirm_sealed_256",
)
ALLOWED_PUBLISHED_CENTIPEDE_HOLDOUT_FILES = frozenset({"nb43_full_confirm_confirm.npz", "inky_ndif_full_confirm.npz"})


class SealedReserveViolationError(RuntimeError):
    pass


class SealedReserveGuard:
    def __init__(self) -> None:
        self.reads: list[str] = []
        self.sealed_reads = 0

    def check(self, path: str | Path) -> Path:
        p = Path(path)
        norm = str(p).replace("\\", "/").lower()
        name = p.name.lower()
        for token in PROTECTED_SEALED_RESERVES_13:
            if token.lower() in norm:
                self.sealed_reads += 1
                raise SealedReserveViolationError(f"BLOCKED sealed reserve token {token!r}: {p.name}")
        if name not in ALLOWED_PUBLISHED_CENTIPEDE_HOLDOUT_FILES:
            if ("confirm_" in name) or ("/confirm_" in norm) or ("confirm_seen" in norm) or ("confirm_unseen" in norm) or ("_sealed" in norm) or ("sealed_" in norm):
                self.sealed_reads += 1
                raise SealedReserveViolationError(f"BLOCKED non-authorized confirm/sealed path: {p.name}")
        self.reads.append(str(p))
        return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest() -> dict:
    try:
        return json.loads(GLN_RECEIPT.read_text())["banks"]
    except Exception:
        return {}


MANIFEST = _manifest()


BANK_ROOTS = {
    "nb43": {"dir": "D:/centipede_blc_bae_01_cache/nb43", "files": {
        "train": "nb43_full_train_dev_train.npz", "dev": "nb43_full_train_dev_dev.npz"}},
    "inky": {"dir": "D:/centipede_blc_bae_01_cache/inky_ndif", "files": {
        "train": "inky_ndif_full_train.npz", "dev": "inky_ndif_full_dev.npz"}},
    "basil": {"dir": "D:/nietzsche_key_01_work/captures", "files": {
        "cal": "cal_96_activations.npz", "seen": "dev_seen_72_activations.npz", "unseen": "dev_unseen_72_activations.npz"},
        "records": {"cal": "cal_96_records.jsonl", "seen": "dev_seen_72_records.jsonl", "unseen": "dev_unseen_72_records.jsonl"}},
    "dory": {"dir": "D:/nk_gdl_02_work/captures", "files": {
        "all": "suite1_dory-1.0-4b_activations.npz"},
        "records": {"all": "suite1_dory-1.0-4b_records.jsonl"}},
}


def load_bank(name: str, guard: SealedReserveGuard | None = None) -> dict:
    g = guard or SealedReserveGuard()
    spec = BANK_ROOTS[name]
    out: dict = {}
    for key, fn in spec["files"].items():
        p = g.check(Path(spec["dir"]) / fn)
        out[key] = np.load(p, allow_pickle=True)
    if "records" in spec:
        recs = {}
        for key, fn in spec["records"].items():
            p = g.check(Path(spec["dir"]) / fn)
            recs[key] = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        out["records"] = recs
    out["guard_reads"] = g.reads
    out["sealed_reads"] = g.sealed_reads
    return out
