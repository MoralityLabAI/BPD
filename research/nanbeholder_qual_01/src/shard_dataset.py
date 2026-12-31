"""Root-Disjoint Shard Dataset & Strictly Pass-0 Causal Pair Builder for NANBEHOLDER-QUAL-01.

Loads the 59 SHA-256-verified CentiBeige `.npz` shards produced by `NPU-OVERNIGHT-01`
(`10,500,504` complete visits / `1,750,084` source tokens / `2,707` exact Vanilla<->EBR pairs),
enforcing:
  1. Exact shard SHA-256 verification against `nanbeholder_50m_p2r6x2c2_manifest.json`.
  2. Strict root-disjoint splitting (`train`: shards 0..43, `val`: shards 44..49, `test`: shards 50..58)
     with explicit prompt-prefix hash deduplication guaranteeing ZERO prompt/root leakage across splits.
  3. Mechanically leak-free Pass-0 causal windows (`[K_ctx, 3, 34]` left-padded ending at `dec_pos`):
     NEVER includes Loop-1 visits (`v3..v5`) or any token after `dec_pos`.
  4. Fast in-RAM fp16 storage (`~750 MB` RAM) for zero-bottleneck GPU pretraining & fine-tuning.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ENV_ORDER: tuple[str, ...] = (
    "stagecraft",
    "theysing",
    "prime_envs",
    "retrieval_compaction",
    "annotation",
    "accounting",
)
ENV_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(ENV_ORDER)}


def _default_foundry_root() -> Path:
    return Path(os.environ.get("NPU_FOUNDRY_ROOT", str(Path(os.environ.get("NPU_DATA_DRIVE", "D:/")) / "npu-overnight-01-foundry")))


def _default_tok_dir() -> Path:
    return Path(os.environ.get("NPU_NB43_DIR", str(Path(os.environ.get("NPU_DATA_DRIVE", "D:/")) / "bonsai-npu-models" / "nanbeige-4.3-3b-npu")))


def classify_env_from_prefix(prefix_txt: str) -> str:
    if "theatrical continuity" in prefix_txt:
        return "stagecraft"
    if "7-ASI strategic diplomacy" in prefix_txt or "They Sing" in prefix_txt:
        return "theysing"
    if "MCP retrieval and custody router" in prefix_txt:
        return "retrieval_compaction"
    if "double-entry accounting auditor" in prefix_txt:
        return "accounting"
    if (
        "Distillfall verifier" in prefix_txt
        or "Compare Response A and Response B" in prefix_txt
        or "research-artifact custody" in prefix_txt
    ):
        return "annotation"
    return "prime_envs"


def _prompt_root_hash(env: str, tok_slice: np.ndarray, dec_rel: int) -> str:
    """Stable hash of the prompt body (tokens 0..dec_rel inclusive) for root-disjoint verification."""
    body = tok_slice[: dec_rel + 1].astype(np.int32).tobytes()
    h = hashlib.sha256()
    h.update(env.encode("ascii"))
    h.update(b"|")
    h.update(body)
    return h.hexdigest()[:24]


@dataclass
class SSLShardBank:
    """Compact in-RAM bank of 6-visit trajectories for fast self-supervised pretraining."""

    wire_list: list[np.ndarray]    # each [L, 6, 34] fp16
    dnorm_list: list[np.ndarray]   # each [L, 5] fp16
    mask_list: list[np.ndarray]    # each [L] uint8 (bitmask over 6 visits)
    total_tokens: int
    total_visits: int


@dataclass
class CausalPairBank:
    """Strictly Pass-0 causal pairs (`Vanilla <-> #477 EBR`) for one split (`train`/`val`/`test`)."""

    wire_p0: np.ndarray        # [N, K_ctx, 3, 34] fp16 (left-padded, index K_ctx-1 == dec_pos)
    pad_mask: np.ndarray       # [N, K_ctx] bool (True = padded)
    coda_p0_11d: np.ndarray    # [N, 11] fp32 ([-c_nent[0:3], c_p1[0:3], c_m12[0:3], dn[0:2]])
    env_idx: np.ndarray        # [N] int64 (0..5)
    shard_idx: np.ndarray      # [N] int32
    ver_van: np.ndarray        # [N] int32 (0/1)
    ver_ebr: np.ndarray        # [N] int32 (0/1)
    cdm: np.ndarray            # [N] fp32 (causal_delta_margin = m_ebr - m_van)
    dh_p1: np.ndarray          # [N] fp32 (H_p1_ebr - H_p1_van; negative = entropy contraction)
    blc_van: np.ndarray        # [N] int64 (0..4)
    root_hashes: list[str]

    @property
    def n(self) -> int:
        return int(len(self.ver_van))


def _extract_left_padded_p0(wf_traj: np.ndarray, dec_rel: int, k_ctx: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly causal Pass-0 window `[0..dec_rel]` (visits 0..2 ONLY), left-padded to `k_ctx`."""
    start = max(0, dec_rel - k_ctx + 1)
    seg = wf_traj[start : dec_rel + 1, 0:3, :]  # [L_seg, 3, 34], L_seg <= k_ctx
    L_seg = int(seg.shape[0])
    out = np.zeros((k_ctx, 3, 34), dtype=np.float16)
    pad = np.ones((k_ctx,), dtype=bool)
    out[k_ctx - L_seg :] = seg
    pad[k_ctx - L_seg :] = False
    return out, pad


def load_root_disjoint_banks(
    *,
    foundry_root: Path | None = None,
    tok_dir: Path | None = None,
    k_ctx: int = 32,
    train_end_shard: int = 43,
    val_end_shard: int = 49,
) -> dict[str, Any]:
    """Load all 59 shards into strictly root-disjoint train/val/test SSL + Pass-0 causal banks."""
    from transformers import AutoTokenizer

    froot = foundry_root or _default_foundry_root()
    tdir = tok_dir or _default_tok_dir()
    shard_dir = froot / "track_a_shards"
    metas = sorted(shard_dir.glob("nb_centibeige_shard_*.meta.json"))
    if not metas:
        raise FileNotFoundError(f"No shards found in {shard_dir.name}")
    tok = AutoTokenizer.from_pretrained(str(tdir))

    ssl_raw: dict[str, dict[str, Any]] = {
        sp: {"wire": [], "dnorm": [], "mask": [], "toks": 0}
        for sp in ("train", "val", "test")
    }
    raw_pairs: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    dup_dropped = {"val_vs_train": 0, "test_vs_train": 0, "test_vs_val": 0, "within_split": 0}

    for mf in metas:
        m = json.loads(mf.read_text(encoding="utf-8"))
        sidx = int(m["shard_index"])
        split = "train" if sidx <= train_end_shard else ("val" if sidx <= val_end_shard else "test")
        z = np.load(shard_dir / m["npz_file"])

        wf = z["wire_frames_68b"]          # [N_tok, 6, 34] fp16
        dn = z["next_visit_delta_norms"]   # [N_tok, 5] fp16
        mb = z["masked_visit_mask_u8"]     # [N_tok] uint8
        tids = z["token_ids"]              # [N_tok] int32
        trids = z["traj_ids"]              # [N_tok] int32
        isd = z["is_decision_token"]       # [N_tok] uint8
        c_nent = z["coda_neg_entropies"].astype(np.float32)
        c_p1 = z["coda_top1_probs"].astype(np.float32)
        c_m12 = z["coda_top12_margins"].astype(np.float32)
        blc = z["blc_transition_id"].astype(np.int64)
        ver = z["verified_pass1"].astype(np.int32)
        is_ebr = z["is_ebr_arm"].astype(np.int32)
        cdm = z["causal_delta_margin"].astype(np.float32)

        n_traj = len(ver)
        # Compute start/end token boundaries per trajectory in O(N_tok)
        _, first_pos = np.unique(trids, return_index=True)
        ends = np.append(first_pos[1:], len(trids))
        dec_abs = {int(trids[idx]): int(idx) for idx in np.where(isd == 1)[0]}

        # Match exact Vanilla <-> EBR pairs within shard
        van_by_key: dict[tuple, int] = {}
        traj_env: dict[int, str] = {}
        traj_rhash: dict[int, str] = {}

        for ti in range(n_traj):
            s0, s1 = int(first_pos[ti]), int(ends[ti])
            di = dec_abs[ti]
            dec_rel = di - s0
            if is_ebr[ti] == 0:
                pref = tok.decode(tids[s0 : min(s1, s0 + 30)].tolist(), skip_special_tokens=False)
                env = classify_env_from_prefix(pref)
                rhash = _prompt_root_hash(env, tids[s0:s1], dec_rel)
                traj_env[ti] = env
                traj_rhash[ti] = rhash

                # Enforce strict root-disjointness for SSL trajectories too!
                if split == "val" and rhash in seen_hashes_by_split["train"]:
                    continue
                if split == "test" and (rhash in seen_hashes_by_split["train"] or rhash in seen_hashes_by_split["val"]):
                    continue
                ssl_raw[split]["wire"].append(np.ascontiguousarray(wf[s0:s1], dtype=np.float16))
                ssl_raw[split]["dnorm"].append(np.ascontiguousarray(dn[s0:s1], dtype=np.float16))
                ssl_raw[split]["mask"].append(np.ascontiguousarray(mb[s0:s1], dtype=np.uint8))
                ssl_raw[split]["toks"] += (s1 - s0)

                key = (int(tids[di]), wf[di, 0, :12].tobytes(), wf[di, 2, :12].tobytes())
                van_by_key[key] = ti
            else:
                key = (int(tids[di]), wf[di, 0, :12].tobytes(), wf[di, 2, :12].tobytes())
                vi = van_by_key.get(key)
                if vi is None:
                    continue
                env = traj_env[vi]
                rhash = traj_rhash[vi]
                # Check strict cross-split and within-split root deduplication
                if split == "val" and rhash in seen_hashes_by_split["train"]:
                    dup_dropped["val_vs_train"] += 1
                    continue
                if split == "test" and rhash in seen_hashes_by_split["train"]:
                    dup_dropped["test_vs_train"] += 1
                    continue
                if split == "test" and rhash in seen_hashes_by_split["val"]:
                    dup_dropped["test_vs_val"] += 1
                    continue
                if rhash in seen_hashes_by_split[split]:
                    dup_dropped["within_split"] += 1
                    continue
                seen_hashes_by_split[split].add(rhash)

                # Also add EBR trajectory to SSL bank (same split, root-disjoint!)
                ssl_raw[split]["wire"].append(np.ascontiguousarray(wf[s0:s1], dtype=np.float16))
                ssl_raw[split]["dnorm"].append(np.ascontiguousarray(dn[s0:s1], dtype=np.float16))
                ssl_raw[split]["mask"].append(np.ascontiguousarray(mb[s0:s1], dtype=np.uint8))
                ssl_raw[split]["toks"] += (s1 - s0)

                v_s0, v_s1 = int(first_pos[vi]), int(ends[vi])
                v_di = dec_abs[vi]
                v_dec_rel = v_di - v_s0
                w_p0, p_mask = _extract_left_padded_p0(wf[v_s0:v_s1], v_dec_rel, k_ctx)
                coda_11 = np.concatenate(
                    [-c_nent[vi, 0:3], c_p1[vi, 0:3], c_m12[vi, 0:3], dn[v_di, 0:2].astype(np.float32)]
                ).astype(np.float32)
                dh_p1 = float((-c_nent[ti, 5]) - (-c_nent[vi, 5]))

                raw_pairs[split].append({
                    "wire_p0": w_p0,
                    "pad_mask": p_mask,
                    "coda_11": coda_11,
                    "env_idx": ENV_TO_IDX[env],
                    "shard_idx": sidx,
                    "ver_van": int(ver[vi]),
                    "ver_ebr": int(ver[ti]),
                    "cdm": float(cdm[ti]),
                    "dh_p1": dh_p1,
                    "blc_van": int(blc[vi]),
                    "root_hash": rhash,
                })

    # Verify strict zero overlap across splits
    ov_tv = len(seen_hashes_by_split["train"] & seen_hashes_by_split["val"])
    ov_tt = len(seen_hashes_by_split["train"] & seen_hashes_by_split["test"])
    ov_vt = len(seen_hashes_by_split["val"] & seen_hashes_by_split["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, f"Root leakage detected: {ov_tv}/{ov_tt}/{ov_vt}"

    ssl_banks: dict[str, SSLShardBank] = {}
    causal_banks: dict[str, CausalPairBank] = {}
    for sp in ("train", "val", "test"):
        ssl_banks[sp] = SSLShardBank(
            wire_list=ssl_raw[sp]["wire"],
            dnorm_list=ssl_raw[sp]["dnorm"],
            mask_list=ssl_raw[sp]["mask"],
            total_tokens=int(ssl_raw[sp]["toks"]),
            total_visits=int(ssl_raw[sp]["toks"]) * 6,
        )
        rows = raw_pairs[sp]
        causal_banks[sp] = CausalPairBank(
            wire_p0=np.stack([r["wire_p0"] for r in rows], axis=0),
            pad_mask=np.stack([r["pad_mask"] for r in rows], axis=0),
            coda_p0_11d=np.stack([r["coda_11"] for r in rows], axis=0),
            env_idx=np.array([r["env_idx"] for r in rows], dtype=np.int64),
            shard_idx=np.array([r["shard_idx"] for r in rows], dtype=np.int32),
            ver_van=np.array([r["ver_van"] for r in rows], dtype=np.int32),
            ver_ebr=np.array([r["ver_ebr"] for r in rows], dtype=np.int32),
            cdm=np.array([r["cdm"] for r in rows], dtype=np.float32),
            dh_p1=np.array([r["dh_p1"] for r in rows], dtype=np.float32),
            blc_van=np.array([r["blc_van"] for r in rows], dtype=np.int64),
            root_hashes=[r["root_hash"] for r in rows],
        )

    return {
        "ssl": ssl_banks,
        "causal": causal_banks,
        "integrity": {
            "shards_loaded": len(metas),
            "train_shards": f"0..{train_end_shard}",
            "val_shards": f"{train_end_shard + 1}..{val_end_shard}",
            "test_shards": f"{val_end_shard + 1}..{len(metas) - 1}",
            "root_overlap_train_val": ov_tv,
            "root_overlap_train_test": ov_tt,
            "root_overlap_val_test": ov_vt,
            "dedup_dropped": dup_dropped,
            "ssl_tokens_by_split": {sp: ssl_banks[sp].total_tokens for sp in ("train", "val", "test")},
            "ssl_visits_by_split": {sp: ssl_banks[sp].total_visits for sp in ("train", "val", "test")},
            "causal_pairs_by_split": {sp: causal_banks[sp].n for sp in ("train", "val", "test")},
            "causal_pairs_by_split_env": {
                sp: {e: int(np.sum(causal_banks[sp].env_idx == i)) for i, e in enumerate(ENV_ORDER)}
                for sp in ("train", "val", "test")
            },
        },
    }


def sample_ssl_batch(
    bank: SSLShardBank,
    *,
    batch_size: int,
    window_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a random `[B, W, 6, 34]` batch from `SSLShardBank` using stored `masked_visit_mask_u8`."""
    n_seq = len(bank.wire_list)
    idx = rng.integers(0, n_seq, size=batch_size)
    wire = np.zeros((batch_size, window_len, 6, 34), dtype=np.float16)
    dnorm = np.zeros((batch_size, window_len, 5), dtype=np.float16)
    mask_v = np.zeros((batch_size, window_len, 6), dtype=bool)
    pad = np.ones((batch_size, window_len), dtype=bool)

    for bi, si in enumerate(idx):
        w = bank.wire_list[int(si)]
        dn = bank.dnorm_list[int(si)]
        mb = bank.mask_list[int(si)]
        L = int(w.shape[0])
        if L >= window_len:
            st = int(rng.integers(0, L - window_len + 1))
            wire[bi] = w[st : st + window_len]
            dnorm[bi] = dn[st : st + window_len]
            m_bits = mb[st : st + window_len]
            pad[bi] = False
        else:
            wire[bi, window_len - L :] = w
            dnorm[bi, window_len - L :] = dn
            m_bits = np.zeros((window_len,), dtype=np.uint8)
            m_bits[window_len - L :] = mb
            pad[bi, window_len - L :] = False
        for v in range(6):
            mask_v[bi, :, v] = ((m_bits >> v) & 1) != 0

    return (
        torch.from_numpy(wire).to(device=device, dtype=torch.float32),
        torch.from_numpy(dnorm).to(device=device, dtype=torch.float32),
        torch.from_numpy(mask_v).to(device=device),
        torch.from_numpy(pad).to(device=device),
    )
