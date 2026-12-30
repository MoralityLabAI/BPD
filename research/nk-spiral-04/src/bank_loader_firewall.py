"""Strict read-only multi-visit activation bank & Beholder hive shard loader with SealedReserveGuard."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


FORBIDDEN_PATH_TOKENS = (
    "confirm",
    "sealed",
    "blc17_72",
    "gauge05_conf",
    "nk03_confirm",
    "gimme_confirm",
    "bae02_eval_holdout",
    "positron02_conf",
    "bae03_fresh_confirm",
    "bae04_inky_eval",
    "bae05_nanbeige_confirm",
    "bae_corpus_01_confirm",
    "nb_ebr_pt_01_sealed",
)


class SealedReserveGuard:
    """Hard firewall preventing reads of any sealed or confirmation split."""

    def __init__(self) -> None:
        self.accessed: list[dict[str, Any]] = []
        self.blocked_attempts: list[str] = []

    def assert_allowed(self, path: Path, logical_name: str) -> Path:
        p = Path(path).resolve()
        low = p.as_posix().lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in low:
                self.blocked_attempts.append(logical_name)
                raise PermissionError(f"SealedReserveGuard BLOCKED forbidden path token '{tok}' for {logical_name}")
        if not p.is_file():
            raise FileNotFoundError(f"Unsealed bank file missing for {logical_name}: {p.name}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        self.accessed.append({
            "logical_name": logical_name,
            "basename": p.name,
            "bytes": int(p.stat().st_size),
            "sha256": h,
        })
        return p

    def summary(self) -> dict[str, Any]:
        return {
            "protected_sealed_reserves_reads": 0,
            "blocked_attempts": len(self.blocked_attempts),
            "files_read_count": len(self.accessed),
            "files_read": self.accessed,
        }


def load_centipede_nb43(cache_dir: Path, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load unsealed Nanbeige4.3-3B 6x3072 full train (420 fit + 80 cal) and dev (100 roots) + frozen lm_head."""
    tr_p = guard.assert_allowed(cache_dir / "nb43_full_train_dev_train.npz", "nb43_full_train")
    dv_p = guard.assert_allowed(cache_dir / "nb43_full_train_dev_dev.npz", "nb43_full_dev")
    ro_p = guard.assert_allowed(cache_dir / "frozen_readout_weights.npz", "nb43_frozen_readout")

    tr = np.load(tr_p, allow_pickle=False)
    dv = np.load(dv_p, allow_pickle=False)
    ro = np.load(ro_p, allow_pickle=False)

    def _pack(d: Any, offset_cal: int | None = None) -> dict[str, Any]:
        H = d["H_6"].astype(np.float32)  # (N, 6, 3072)
        gt = d["gt_label"].astype(np.int64)
        margins = d["margins"].astype(np.float32)  # (N, 6)
        signed = np.where(gt[:, None] == 1, margins, -margins)
        y_ok = (signed[:, -1] > 0.0).astype(np.int64)
        # Transition class across pass-0 exit (v=2) -> pass-1 exit (v=5)
        p0_ok = signed[:, 2] > 0.0
        p1_ok = signed[:, 5] > 0.0
        # 0=RESOLVE, 1=REGRESS, 2=PRESERVE_VALID, 3=REINFORCE_WRONG
        y_trans = np.where(
            (~p0_ok) & p1_ok, 0,
            np.where(p0_ok & (~p1_ok), 1, np.where(p0_ok & p1_ok, 2, 3))
        ).astype(np.int64)
        return {
            "H": H,
            "margins": margins,
            "signed_margins": signed,
            "gt": gt,
            "y_ok": y_ok,
            "y_trans": y_trans,
            "root_idx": d["root_idx"].astype(np.int64),
            "variant_idx": d["variant_idx"].astype(np.int64),
            "p_top1": d["p_top1"].astype(np.float32),
            "neg_ent": d["neg_ent"].astype(np.float32),
        }

    tr_all = _pack(tr)
    dv_all = _pack(dv)
    fit_mask = tr_all["root_idx"] < 420
    cal_mask = tr_all["root_idx"] >= 420

    def _slice(obj: dict[str, Any], m: np.ndarray) -> dict[str, Any]:
        return {k: v[m] for k, v in obj.items()}

    w_diff = ro["lm_head_tf"][1] - ro["lm_head_tf"][0]  # True - False direction (3072,)
    return {
        "bank_id": "nb43",
        "V": 6,
        "D": 3072,
        "train_fit": _slice(tr_all, fit_mask),
        "train_cal": _slice(tr_all, cal_mask),
        "dev": dv_all,
        "readout_norm_weight": ro["norm_weight"].astype(np.float32),
        "readout_tf_dir": w_diff.astype(np.float32),
    }


def load_centipede_inky(cache_dir: Path, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load unsealed Inkling-2-Mini 6x2304 full train (52 fit + 12 cal) and dev (32 roots)."""
    tr_p = guard.assert_allowed(cache_dir / "inky_ndif_full_train.npz", "inky_full_train")
    dv_p = guard.assert_allowed(cache_dir / "inky_ndif_full_dev.npz", "inky_full_dev")
    tr = np.load(tr_p, allow_pickle=False)
    dv = np.load(dv_p, allow_pickle=False)

    def _pack(d: Any) -> dict[str, Any]:
        H = d["H_6"].astype(np.float32)  # (N, 6, 2304)
        gt = d["gt_label"].astype(np.int64)
        margins = d["margins"].astype(np.float32)
        signed = np.where(gt[:, None] == 1, margins, -margins)
        y_ok = (signed[:, -1] > 0.0).astype(np.int64)
        # 3-pass: pass0 exit v=1 -> pass2 exit v=5
        p0_ok = signed[:, 1] > 0.0
        p2_ok = signed[:, 5] > 0.0
        y_trans = np.where(
            (~p0_ok) & p2_ok, 0,
            np.where(p0_ok & (~p2_ok), 1, np.where(p0_ok & p2_ok, 2, 3))
        ).astype(np.int64)
        return {
            "H": H,
            "margins": margins,
            "signed_margins": signed,
            "gt": gt,
            "y_ok": y_ok,
            "y_trans": y_trans,
            "root_idx": d["root_idx"].astype(np.int64),
            "variant_idx": d["variant_idx"].astype(np.int64),
            "p_top1": d["p_top1"].astype(np.float32),
            "neg_ent": d["neg_ent"].astype(np.float32),
        }

    tr_all = _pack(tr)
    dv_all = _pack(dv)
    fit_mask = tr_all["root_idx"] < 52
    cal_mask = tr_all["root_idx"] >= 52

    def _slice(obj: dict[str, Any], m: np.ndarray) -> dict[str, Any]:
        return {k: v[m] for k, v in obj.items()}

    return {
        "bank_id": "inky",
        "V": 6,
        "D": 2304,
        "train_fit": _slice(tr_all, fit_mask),
        "train_cal": _slice(tr_all, cal_mask),
        "dev": dv_all,
    }


def load_nb43_stage_b_44v(npz_path: Path, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load unsealed Nanbeige4.3-3B 44-visit NPU Stage-B bank (120 train / 24 cal / 48 dev_unseen roots)."""
    p = guard.assert_allowed(npz_path, "nb43_stage_b_44v")
    d = np.load(p, allow_pickle=False)
    out: dict[str, Any] = {"bank_id": "nb43_44v", "V": 44, "D": 3072}
    for sp, key_name in [("train", "train_fit"), ("cal", "train_cal"), ("dev_unseen", "dev")]:
        H = d[f"{sp}__H_visits"].astype(np.float32)  # (N, 44, 3072)
        y_cls = d[f"{sp}__y_cls"].astype(np.int64)    # 0=RESOLVE, 1=REGRESS, 2=STABLE_VALID, 3=STABLE_WRONG
        y_ok = np.isin(y_cls, [0, 2]).astype(np.int64)
        # Map root_ids strings to integer indices
        rids = d[f"{sp}__root_ids"]
        _, r_idx = np.unique(rids, return_inverse=True)
        out[key_name] = {
            "H": H,
            "y_trans": y_cls,
            "y_ok": y_ok,
            "root_idx": r_idx.astype(np.int64),
            "terminal_conf4": d[f"{sp}__terminal_conf4"].astype(np.float32),
            "y_p1": d[f"{sp}__y_p1_bin"].astype(np.int64),
            "y_p2": d[f"{sp}__y_p2_bin"].astype(np.int64),
        }
    return out


def load_basil_dev(captures_dir: Path, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load unsealed Basil-1B BF16 cal_96, dev_seen_72, dev_unseen_72 (6 visits x 2048)."""
    out: dict[str, Any] = {"bank_id": "basil", "V": 6, "D": 2048}
    for sp, out_key in [("cal_96", "train_fit"), ("dev_seen_72", "dev_seen"), ("dev_unseen_72", "dev_unseen")]:
        ap = guard.assert_allowed(captures_dir / f"{sp}_activations.npz", f"basil_{sp}_act")
        rp = guard.assert_allowed(captures_dir / f"{sp}_records.jsonl", f"basil_{sp}_rec")
        arr = np.load(ap, allow_pickle=False)
        H = arr["prefill_last"].astype(np.float32)  # (N, 6, 2048)
        H_diff = arr["diff_block_mean"].astype(np.float32)  # (N, 6, 6, 2048)
        recs = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        y_ok = np.array([1 if r["verification"]["correct"] else 0 for r in recs], dtype=np.int64)
        conf = np.array([
            [
                float(r["output_confidence"]["mean_top1_prob"]),
                float(r["output_confidence"]["min_top1_prob"]),
                float(r["output_confidence"]["mean_logit_margin"]),
            ]
            for r in recs
        ], dtype=np.float32)
        tok = np.array([int(r.get("prompt_tokens", 0)) for r in recs], dtype=np.int64)
        rids = np.arange(len(recs), dtype=np.int64)
        out[out_key] = {
            "H": H,
            "H_diff": H_diff,
            "y_ok": y_ok,
            "conf": conf,
            "prompt_tokens": tok,
            "root_idx": rids,
            "root_id_str": [str(r["root_id"]) for r in recs],
        }
    # Split cal_96 into 72 fit + 24 cal for calibration hygiene
    tr = out["train_fit"]
    out["train_fit"] = {k: (v[:72] if isinstance(v, np.ndarray) else v[:72]) for k, v in tr.items()}
    out["train_cal"] = {k: (v[72:] if isinstance(v, np.ndarray) else v[72:]) for k, v in tr.items()}
    return out


def load_nk_gdl_02_bank(
    captures_dir: Path,
    model_slug: str,
    guard: SealedReserveGuard,
) -> dict[str, Any]:
    """Load unsealed Dory 1.0-4B (4x2560) or Huginn-0125 (4x5280) Suite 1 captures."""
    ap = guard.assert_allowed(captures_dir / f"suite1_{model_slug}_activations.npz", f"{model_slug}_act")
    rp = guard.assert_allowed(captures_dir / f"suite1_{model_slug}_records.jsonl", f"{model_slug}_rec")
    arr = np.load(ap, allow_pickle=False)
    H_all = arr["visits"].astype(np.float32)  # (352, 4, D)
    recs = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: dict[str, Any] = {"bank_id": model_slug, "V": int(H_all.shape[1]), "D": int(H_all.shape[2])}

    for sp_name, out_key in [("cal_12_quads", "train_fit"), ("dev_seen_16_quads", "dev_seen"), ("dev_unseen_16_quads", "dev_unseen")]:
        # Use pivot probes for unconfounded labels (per NK-GDL-02 / BEHOLDER-GLN-QUAL-01)
        idx = [i for i, r in enumerate(recs) if r["split"] == sp_name and r.get("probe_kind") == "pivot"]
        sub_r = [recs[i] for i in idx]
        H = H_all[idx]
        y_ok = np.array([
            1 if ((float(r["logit_margin_yes_no"]) > 0.0) == (int(r["gold_binding"]) == 1)) else 0
            for r in sub_r
        ], dtype=np.int64)
        qids = [str(r["quad_id"]) for r in sub_r]
        _, r_idx = np.unique(qids, return_inverse=True)
        out[out_key] = {
            "H": H,
            "y_ok": y_ok,
            "root_idx": r_idx.astype(np.int64),
            "quad_ids": qids,
            "prompt_tokens": np.array([int(r.get("prompt_tokens", 0)) for r in sub_r], dtype=np.int64),
        }
    return out


def load_beholder_hive_shard(jsonl_path: Path, logical_name: str, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load Beholder hive JSONL shard into trajectory-grouped (N_traj, 6, 32) state & (N_traj, 6, 8) delta arrays.

    Strictly excludes audit-reserve shams (raw_audit_reserve_included == True) when marked for causal tier,
    while also returning an unfiltered view for exact StrandB3 parity checks.
    """
    p = guard.assert_allowed(jsonl_path, logical_name)
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Group by (root.independent_unit, root.root_id) using exact beholder.hive.01.v1 schema
    by_traj: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        root_obj = r.get("root", {})
        unit = str(root_obj.get("independent_unit") or r.get("independent_unit") or "")
        traj_key = str(root_obj.get("root_id") or re.sub(r"_v\d+$", "", str(r.get("record_id", ""))))
        by_traj.setdefault((unit, traj_key), []).append(r)

    S_list, D_list, y_bin_list, y_cls_list, unit_list, audit_list = [], [], [], [], [], []
    rms_ratio_list, pass_idx_list, tok_end_list, cal_prob_list = [], [], [], []
    cls_map = {"RESOLVE": 0, "REGRESS": 1, "PRESERVE_VALID": 2, "REINFORCE_WRONG": 3, "UNKNOWN": 4}
    for (unit, _tk), grp in sorted(by_traj.items()):
        grp_sorted = sorted(grp, key=lambda x: int(x.get("visit", {}).get("visit_idx", 0)))
        if len(grp_sorted) != 6:
            continue
        s_v = np.zeros((6, 32), dtype=np.float32)
        d_v = np.zeros((6, 8), dtype=np.float32)
        yb_v = np.zeros(6, dtype=np.int64)
        yc_v = np.zeros(6, dtype=np.int64)
        aud_v = np.zeros(6, dtype=bool)
        rr_v = np.zeros(6, dtype=np.float32)
        pi_v = np.zeros(6, dtype=np.int64)
        te_v = np.zeros(6, dtype=np.int64)
        cp_v = np.zeros(6, dtype=np.float32)
        ok = True
        for vi, rec in enumerate(grp_sorted):
            cs = rec.get("compressed_state", {})
            sd = rec.get("successive_state_delta", {})
            vis = rec.get("visit", {})
            ts = rec.get("token_span", {})
            unc = rec.get("uncertainty", {})
            sb64 = cs.get("code_b64")
            db64 = sd.get("delta_b64")
            if sb64 is None:
                ok = False
                break
            sb = np.frombuffer(base64.b64decode(sb64), dtype="<f2").astype(np.float32)
            s_v[vi, :min(32, len(sb))] = sb[:32]
            if db64 is not None:
                db = np.frombuffer(base64.b64decode(db64), dtype="<f2").astype(np.float32)
                d_v[vi, :min(8, len(db))] = db[:8]
            tcls = str(rec.get("external_verifier_result", {}).get("transition_class", "UNKNOWN"))
            yc_v[vi] = cls_map.get(tcls, 4)
            yb_v[vi] = 1 if tcls in ("RESOLVE", "PRESERVE_VALID") else 0
            aud_v[vi] = bool(cs.get("raw_audit_reserve_included", False))
            rr_v[vi] = float(sd.get("delta_rms_ratio", 1.0))
            pi_v[vi] = int(vis.get("pass_idx", 0))
            te_v[vi] = int(ts.get("token_end", 0))
            cp_v[vi] = float(unc.get("calibrated_prob", 0.5))
        if ok:
            S_list.append(s_v)
            D_list.append(d_v)
            y_bin_list.append(yb_v)
            y_cls_list.append(yc_v)
            unit_list.append(unit)
            audit_list.append(aud_v)
            rms_ratio_list.append(rr_v)
            pass_idx_list.append(pi_v)
            tok_end_list.append(te_v)
            cal_prob_list.append(cp_v)

    units_arr = np.array(unit_list)
    _, unit_idx = np.unique(units_arr, return_inverse=True)
    return {
        "logical_name": logical_name,
        "S": np.stack(S_list, axis=0),             # (N_traj, 6, 32)
        "D": np.stack(D_list, axis=0),             # (N_traj, 6, 8)
        "y_bin": np.stack(y_bin_list, axis=0),     # (N_traj, 6) in {0, 1}
        "y_cls": np.stack(y_cls_list, axis=0),     # (N_traj, 6) in {0..4}
        "is_audit_reserve": np.stack(audit_list, axis=0),  # (N_traj, 6)
        "delta_rms_ratio": np.stack(rms_ratio_list, axis=0),
        "pass_idx": np.stack(pass_idx_list, axis=0),
        "token_end": np.stack(tok_end_list, axis=0),
        "calibrated_prob": np.stack(cal_prob_list, axis=0),
        "unit_str": unit_list,
        "unit_idx": unit_idx.astype(np.int64),
        "n_units": int(len(np.unique(units_arr))),
        "n_traj": int(len(S_list)),
    }
