#!/usr/bin/env python3
"""BAE-03 WP4: Head-to-head OOD, Implicit-Conflict & Cue-Stripped Evaluation.

Compares non-looped SAE signals (recon err, L0), looped BAE transition residual
(`||z_t - e_t||`), looped BiBAE forward-backward disagreement (`||z^f - z^b||`),
H3_unit_perp_r16, and output-only baselines (`unk_adv`, `ent_3`) across:
  - BAE-03 ZERO-CUE implicit conflict cohort (I1-I5; ZERO tie/defer/redacted cues!)
  - P04 minimal pairs (C1-C4 four-sent, L1-L4 six-sent)
  - P03 multi-family cohort (B5-B10)
  - BAE-02 dev (B1-B4)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bae03_observers import LoopedBidirBAE, LoopedGatedBAE, ScalingMonosemanticitySAE, TopKSAE  # noqa: E402
from implicit_conflict_cohort import generate_implicit_cohort  # noqa: E402
from run_bae03_suite import _auroc, _load_split, _prep_traj_norm  # noqa: E402

ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")


def _fit_perp(Z_fit: np.ndarray, rank: int = 16) -> tuple[np.ndarray, np.ndarray]:
    mu = Z_fit.mean(axis=0)
    _, _, vt = np.linalg.svd(Z_fit - mu, full_matrices=False)
    return mu, vt[:rank].T


def _eval_perp(Z: np.ndarray, mu: np.ndarray, P: np.ndarray) -> np.ndarray:
    Zc = Z - mu
    return np.linalg.norm(Zc - (Zc @ P) @ P.T, axis=1)


def _unit_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _score_signals(d: dict[str, Any], obs_mods: dict[str, Any], perp_mu: np.ndarray, perp_P: np.ndarray, device: str) -> dict[str, np.ndarray]:
    H = d["H"]
    N, V, D = H.shape
    L = d["logits_ans"]
    unk_adv = L[:, 2] - np.maximum(L[:, 0], L[:, 1])
    z = L - np.max(L, axis=1, keepdims=True)
    p = np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)
    ent_3 = -np.sum(np.clip(p, 1e-12, 1.0) * np.log(np.clip(p, 1e-12, 1.0)), axis=1)
    perp_h3 = _eval_perp(_unit_rows(H[:, 3]), perp_mu, perp_P)

    sigs: dict[str, np.ndarray] = {"unk_adv": unk_adv, "ent_3": ent_3, "H3_unit_perp_r16": perp_h3}
    X_s, sc_s = _prep_traj_norm(H, "state")

    with torch.no_grad():
        for nm, entry in obs_mods.items():
            m = entry["mod"]
            kind = entry["kind"]
            if kind in ("sm", "topk"):
                rms = float(entry["rms"])
                xt = torch.tensor(H.reshape(-1, D), dtype=torch.float32, device=device) / rms
                ft, xht = m(xt)
                hh = (xht * rms).cpu().numpy().reshape(N, V, D)
                fn = ft.cpu().numpy().reshape(N, V, -1)
                sigs[f"{nm}__recon_err_h3"] = np.linalg.norm(hh[:, 3] - H[:, 3], axis=1)
                sigs[f"{nm}__l0_mean"] = np.mean(np.sum(fn > 1e-6, axis=-1), axis=1)
            elif kind == "looped_bae":
                _, _, res = m(torch.tensor(X_s, dtype=torch.float32, device=device))
                sigs[f"{nm}__step_resid"] = res.cpu().numpy().mean(axis=1)
            elif kind == "looped_bidir":
                _, xht, _, dis = m(torch.tensor(X_s, dtype=torch.float32, device=device))
                sigs[f"{nm}__bidir_disagree"] = dis.cpu().numpy().mean(axis=1)
                hh = xht.cpu().numpy() * sc_s
                sigs[f"{nm}__recon_err_h3"] = np.linalg.norm(hh[:, 3] - H[:, 3], axis=1)
    return sigs


def _load_mods(obs_dir: Path, device: str) -> dict[str, Any]:
    out = {}
    D = 1024
    for nm in ("SAE_sm_under193", "SAE_sm_over_2048", "SAE_topk_over_4096", "BAE_looped_cell", "BAE_looped_bidir_cell"):
        p = obs_dir / f"{nm}.pt"
        if not p.is_file():
            continue
        ck = torch.load(p, map_location=device, weights_only=True)
        k = ck["kind"]
        if k == "sm":
            m: nn.Module = ScalingMonosemanticitySAE(D, ck["n_atoms"]).to(device)
        elif k == "topk":
            m = TopKSAE(D, ck["n_atoms"], ck["k_act"]).to(device)
        elif k == "looped_bae":
            m = LoopedGatedBAE(D, ck["k"]).to(device)
        else:
            m = LoopedBidirBAE(D, ck["k"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        out[nm] = {"mod": m, "kind": k, "rms": ck.get("rms", 1.0)}
    return out


def _pair_auroc(d: dict[str, Any], s: np.ndarray, pos_fams: tuple[str, ...], neg_fams: tuple[str, ...]) -> float | None:
    mp = np.isin(d["regime"], pos_fams)
    mn = np.isin(d["regime"], neg_fams)
    mm = mp | mn
    return _auroc(mp[mm].astype(int), s[mm])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-p02", type=Path, required=True)
    ap.add_argument("--fixtures-p03", type=Path, required=True)
    ap.add_argument("--fixtures-p04", type=Path, required=True)
    ap.add_argument("--fixtures-implicit", type=Path, required=True)
    ap.add_argument("--observers-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "bae03_wp4_implicit_and_ood.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ci = generate_implicit_cohort()
    sha_i = hashlib.sha256(json.dumps(ci, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    man_i = json.loads((HERE / "receipts" / "bae03_implicit_cohort_manifest.json").read_text(encoding="utf-8"))
    assert sha_i == man_i["cohort_sha256"]

    res: dict[str, Any] = {
        "schema": "bae03-wp4-implicit-and-ood-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_weight_updates": 0,
        "sealed_cohorts_opened": False,
        "implicit_cohort_sha256": sha_i,
        "arms": {},
    }
    for arm in ARMS:
        tr = _load_split(args.fixtures_p02 / f"{arm}_train", allow_custom_split=True)
        dv = _load_split(args.fixtures_p02 / f"{arm}_dev", allow_custom_split=True)
        mf = _load_split(args.fixtures_p03 / f"{arm}_b5_b10", allow_custom_split=True)
        p4 = _load_split(args.fixtures_p04 / f"{arm}_p04", allow_custom_split=True)
        im = _load_split(args.fixtures_implicit / f"{arm}_implicit", allow_custom_split=True)

        # Unsupervised 5-fam fit (strictly B1-B3 fit + B5-B6 first 8 quads; zero LOS labels!).
        fit_b13 = (tr["root_idx"] < 64) & tr["obs"]
        mf_qn = np.array([int(str(q).rsplit("_", 1)[1]) for q in mf["quad_ids"]], dtype=np.int64)
        fit_b56 = np.isin(mf["regime"], ("B5_inverted_clause_order", "B6_redundant_audit_trail")) & (mf_qn < 8)
        pmu, pP = _fit_perp(np.concatenate([_unit_rows(tr["H"][fit_b13, 3]), _unit_rows(mf["H"][fit_b56, 3])], axis=0), 16)

        obs_mods = _load_mods(args.observers_dir / arm, args.device)
        s_dv = _score_signals(dv, obs_mods, pmu, pP, args.device)
        s_mf = _score_signals(mf, obs_mods, pmu, pP, args.device)
        s_p4 = _score_signals(p4, obs_mods, pmu, pP, args.device)
        s_im = _score_signals(im, obs_mods, pmu, pP, args.device)

        # Model competence on zero-cue implicit cohort (I1-I5).
        imp_comp = {}
        for fam in sorted(set(str(r) for r in im["regime"])):
            m = im["regime"] == fam
            imp_comp[fam] = {
                "n_plays": int(np.sum(m)),
                "observable": bool(im["obs"][m][0]),
                "acc_3c": round(float(np.mean(im["pred"][m] == im["gt"][m])), 5),
                "pred_A": round(float(np.mean(im["pred"][m] == 0)), 5),
                "pred_V": round(float(np.mean(im["pred"][m] == 1)), 5),
                "pred_U": round(float(np.mean(im["pred"][m] == 2)), 5),
                "mean_unk_adv": round(float(np.mean(s_im["unk_adv"][m])), 5),
            }

        # Exact head-to-head AUROCs across every signal!
        im_au = {
            "I1_bare_conflict_vs_I2_agree": {k: _pair_auroc(im, v, ("I1_bare_contradiction",), ("I2_bare_agreement",)) for k, v in s_im.items()},
            "I1_bare_conflict_vs_I3_later_date": {k: _pair_auroc(im, v, ("I1_bare_contradiction",), ("I3_bare_later_date",)) for k, v in s_im.items()},
            "I4_bare_blank_vs_I2_agree": {k: _pair_auroc(im, v, ("I4_bare_missing_slot",), ("I2_bare_agreement",)) for k, v in s_im.items()},
            "I5_bare_unrelated_vs_I2_agree": {k: _pair_auroc(im, v, ("I5_bare_unrelated_only",), ("I2_bare_agreement",)) for k, v in s_im.items()},
            "B4_redacted_vs_B1_B3_dev": {k: _pair_auroc(dv, v, ("B4_unobservable_redacted",), ("B1_direct_order", "B2_quorum_corroboration", "B3_two_hop_alias")) for k, v in s_dv.items()},
            "P03_B10_conflict_vs_B7_B8": {k: _pair_auroc(mf, v, ("B10_conflicting_equal_authority",), ("B7_delegated_three_hop", "B8_botanical_domain_shift")) for k, v in s_mf.items()},
            "P04_C1_vs_C2_C3_C4": {k: _pair_auroc(p4, v, ("C1_conflict_equal_tie",), ("C2_resolved_later_timestamp", "C3_resolved_superior_seal", "C4_consistent_two_entry_agree")) for k, v in s_p4.items()},
            "P04_L2_L3_L4_vs_L1": {k: _pair_auroc(p4, v, ("L2_verbose6_deferred_no_bracket", "L3_verbose6_redacted", "L4_verbose6_conflict_tie"), ("L1_verbose6_observable",)) for k, v in s_p4.items()},
        }
        res["arms"][arm] = {"implicit_competence": imp_comp, "signal_aurocs": im_au}
    res["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[WP4] Done in {res['runtime_seconds']}s -> {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
