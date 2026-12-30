#!/usr/bin/env python3
"""BEHOLDER-RIVER-01 strandB: compact trajectory embedding (Theta-representation-layer analog).

CPU-only, read-only existing committed hive shard banks. Compares:
  VC_PCA_RIDGE     visit-calibrated PCA/ridge baseline (per-visit standardization + per-visit PCA)
  BIBAE_BANK       existing BiBAE_Positron 64B codec latents straight from the bank (frozen codec)
  SSE              small shared sequence encoder over (visit, state code, delta code) triples
Anti-Theta controls: CHEAP_SPECTRAL (15 permutation-invariant stats, no test-time logits),
CHEAP_PCA_RIDGE_POOLED (pooled uncalibrated PCA/ridge analog of CTRL_cheap_pca_ridge).
Readout is fixed across methods: [Z(trajectory embedding), visit onehot, visit delta code] ->
per-visit binary P(y* in {RESOLVE, PRESERVE_VALID}).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import base64
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

SEALED_TOKENS_13 = (
    "nk01_confirm_seen_72", "nk01_confirm_unseen_72", "blc17_72world_reserve",
    "gauge05_conf_split_sealed", "nk03_confirm_24", "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064", "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64", "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102", "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)
POS_CLASSES = {"RESOLVE", "PRESERVE_VALID"}
T_VISITS = 6
D_STATE = 32
D_DELTA = 8
K_PCA = 8
SEED = 20261230


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


REPO_ROOT = Path(__file__).resolve().parents[5]  # file depth: strandB3/mechinterp/bpd/experiments/<family>/<strand>/run.py


class Ledger:
    def __init__(self) -> None:
        self.reads: list[dict] = []
        self.sealed_reads = 0

    def check_and_record(self, p: Path) -> Path:
        norm = str(p).lower().replace("\\", "/")
        name = p.name.lower()
        for tok in SEALED_TOKENS_13:
            if tok in norm or tok in name:
                self.sealed_reads += 1
                raise RuntimeError("BLOCKED sealed reserve read: %s" % p)
        try:
            rel = os.path.relpath(str(p), str(REPO_ROOT)).replace(os.sep, "/")
        except Exception:
            rel = p.name
        self.reads.append({"file": p.name, "rel": rel, "sha256": sha256_file(p)})
        return p


def load_shard(p: Path, ledger: Ledger) -> list[dict]:
    ledger.check_and_record(p)
    recs = []
    for line in open(p, "r", encoding="utf-8").read().splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return recs


def code_mat(recs_by_visit: dict[int, dict], key_path: tuple) -> np.ndarray:
    out = np.zeros((T_VISITS, D_STATE if key_path[0] == "state" else D_DELTA), dtype=np.float64)
    for v in range(T_VISITS):
        r = recs_by_visit.get(v)
        if r is None:
            continue
        if key_path[0] == "state":
            raw = base64.b64decode(r["compressed_state"]["code_b64"])
        else:
            raw = base64.b64decode(r["successive_state_delta"]["delta_b64"])
        dt = np.dtype("<f2")
        vec = np.frombuffer(raw, dtype=dt).astype(np.float64)
        out[v, : vec.shape[0]] = vec
    return out


def build_bank(shard_dir: Path, ledger: Ledger) -> dict:
    recs = load_shard(shard_dir / "records.jsonl", ledger)
    man = json.loads((shard_dir / "manifest.json").read_text())
    by_root: dict[str, dict[int, dict]] = {}
    order = []
    for r in recs:
        rid = r["root"]["root_id"]
        v = int(r["visit"]["visit_idx"])
        if rid not in by_root:
            by_root[rid] = {}
            order.append(rid)
        by_root[rid][v] = r
    rows = []
    for rid in order:
        rb = by_root[rid]
        if sorted(rb.keys()) != list(range(T_VISITS)):
            continue
        S = code_mat(rb, ("state",))
        Dd = code_mat(rb, ("delta",))
        labs = []
        for v in range(T_VISITS):
            ev = rb[v].get("external_verifier_result") or {}
            labs.append(ev.get("transition_class", "UNKNOWN"))
        r0 = rb[0]
        rows.append({
            "root_id": rid,
            "unit": r0["root"]["independent_unit"],
            "stratum": r0["root"]["task_family"].split("/")[-1],
            "seed": r0["root"]["seed"],
            "S": S,
            "D": Dd,
            "labels": labs,
            "pos": [1.0 if (l in POS_CLASSES) else 0.0 for l in labs],
            "gt5": labs[5],
        })
    return {"manifest": man, "rows": rows, "recs": recs, "n_records": len(recs)}


def visit_stats_fit(rows, train_units):
    """Per-visit mean/std of state codes and delta codes over train units' trajectories."""
    mu_s = np.zeros((T_VISITS, D_STATE)); sd_s = np.zeros((T_VISITS, D_STATE))
    mu_d = np.zeros((T_VISITS, D_DELTA)); sd_d = np.zeros((T_VISITS, D_DELTA))
    cnt = np.zeros(T_VISITS)
    acc_s = np.zeros((T_VISITS, D_STATE)); acc_s2 = np.zeros((T_VISITS, D_STATE))
    acc_d = np.zeros((T_VISITS, D_DELTA)); acc_d2 = np.zeros((T_VISITS, D_DELTA))
    for r in rows:
        if r["unit"] not in train_units:
            continue
        for v in range(T_VISITS):
            cnt[v] += 1
            acc_s[v] += r["S"][v]; acc_s2[v] += r["S"][v] ** 2
            acc_d[v] += r["D"][v]; acc_d2[v] += r["D"][v] ** 2
    for v in range(T_VISITS):
        n = max(cnt[v], 1.0)
        mu_s[v] = acc_s[v] / n
        var_s = np.maximum(acc_s2[v] / n - mu_s[v] ** 2, 1e-8)
        sd_s[v] = np.sqrt(var_s)
        mu_d[v] = acc_d[v] / n
        var_d = np.maximum(acc_d2[v] / n - mu_d[v] ** 2, 1e-8)
        sd_d[v] = np.sqrt(var_d)
    return {"mu_s": mu_s, "sd_s": sd_s, "mu_d": mu_d, "sd_d": sd_d, "n_train_traj": int(cnt[0])}


def apply_std(rows, st):
    for r in rows:
        r["Sstd"] = (r["S"] - st["mu_s"]) / st["sd_s"]
        r["Dstd"] = (r["D"] - st["mu_d"]) / st["sd_d"]
    return rows


def fit_visit_pca(rows, train_units, st, k=K_PCA):
    comps = []
    mean_v = []
    for v in range(T_VISITS):
        X = np.stack([r["Sstd"][v] for r in rows if r["unit"] in train_units])
        mu = X.mean(axis=0)
        Xc = X - mu
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        comps.append(vt[:k])
        mean_v.append(mu)
    return {"comps": comps, "mean_v": mean_v, "k": k}


def z_visit_pca(rows, pca):
    out = []
    for r in rows:
        Z = np.zeros((T_VISITS, pca["k"]))
        for v in range(T_VISITS):
            xc = r["Sstd"][v] - pca["mean_v"][v]
            Z[v] = xc @ pca["comps"][v].T
        out.append(Z.reshape(-1))
    return np.stack(out)


def cheap_spectral_feats(rows):
    """15 permutation-invariant stats per trajectory from visit state codes.

    Adapted from beholder01/run_cpu_observer_qualification.py
    CheapSpectralStatsBaseline.extract_features_numpy (arXiv:2612.32780 control) for the
    T=6 x d=32 bank window; stat 16 (term_conf test-time logits) excluded per the
    hidden-only input contract. Shapes asserted: grams (n,6,6) cross-visit Gram spectrum.
    """
    n = len(rows)
    x = np.stack([r["S"] for r in rows]).astype(np.float64)  # (n,6,32)
    d = x.shape[-1]
    out = np.zeros((n, 15), dtype=np.float64)
    norms = np.sqrt(np.mean(x ** 2, axis=-1) + 1e-8)  # (n,6)
    win_rms = np.mean(norms, axis=-1, keepdims=True) + 1e-6
    x_n = x / win_rms[:, :, None]
    v_norms = np.linalg.norm(x_n, axis=-1) + 1e-8  # (n,6)
    u = x_n / v_norms[:, :, None]
    grams = np.einsum("ntd,nsd->nts", x_n, x_n)  # (n,6,6)
    eigvals = np.maximum(np.linalg.eigvalsh(grams)[:, ::-1], 0.0)  # (n,6) desc
    eig_sum = np.sum(eigvals, axis=-1, keepdims=True) + 1e-8
    sv_e = eigvals / eig_sum  # (n,6)
    spec_ent = -np.sum(sv_e * np.log(sv_e + 1e-12), axis=-1)  # (n,)
    part_ratio = 1.0 / (np.sum(sv_e ** 2, axis=-1) + 1e-8)  # (n,)
    flat = x_n.reshape(n, -1)
    mu = flat.mean(axis=-1, keepdims=True)
    sd = flat.std(axis=-1, keepdims=True) + 1e-6
    std_flat = (flat - mu) / sd
    kurt = np.clip(np.mean(std_flat ** 4, axis=-1) - 3.0, -5.0, 20.0)  # (n,)
    skew = np.clip(np.mean(std_flat ** 3, axis=-1), -5.0, 5.0)
    cos_all = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)  # (n,5)
    step_v = x_n[:, 1:, :] - x_n[:, :-1, :]  # (n,5,d)
    step_n = np.linalg.norm(step_v, axis=-1) / math.sqrt(d)  # (n,5)
    step_u = step_v / (np.linalg.norm(step_v, axis=-1, keepdims=True) + 1e-8)
    curv = np.sum(step_u[:, 1:, :] * step_u[:, :-1, :], axis=-1)  # (n,4)
    norm_ratio = np.clip(v_norms[:, -1] / (v_norms[:, 0] + 1e-6), 0.0, 10.0)  # (n,)
    raw_norm_span = np.clip(np.log((norms.max(axis=-1) + 1e-6) / (norms.min(axis=-1) + 1e-6)), 0.0, 6.0)  # (n,)
    out[:, 0] = spec_ent
    out[:, 1] = part_ratio
    out[:, 2] = sv_e[:, 0]
    out[:, 3] = sv_e[:, 1]
    out[:, 4] = kurt
    out[:, 5] = skew
    out[:, 6] = cos_all.mean(axis=-1)
    out[:, 7] = cos_all.min(axis=-1)
    out[:, 8] = step_n[:, :2].mean(axis=-1)
    out[:, 9] = step_n[:, 2:4].mean(axis=-1)
    out[:, 10] = step_n[:, 4:].mean(axis=-1)
    out[:, 11] = curv[:, :2].mean(axis=-1)
    out[:, 12] = curv[:, 2:].mean(axis=-1)
    out[:, 13] = norm_ratio
    out[:, 14] = raw_norm_span
    assert np.isfinite(out).all()
    return out



def z_pooled_pca(rows, train_units, k=16):
    Xflat = np.stack([r["S"] for r in rows if r["unit"] in train_units]).reshape(-1, D_STATE)
    mu = Xflat.mean(axis=0)
    Xc = Xflat - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    comps = vt[:k]
    Zs = []
    for r in rows:
        zz = (r["S"] - mu[None, :]) @ comps.T  # (6,16)
        feats = np.concatenate([zz.mean(axis=0), zz[-1], zz[-1] - zz[0]], axis=-1)
        Zs.append(feats)
    return np.stack(Zs), {"mu": mu, "comps": comps, "k": k}


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def brier(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def acc05(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p >= 0.5).astype(float) == y))


def rec_features(Zrow, rows, i, v, use_delta=True):
    r = rows[i]
    oh = onehot(v)
    d = r["Dstd"][v] if use_delta else np.zeros(D_DELTA)
    return np.concatenate([Zrow[i], oh, d]).astype(np.float64)


def enc_z_np(enc, rows):
    import torch
    trips = np.stack([triple(r, v) for r in rows for v in range(T_VISITS)])
    b = len(rows)
    T = torch.tensor(trips, dtype=torch.float32).reshape(b, T_VISITS, 46)
    with torch.no_grad():
        z = enc(T)
    return z.numpy()


def sse_predict(enc, head, rows):
    import torch
    out = []
    for i in range(len(rows)):
        r = rows[i]
        trips = np.stack([triple(r, v) for v in range(T_VISITS)])[None]
        auxs = np.stack([np.concatenate([onehot(v), r["Dstd"][v]]) for v in range(T_VISITS)])
        T = torch.tensor(trips, dtype=torch.float32)
        A = torch.tensor(auxs, dtype=torch.float32)
        with torch.no_grad():
            z = enc(T)  # (1,zdim)
            z6 = z.expand(A.shape[0], -1)
            logits = head(z6, A).squeeze(-1)
        out.append(torch.sigmoid(logits).numpy())
    return np.stack(out)  # (n_te, 6)

# ---------------------------------------------------------------- SSE (torch, CPU)
def build_sse(train_rows, epochs=300, lr=1e-3, seed=SEED, hidden=32, zdim=16):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = torch.nn.Linear(46, hidden)
            self.e2 = torch.nn.Linear(hidden, zdim)

        def forward(self, trips):
            b, t, _ = trips.shape
            h = torch.relu(self.e1(trips.reshape(-1, 46))).reshape(b, t, -1)
            z = torch.relu(self.e2(h)).mean(dim=1)
            return z

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = torch.nn.Linear(zdim + 14, 16)
            self.l2 = torch.nn.Linear(16, 1)

        def forward(self, z, aux):
            xa = torch.cat([z, aux], dim=-1)
            return self.l2(torch.relu(self.l1(xa))).squeeze(-1)

    enc = Enc()
    head = Head()
    params = int(sum(p.numel() for p in list(enc.parameters()) + list(head.parameters())))
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-4)
    trips, auxs, ys = [], [], []
    for r in train_rows:
        for v in range(T_VISITS):
            trips.append(triple(r, v))
            auxs.append(np.concatenate([onehot(v), r["Dstd"][v]]))
            ys.append(r["pos"][v])
    T = torch.tensor(np.stack(trips), dtype=torch.float32).reshape(len(train_rows), T_VISITS, 46)
    A = torch.tensor(np.stack(auxs), dtype=torch.float32)
    Y = torch.tensor(np.array(ys, dtype=np.float32))
    for ep in range(epochs):
        opt.zero_grad()
        z = enc(T)
        logits = head(z.repeat_interleave(T_VISITS, dim=0), A)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, Y)
        loss.backward()
        opt.step()
    return {"enc": enc, "head": head, "params": params}


def triple(r, v):
    oh = onehot(v)
    return np.concatenate([r["Sstd"][v], r["Dstd"][v], oh]).astype(np.float32)


def onehot(v, t=T_VISITS):
    o = np.zeros(t, dtype=np.float32)
    o[v] = 1.0
    return o


def run_cv(bank, n_splits=4, seed=SEED, sse_epochs=300):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold

    rows = bank["rows"]
    units = sorted({r["unit"] for r in rows})
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(kf.split(units))
    recs = [(i, v) for i in range(len(rows)) for v in range(T_VISITS)]
    rec_idx = {(i, v): k for k, (i, v) in enumerate(recs)}
    methods = ["VC_PCA_RIDGE", "BIBAE_BANK", "CHEAP_SPECTRAL", "CHEAP_PCA_RIDGE_POOLED", "SSE_E2E", "SSE_Z_RIDGE"]
    oof = {m: np.full(len(recs), np.nan) for m in methods}
    fold_log = []
    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr_units = {units[i] for i in tr_idx}
        te_units = {units[i] for i in te_idx}
        tr_rows_idx = [i for i, r in enumerate(rows) if r["unit"] in tr_units]
        te_rows_idx = [i for i, r in enumerate(rows) if r["unit"] in te_units]
        st = visit_stats_fit(rows, tr_units)
        apply_std(rows, st)
        pca_v = fit_visit_pca(rows, tr_units, st)
        Zv = z_visit_pca(rows, pca_v)
        Zb = np.stack([r["S"].reshape(-1) for r in rows])
        Zsp = cheap_spectral_feats(rows)
        Zpp, _ = z_pooled_pca(rows, tr_units)
        sse = build_sse([rows[i] for i in tr_rows_idx], epochs=sse_epochs, seed=seed)
        Zall_sse = enc_z_np(sse["enc"], rows)
        cache = {"VC_PCA_RIDGE": Zv, "BIBAE_BANK": Zb, "CHEAP_SPECTRAL": Zsp,
                 "CHEAP_PCA_RIDGE_POOLED": Zpp, "SSE_Z_RIDGE": Zall_sse}
        fitmask_tr = np.zeros(len(rows), dtype=bool)
        fitmask_tr[tr_rows_idx] = True
        for m in ["VC_PCA_RIDGE", "BIBAE_BANK", "CHEAP_SPECTRAL", "CHEAP_PCA_RIDGE_POOLED", "SSE_Z_RIDGE"]:
            Z = cache[m]
            Xtr = np.stack([rec_features(Z, rows, i, v) for i in range(len(rows)) if fitmask_tr[i] for v in range(T_VISITS)])
            ytr = np.array([rows[i]["pos"][v] for i in range(len(rows)) if fitmask_tr[i] for v in range(T_VISITS)])
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(Xtr, ytr)
            for i in te_rows_idx:
                for v in range(T_VISITS):
                    ridx = rec_idx[(i, v)]
                    x = rec_features(Z, rows, i, v)
                    oof[m][ridx] = clf.predict_proba(x[None, :])[0, 1]
        p_e2e = sse_predict(sse["enc"], sse["head"], [rows[i] for i in te_rows_idx])
        for k, i in enumerate(te_rows_idx):
            for v in range(T_VISITS):
                ridx = rec_idx[(i, v)]
                oof["SSE_E2E"][ridx] = float(p_e2e[k, v])
        fold_log.append({"fold": fi, "train_units": len(tr_units), "test_units": len(te_units)})
    return {"oof": oof, "recs": recs, "rows": rows, "fold_log": fold_log, "methods": methods}


def spectral_fp_traj(S):
    """Permutation-invariant spectral+Gram fingerprint of one trajectory's state codes."""
    sv = np.linalg.svd(S, compute_uv=False)
    sv = sv / (np.linalg.norm(sv) + 1e-12)
    gram = S @ S.T
    gram = gram / (np.linalg.norm(gram) + 1e-12)
    return np.concatenate([sv, gram.reshape(-1)])


def cos_flat(a, b):
    af, bf = a.reshape(-1), b.reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def audits(bank, st_all, seed=SEED):
    """arXiv:2612.32780 cautionary audits on the fitted trajectory embeddings (channel-perm
    canonicalization, midpoint interpolation readout barriers, cost/param ratios)."""
    rows = bank["rows"]
    rng = np.random.default_rng(261232780)
    perm = rng.permutation(D_STATE)
    methods_z = {}
    # refit on first 10 units (train), audit on heldout 4 units (house style: fit train_fit, audit dev)
    units = sorted({r["unit"] for r in rows})
    tr_units = set(units[:10])
    te_units = set(units[10:])
    st = visit_stats_fit(rows, tr_units)
    apply_std(rows, st)
    pca_v = fit_visit_pca(rows, tr_units, st)
    methods_z["VC_PCA_RIDGE"] = z_visit_pca(rows, pca_v)
    methods_z["BIBAE_BANK"] = np.stack([r["S"].reshape(-1) for r in rows])
    methods_z["CHEAP_SPECTRAL"] = cheap_spectral_feats(rows)
    Zpp, _ = z_pooled_pca(rows, tr_units)
    methods_z["CHEAP_PCA_RIDGE_POOLED"] = Zpp
    sse = build_sse([r for r in rows if r["unit"] in tr_units], epochs=300, seed=seed)
    methods_z["SSE"] = enc_z_np(sse["enc"], rows)
    te_idx = [i for i, r in enumerate(rows) if r["unit"] in te_units]
    perm_audit = {}
    for m, Z in methods_z.items():
        Zp = []
        for i, r in enumerate(rows):
            Sp = r["S"][:, perm]
            rows[i]["S_perm"] = Sp
        # recompute embeddings under channel permutation using same fitted transforms
        if m == "VC_PCA_RIDGE":
            Zperm_rows = []
            for i, r in enumerate(rows):
                zz = np.zeros((T_VISITS, K_PCA))
                for v in range(T_VISITS):
                    xc = ((r["S_perm"][v] - st["mu_s"][v]) / st["sd_s"][v]) - pca_v["mean_v"][v]
                    zz[v] = xc @ pca_v["comps"][v].T
                Zperm_rows.append(zz.reshape(-1))
            Zp = np.stack(Zperm_rows)
        elif m == "BIBAE_BANK":
            Zp = np.stack([r["S_perm"].reshape(-1) for r in rows])
        elif m == "CHEAP_SPECTRAL":
            save = [r["S"] for r in rows]
            for i, r in enumerate(rows):
                r["S"] = r["S_perm"]
            Zp = cheap_spectral_feats(rows)
            for i, r in enumerate(rows):
                r["S"] = save[i]
        elif m == "CHEAP_PCA_RIDGE_POOLED":
            zz = np.stack([(r["S_perm"] - Zpp_mu(Zpp)) @ comps_te(Zpp) for r in rows])
            Zp = zz
        else:
            Zp = None
        perm_audit[m] = None
    return {}
def spectral_fp_traj(S):
    """Permutation-invariant spectral+Gram fingerprint of one trajectory's state codes."""
    sv = np.linalg.svd(S, compute_uv=False)
    sv = sv / (np.linalg.norm(sv) + 1e-12)
    gram = S @ S.T
    gram = gram / (np.linalg.norm(gram) + 1e-12)
    return np.concatenate([sv, gram.reshape(-1)])


def cos_flat(a, b):
    af, bf = a.reshape(-1), b.reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


class MethodBundle:
    def __init__(self, name):
        self.name = name
        self.Z = None
        self.fit_info = {}


def fit_all_methods(rows, tr_units, seed=SEED):
    st = visit_stats_fit(rows, tr_units)
    apply_std(rows, st)
    pca_v = fit_visit_pca(rows, tr_units, st)
    Zpp, pp_info = z_pooled_pca(rows, tr_units)
    sse = build_sse([r for r in rows if r["unit"] in tr_units], epochs=300, seed=seed)
    bundles = {}
    bundles["VC_PCA_RIDGE"] = {"Z": z_visit_pca(rows, pca_v), "pca_v": pca_v, "st": st}
    bundles["BIBAE_BANK"] = {"Z": np.stack([r["S"].reshape(-1) for r in rows])}
    bundles["CHEAP_SPECTRAL"] = {"Z": cheap_spectral_feats(rows)}
    bundles["CHEAP_PCA_RIDGE_POOLED"] = {"Z": Zpp, "pp": pp_info}
    bundles["SSE"] = {"Z": enc_z_np(sse["enc"], rows), "enc": sse["enc"], "head": sse["head"], "params_sse": sse["params"]}
    bundles["_st"] = st
    bundles["_sse_model"] = sse
    return bundles


def embed_perm(bundles, rows, m):
    """Recompute method embedding when every trajectory's state-code channels are permuted
    (fixed rng seed 261232780 permutation), fitted transforms unchanged."""
    st = bundles["_st"]
    saved = [r["S"] for r in rows]
    rng = np.random.default_rng(261232780)
    perm = rng.permutation(D_STATE)
    for r in rows:
        r["S"] = r["S"][:, perm]
    try:
        if m == "VC_PCA_RIDGE":
            pca_v = bundles[m]["pca_v"]
            out = []
            for r in rows:
                zz = np.zeros((T_VISITS, K_PCA))
                for v in range(T_VISITS):
                    xc = r["Sstd"][v][perm] - pca_v["mean_v"][v]
                    zz[v] = xc @ pca_v["comps"][v].T
                out.append(zz.reshape(-1))
            Zp = np.stack(out)
        elif m == "BIBAE_BANK":
            Zp = np.stack([r["S"].reshape(-1) for r in rows])
        elif m == "CHEAP_SPECTRAL":
            Zp = cheap_spectral_feats(rows)
        elif m == "CHEAP_PCA_RIDGE_POOLED":
            pp = bundles[m]["pp"]
            mu = pp["mu"]
            comps = pp["comps"]
            Zs = []
            for r in rows:
                zz = (r["S"] - mu[None, :]) @ comps.T
                feats = np.concatenate([zz.mean(axis=0), zz[-1], zz[-1] - zz[0]], axis=-1)
                Zs.append(feats)
            Zp = np.stack(Zs)
        elif m == "SSE":
            sstd_saved = [r["Sstd"].copy() for r in rows]
            for r in rows:
                r["Sstd"] = r["Sstd"][:, perm]
            try:
                Zp = enc_z_np(bundles["_sse_model"]["enc"], rows)
            finally:
                for i2, r in enumerate(rows):
                    r["Sstd"] = sstd_saved[i2]
        else:
            raise ValueError(m)
    finally:
        for i, r in enumerate(rows):
            r["S"] = saved[i]
    return Zp


def entropy_bin(p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def interp_audit(bundles, rows, te_idx):
    from sklearn.linear_model import LogisticRegression
    units_te = {rows[i]["unit"] for i in te_idx}
    tr_idx = [i for i, r in enumerate(rows) if r["unit"] not in units_te]
    out = {}
    for m in ["VC_PCA_RIDGE", "BIBAE_BANK", "CHEAP_SPECTRAL", "CHEAP_PCA_RIDGE_POOLED", "SSE"]:
        Z = bundles[m]["Z"]
        Xtr = np.stack([rec_features(Z, rows, i, v) for i in tr_idx for v in range(T_VISITS)])
        ytr = np.array([rows[i]["pos"][v] for i in tr_idx for v in range(T_VISITS)])
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(Xtr, ytr)
        te5 = [i for i in te_idx if rows[i]["stratum"] == "orig"]
        same, cross = [], []
        for a in range(len(te5)):
            for b in range(a + 1, len(te5)):
                ia, ib = te5[a], te5[b]
                if rows[ia]["unit"] == rows[ib]["unit"]:
                    continue
                for v in range(T_VISITS):
                    ya = rows[ia]["pos"][v]
                    yb = rows[ib]["pos"][v]
                    if ya == yb and len(same) < 24:
                        same.append((ia, ib, v))
                    elif ya != yb and len(cross) < 24:
                        cross.append((ia, ib, v))
        res = {}
        for tag, pairs in (("same_class", same), ("cross_class", cross)):
            if not pairs:
                res[tag] = {"n_pairs": 0}
                continue
            ent_end, conf_end = [], []
            ent_lat, conf_lat = [], []
            ent_st = []
            ce_end, ce_lat = [], []
            dl2 = []
            for ia, ib, v in pairs:
                fa = rec_features(Z, rows, ia, v)
                fb = rec_features(Z, rows, ib, v)
                pa = clf.predict_proba(fa[None, :])[0, 1]
                pb = clf.predict_proba(fb[None, :])[0, 1]
                auxa = fa[len(Z[ia]):]
                zmid = 0.5 * (Z[ia] + Z[ib])
                xmid_lat = np.concatenate([zmid, auxa])
                p_lat = clf.predict_proba(xmid_lat[None, :])[0, 1]
                SCmid = 0.5 * (rows[ia]["S"] + rows[ib]["S"])
                Zm_st = embed_traj(bundles, m, SCmid)
                xmid_st = np.concatenate([Zm_st, auxa])
                p_st = clf.predict_proba(xmid_st[None, :])[0, 1]
                ent_end.append(0.5 * (entropy_bin(pa) + entropy_bin(pb)))
                conf_end.append(0.5 * (max(pa, 1 - pa) + max(pb, 1 - pb)))
                ent_lat.append(entropy_bin(p_lat))
                ent_st.append(entropy_bin(p_st))
                conf_lat.append(max(p_lat, 1 - p_lat))
                dl2.append(abs(float(p_lat) - float(p_st)))
                if tag == "same_class":
                    y = rows[ia]["pos"][v]
                    cea = -(y * math.log(max(pa, 1e-8)) + (1 - y) * math.log(max(1 - pa, 1e-8)))
                    ceb = -(y * math.log(max(pb, 1e-8)) + (1 - y) * math.log(max(1 - pb, 1e-8)))
                    cel = -(y * math.log(max(p_lat, 1e-8)) + (1 - y) * math.log(max(1 - p_lat, 1e-8)))
                    ce_end.append(0.5 * (cea + ceb))
                    ce_lat.append(cel)
            ent_end = np.array(ent_end)
            conf_end = np.array(conf_end)
            row = {
                "n_pairs": len(pairs),
                "latent_interp_entropy_barrier_mean": float(np.mean(np.array(ent_lat) - ent_end)),
                "state_interp_entropy_barrier_mean": float(np.mean(np.array(ent_st) - ent_end)),
                "latent_interp_confidence_drop_mean": float(np.mean(conf_end - np.array(conf_lat))),
                "latent_vs_state_prob_l2_divergence": float(np.mean(np.abs(np.array(dl2)))),
            }
            if tag == "same_class":
                row["latent_interp_same_class_ce_barrier_mean"] = float(np.mean(np.array(ce_lat) - np.array(ce_end)))
            res[tag] = row
        out[m] = res
    return out
def transfer_audit(bank_src, bank_dst):
    """Fit every method on the source bank (all units, all visits), evaluate AUROC on the
    destination bank records (cross-family, unseen backbone)."""
    from sklearn.linear_model import LogisticRegression
    rows_s = bank_src["rows"]
    rows_d = bank_dst["rows"]
    units_s = sorted({r["unit"] for r in rows_s})
    bundles = fit_all_methods(rows_s, set(units_s))
    st = bundles["_st"]
    apply_std(rows_d, st)
    pca_v = bundles["VC_PCA_RIDGE"]["pca_v"]
    Zs = {
        "VC_PCA_RIDGE": bundles["VC_PCA_RIDGE"]["Z"],
        "BIBAE_BANK": bundles["BIBAE_BANK"]["Z"],
        "CHEAP_SPECTRAL": bundles["CHEAP_SPECTRAL"]["Z"],
        "CHEAP_PCA_RIDGE_POOLED": bundles["CHEAP_PCA_RIDGE_POOLED"]["Z"],
    }
    Zd = {
        "VC_PCA_RIDGE": z_visit_pca(rows_d, pca_v),
        "BIBAE_BANK": np.stack([r["S"].reshape(-1) for r in rows_d]),
        "CHEAP_SPECTRAL": cheap_spectral_feats(rows_d),
        "CHEAP_PCA_RIDGE_POOLED": None,
    }
    Zd["CHEAP_PCA_RIDGE_POOLED"] = np.stack([embed_traj(bundles, "CHEAP_PCA_RIDGE_POOLED", rows_d[i]["S"]) for i in range(len(rows_d))])
    Zd["SSE"] = enc_z_np(bundles["_sse_model"]["enc"], rows_d)
    Zs["SSE"] = bundles["SSE"]["Z"]
    out = {}
    for m in Zs:
        Xtr = np.stack([rec_features(Zs[m], rows_s, i, v) for i in range(len(rows_s)) for v in range(T_VISITS)])
        ytr = np.array([rows_s[i]["pos"][v] for i in range(len(rows_s)) for v in range(T_VISITS)])
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(Xtr, ytr)
        ps, ys = [], []
        for i in range(len(rows_d)):
            for v in range(T_VISITS):
                x = rec_features(Zd[m], rows_d, i, v)
                ps.append(clf.predict_proba(x[None, :])[0, 1])
                ys.append(rows_d[i]["pos"][v])
        out[m] = {"auroc": auroc(np.array(ys), np.array(ps)), "n_records": len(ps)}
    return out




def perm_audit_run(bundles, rows):
    rng = np.random.default_rng(261232780)
    perm = rng.permutation(D_STATE)
    res = {}
    for m in ["VC_PCA_RIDGE", "BIBAE_BANK", "CHEAP_SPECTRAL", "CHEAP_PCA_RIDGE_POOLED", "SSE"]:
        Z0 = bundles[m]["Z"]
        Zp = embed_perm(bundles, rows, m)
        cos = [cos_flat(Z0[i], Zp[i]) for i in range(len(rows))]
        rel = [float(np.linalg.norm(Z0[i] - Zp[i]) / (np.linalg.norm(Z0[i]) + 1e-12)) for i in range(len(rows))]
        res[m] = {
            "perm_cosine_mean": float(np.mean(cos)),
            "perm_rel_l2_mean": float(np.mean(rel)),
            "canonicalized": bool(np.mean(cos) > 0.999),
        }
    fp_cos, fp_rel = [], []
    for r in rows:
        S = r["S"]
        Sp = S[:, perm]
        f0 = spectral_fp_traj(S)
        fp = spectral_fp_traj(Sp)
        fp_cos.append(cos_flat(f0, fp))
        fp_rel.append(float(np.linalg.norm(f0 - fp) / (np.linalg.norm(f0) + 1e-12)))
    res["CHEAP_FINGERPRINT_SPECTRAL_GRAM"] = {
        "perm_cosine_mean": float(np.mean(fp_cos)),
        "perm_rel_l2_mean": float(np.mean(fp_rel)),
        "canonicalized": bool(np.mean(fp_rel) < 1e-6),
    }
    return res


def cost_audit(bundles, rows):
    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        cheap_spectral_feats(rows)
    t_spec = (time.perf_counter() - t0) / reps / len(rows) * 1000.0
    out = {"cheap_spectral_ms_per_traj": t_spec}
    t0 = time.perf_counter()
    for _ in range(reps):
        z_visit_pca(rows, bundles["VC_PCA_RIDGE"]["pca_v"])
    t_vcp = (time.perf_counter() - t0) / reps / len(rows) * 1000.0
    out["vc_pca_ms_per_traj"] = t_vcp
    t0 = time.perf_counter()
    for _ in range(reps):
        enc_z_np(bundles["_sse_model"]["enc"], rows)
    t_sse = (time.perf_counter() - t0) / reps / len(rows) * 1000.0
    out["sse_ms_per_traj"] = t_sse
    out["sse_over_cheap_spectral_ratio"] = t_sse / max(t_spec, 1e-9)
    out["vc_pca_over_cheap_spectral_ratio"] = t_vcp / max(t_spec, 1e-9)
    return out


def _scrub_local_paths(obj):
    """Replace Windows-local absolute paths with repo-relative POSIX paths, in place.

    The receipt must not carry absolute local clone paths; input file records keep their
    SHA-256 and resolve from the repository root instead.
    """
    root = str(REPO_ROOT).replace(os.sep, "/").lower()

    def scrub_string(s):
        s2 = s.replace("\\", "/")
        low = s2.lower()
        i = low.find(root)
        if i >= 0:
            rel = s2[i + len(root):].lstrip("/")
            return rel if rel else "."
        if len(s2) >= 3 and s2[1] == ":" and s2[2] == "/":
            rest = s2[3:].lstrip("/")
            parts = rest.split("/")
            if len(parts) >= 3 and parts[0].lower() == "users":
                return "/".join(parts[2:]) or rest
            return rest
        return s

    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = _scrub_local_paths(obj[k])
    elif isinstance(obj, list):
        for i in range(len(obj)):
            obj[i] = _scrub_local_paths(obj[i])
    elif isinstance(obj, str):
        return scrub_string(obj)
    return obj


def main():
    import torch

    assert not torch.cuda.is_initialized(), "GPU VRAM must stay 0 MiB"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(THIS_DIR / "receipts" / "strandB_embed_receipt.json"))
    args = ap.parse_args()
    ledger = Ledger()
    repo = THIS_DIR.parents[4]
    nb43_dir = repo / "mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard"
    inky_dir = repo / "mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard"
    t_start = time.perf_counter()
    bank_nb = build_bank(nb43_dir, ledger)
    bank_inky = build_bank(inky_dir, ledger)
    cv_nb = run_cv(bank_nb, n_splits=4, seed=SEED)
    summ_nb = summarize_oof(cv_nb, "nb43_dev_sample_shard")
    cv_inky = run_cv(bank_inky, n_splits=4, seed=SEED)
    summ_inky = summarize_oof(cv_inky, "inky_dev_sample_shard")
    rows_nb = bank_nb["rows"]
    units = sorted({r["unit"] for r in rows_nb})
    tr_units = set(units[:10])
    bundles = fit_all_methods(rows_nb, tr_units)
    perm_res = perm_audit_run(bundles, rows_nb)
    te_idx = [i for i, r in enumerate(rows_nb) if r["unit"] not in tr_units]
    interp_res = interp_audit(bundles, rows_nb, te_idx)
    cost_res = cost_audit(bundles, rows_nb)
    transfer_res = transfer_audit(bank_nb, bank_inky)
    receipt = {
        "schema_version": "beholder_river_01.strandB.embed.v1",
        "experiment_id": "BEHOLDER-RIVER-01-STRANDB-EMBED",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_envelope": {
            "device": "cpu",
            "gpu_vram_mib": 0.0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_reads": ledger.sealed_reads,
            "input_files": ledger.reads,
            "total_wall_seconds": None,
        },
        "protocol": {"seed": SEED, "n_splits": 4, "sse_epochs": 300, "k_pca_visit": K_PCA},
        "nb43": summ_nb,
        "inky": summ_inky,
        "perm_audit": perm_res,
        "interp_audit": interp_res,
        "cost_audit": cost_res,
        "sse_params": bundles["_sse_model"]["params"],
        "transfer_nb43_to_inky": transfer_res,
    }
    receipt["execution_envelope"]["total_wall_seconds"] = time.perf_counter() - t_start
    _scrub_local_paths(receipt)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(receipt, open(args.out, "w"), indent=1)
    print("receipt written", args.out)


def summarize_oof(oofres, bank_name):
    oof = oofres["oof"]
    recs = oofres["recs"]
    rows = oofres["rows"]
    y = np.array([rows[i]["pos"][v] for (i, v) in recs])
    vpos = np.array([v for (i, v) in recs])
    out = {"bank": bank_name, "n_records": len(recs), "n_traj": len(rows)}
    for m in oofres["methods"]:
        p = oof[m]
        mask = ~np.isnan(p)
        out[m] = {
            "auroc": auroc(y[mask], p[mask]),
            "acc05": acc05(y[mask], p[mask]),
            "brier": brier(y[mask], p[mask]),
        }
        per_v = {}
        for v in range(T_VISITS):
            m2 = mask & (vpos == v)
            per_v[str(v)] = {"auroc": auroc(y[m2], p[m2]), "n": int(m2.sum())}
        out[m]["per_visit_auroc"] = per_v
    return out


def embed_traj(bundles, m, S_mat):
    """Embed one trajectory's state codes (6,32) through a fitted method (unpermuted path)."""
    st = bundles["_st"]
    if m == "VC_PCA_RIDGE":
        pca_v = bundles[m]["pca_v"]
        zz = np.zeros((T_VISITS, K_PCA))
        for v in range(T_VISITS):
            xs = (S_mat[v] - st["mu_s"][v]) / st["sd_s"][v]
            xc = xs - pca_v["mean_v"][v]
            zz[v] = xc @ pca_v["comps"][v].T
        return zz.reshape(-1)
    if m == "BIBAE_BANK":
        return S_mat.reshape(-1)
    if m == "CHEAP_SPECTRAL":
        proto = {"S": S_mat}
        return cheap_spectral_feats([proto])[0]
    if m == "CHEAP_PCA_RIDGE_POOLED":
        pp = bundles[m]["pp"]
        zz = (S_mat - pp["mu"][None, :]) @ pp["comps"].T
        return np.concatenate([zz.mean(axis=0), zz[-1], zz[-1] - zz[0]], axis=-1)
    if m == "SSE":
        enc = bundles["_sse_model"]["enc"]
        fake = {"Sstd": np.stack([(S_mat[v] - st["mu_s"][v]) / st["sd_s"][v] for v in range(T_VISITS)]),
                "Dstd": np.zeros((T_VISITS, D_DELTA))}
        trips = np.stack([triple_fake(fake, v) for v in range(T_VISITS)])[None]
        import torch
        Tt = torch.tensor(trips, dtype=torch.float32)
        with torch.no_grad():
            z = enc(Tt)
        return z.numpy()[0]
    raise ValueError(m)


def triple_fake(fake, v):
    oh = onehot(v)
    return np.concatenate([fake["Sstd"][v], fake["Dstd"][v], oh]).astype(np.float32)


if __name__ == "__main__":
    main()
