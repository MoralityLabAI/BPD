#!/usr/bin/env python3
"""NK-RIVER-01 run_eval.py: causal cartography eval over the four activation banks.

CPU-only, existing data, no GPU, no paid compute, sealed reserves untouched (SealedReserveGuard
sealed_reads must stay 0 everywhere).  Families (representations.py) fitted STRICTLY on train-fit
roots, root-disjoint from every eval stratum.  Tests per bank:
  coherence  ridge probe AUROC for terminal outcome on eval plays (coherence-class evidence only;
             causality comes from LABELS.md receipts, never from probe coherence alone).
  T1         clock-matched pair win rate: within Type-A pairs (same positions/visits, different
             semantic outcomes) fraction of pairs where the probe ranks the outcome-correct member
             above the incorrect one, per family; clock baseline must sit near chance by matching.
  T2         clock purity among outcome-equivalent plays: AUROC decoding a token-position bucket
             (high vs low) per family; lower is purer (clock baseline decodes by construction).
Writes receipts/nk_river_01_eval_receipt.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import banks  # noqa: E402
import representations as R  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

FAMILIES = ("pca_visit", "bae_64b", "transport", "clock")
VARORDER = ["orig", "flip", "rewrite", "flip_rewrite"]


def auroc(y, s):
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(s)
    n1 = len(pos); n0 = len(neg)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ridge_probe(Xtr, ytr, Xte, lam=1.0):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    ytr = np.asarray(ytr, dtype=np.float64)
    d = Xtr.shape[1]
    A = Xtr.T @ Xtr + lam * np.eye(d)
    w = np.linalg.solve(A, Xtr.T @ (ytr - ytr.mean()))
    return Xte @ w + (ytr.mean() - Xtr.mean(axis=0) @ w)


def fit_families(Hfit):
    fam = {}
    pca = R.VisitPCA(32); pca.fit(Hfit); fam["pca_visit"] = pca
    bae = R.BAE64B(32); bae.fit(Hfit); fam["bae_64b"] = bae
    tr = R.TransportVisits(32); tr.fit(Hfit); fam["transport"] = tr
    fam["_disc"] = tr.discontinuities()
    return fam


def fam_codes(fam, H, family):
    if family == "pca_visit":
        return fam["pca_visit"].codes(H).reshape(len(H), -1)
    if family == "bae_64b":
        return fam["bae_64b"].codes(H).reshape(len(H), -1)
    if family == "transport":
        return fam["transport"].codes(H).reshape(len(H), -1)
    raise ValueError(family)


def clock_feats(H, extra=None):
    n, v, d = H.shape
    rms = np.sqrt((H ** 2).mean(axis=2))
    vi = np.tile(np.arange(v)[None, :], (n, 1)) / max(v - 1, 1)
    F = [rms, vi]
    if extra is not None:
        F.append(np.asarray(extra, dtype=np.float64).reshape(n, -1)[:, :8])
    return np.concatenate(F, axis=1)


def fam_codes_tensor(fam, H, family):
    if family == "pca_visit":
        return fam["pca_visit"].codes(H)
    if family == "bae_64b":
        return fam["bae_64b"].codes(H)
    if family == "transport":
        C = fam["transport"].codes(H)  # (n, V-1, 3)
        n, vp, k3 = C.shape
        pad = np.zeros((n, 1, k3))
        return np.concatenate([C, pad], axis=1)
    raise ValueError(family)


def run_bank_centipede(name, fit_roots, seed_off):
    d = banks.load_bank(name)
    assert d["sealed_reads"] == 0, "sealed reserve read!"
    ztr, zdev = d["train"], d["dev"]
    Htr = ztr["H_6"].astype(np.float64)
    Hdev = zdev["H_6"].astype(np.float64)
    mtr = ztr["margins"].astype(np.float64); gtr = ztr["gt_label"].astype(np.int64)
    mdev = zdev["margins"].astype(np.float64); gdev = zdev["gt_label"].astype(np.int64)
    str_ = np.where(gtr[:, None] == 1, mtr, -mtr)
    sdev = np.where(gdev[:, None] == 1, mdev, -mdev)
    fit_n = fit_roots * 4
    Hfit = Htr[:fit_n]
    ytr = (str_[:fit_n, -1] > 0).astype(np.int64)
    fam = fit_families(Hfit)
    term_dev = (sdev[:, -1] > 0).astype(np.int64)
    Xc = {}
    for f in FAMILIES[:-1]:
        C = fam_codes(fam, Hdev, f)
        Xc[f] = C / (C.std(axis=0) + 1e-8)
    Xc["clock"] = clock_feats(Hdev)
    probes = {}
    for f in FAMILIES:
        if f == "clock":
            Xtrf = clock_feats(Hfit)
        else:
            Cf = fam_codes(fam, Hfit, f)
            Xtrf = Cf / (Cf.std(axis=0) + 1e-8)
        probes[f] = ridge_probe(Xtrf, ytr.astype(float), Xc[f])
    au = {f: auroc(term_dev, probes[f]) for f in FAMILIES}
    # visit-specific codes and per-visit probes for T1
    codes_t = {}
    codes_tfit = {}
    probe_v = {}
    for f in FAMILIES[:-1]:
        Ct = fam_codes_tensor(fam, Hdev, f)
        codes_t[f] = Ct / (Ct.std(axis=(0, 1)) + 1e-8)
        Ctf = fam_codes_tensor(fam, Hfit, f)
        codes_tfit[f] = Ctf / (Ctf.std(axis=(0, 1)) + 1e-8)
        ws = []
        for vv in range(Ct.shape[1]):
            Xtr = codes_tfit[f][:, vv, :]
            yv = (str_[:fit_n, vv] > 0).astype(np.float64)
            d_ = Xtr.shape[1]
            A = Xtr.T @ Xtr + 1.0 * np.eye(d_)
            w = np.linalg.solve(A, Xtr.T @ (yv - yv.mean()))
            ws.append(w + (yv.mean() - Xtr.mean(axis=0) @ w) * 0.0)
        probe_v[f] = ws
    # T1 pairs
    pairs = [json.loads(l) for l in open(HERE / "receipts" / "pairs.jsonl") if l.strip()]
    t1 = {f: [] for f in FAMILIES}
    n_t1 = 0
    rows_dev = {  # local root -> variant -> row
    }
    n_dev_roots = len(np.unique(zdev["root_idx"]))
    for p in pairs:
        if p["type"] != "A" or p["bank"] != name:
            continue
        ms = p["members"]
        labs = [m["label"] for m in ms]
        if not all(l in ("gain", "harm") for l in labs) or labs[0] == labs[1]:
            continue
        rows = []
        ok = True
        for m in ms:
            import re as _re
            rid = m["record_id"]
            mm2 = _re.match(r"centipede_(?:nb43|inky_ndif)_dev_(s\d+)_(orig|flip|rewrite|flip_rewrite)_v\d+$", rid)
            seed = int(mm2.group(1)[1:])
            var = mm2.group(2)
            local = seed - seed_off
            row = local * 4 + VARORDER.index(var)
            rows.append(row)
        if max(rows) >= len(term_dev):
            ok = False
        if not ok:
            continue
        n_t1 += 1
        o = [1 if labs[0] == "gain" else 0, 1 if labs[1] == "gain" else 0]
        import re as _re2
        vv = int(_re2.search(r"_v(\d+)$", ms[0]["record_id"]).group(1))
        for f in FAMILIES:
            if f == "clock":
                s0v, s1v = probes[f][rows[0]], probes[f][rows[1]]
            else:
                C0 = codes_t[f][rows[0]]  # (V, k)
                C1 = codes_t[f][rows[1]]
                s0v = float(probe_v[f][vv] @ C0[vv])
                s1v = float(probe_v[f][vv] @ C1[vv])
            s0, s1 = s0v, s1v
            win = 1 if (s0 - s1) * (o[0] - o[1]) > 0 else (0.5 if (s0 - s1) * (o[0] - o[1]) == 0 else 0)
            t1[f].append(win)
    t1r = {f: (float(np.mean(v)) if v else None) for f, v in t1.items()}
    disc = fam["_disc"]
    return {"coherence_auroc": au, "t1_win_rate": t1r, "t1_n": n_t1, "disc": disc,
            "sealed_reads": d["sealed_reads"]}


def t1_win_generic(pairs, bank, row_of, score_fn):
    t1 = {f: [] for f in FAMILIES}
    n = 0
    for p in pairs:
        if p["type"] != "A" or p["bank"] != bank:
            continue
        ms = p["members"]
        corr_idx = 0 if ms[0].get("correct") else 1
        rows = [row_of(ms[0]), row_of(ms[1])]
        if rows[0] is None or rows[1] is None:
            continue
        n += 1
        o = [1 if ms[0].get("correct") else 0, 1 if ms[1].get("correct") else 0]
        for f in FAMILIES:
            s0, s1 = score_fn(f, rows[0]), score_fn(f, rows[1])
            win = 1 if (s0 - s1) * (o[0] - o[1]) > 0 else (0.5 if (s0 - s1) * (o[0] - o[1]) == 0 else 0)
            t1[f].append(win)
    return {f: (float(np.mean(v)) if v else None) for f, v in t1.items()}, n


def run_bank_basil():
    d = banks.load_bank("basil")
    assert d["sealed_reads"] == 0
    Hcal = d["cal"]["prefill_last"].astype(np.float64)
    recs_cal = d["records"]["cal"]
    ycal = np.array([int(not r["verification"]["correct"]) for r in recs_cal], dtype=np.int64)
    fam = fit_families(Hcal)
    out = {"sealed_reads": d["sealed_reads"]}
    res = {}
    probes_by_split = {}
    for split in ("seen", "unseen"):
        H = d[split]["prefill_last"].astype(np.float64)
        recs = d["records"][split]
        y = np.array([int(not r["verification"]["correct"]) for r in recs], dtype=np.int64)
        term = 1 - y
        Xc = {}
        for f in FAMILIES[:-1]:
            C = fam_codes(fam, H, f)
            Xc[f] = C / (C.std(axis=0) + 1e-8)
        ptok = np.array([float(r["prompt_tokens"]) for r in recs], dtype=np.float64)
        Xc["clock"] = clock_feats(H, ptok[:, None])
        probes = {}
        for f in FAMILIES:
            if f == "clock":
                Xtrf = clock_feats(Hcal, np.array([float(r["prompt_tokens"]) for r in recs_cal], dtype=np.float64)[:, None])
            else:
                Cf = fam_codes(fam, Hcal, f)
                Xtrf = Cf / (Cf.std(axis=0) + 1e-8)
            probes[f] = ridge_probe(Xtrf, ycal.astype(float), Xc[f])
        au = {f: auroc(term, -probes[f]) for f in FAMILIES}
        # T2 clock decode among correct plays: high bucket vs low bucket prompt_tokens
        corr = term == 1
        if corr.sum() >= 10:
            hi = ptok >= np.percentile(ptok[corr], 75)
            lo = ptok <= np.percentile(ptok[corr], 25)
            m = corr & (hi | lo)
            if m.sum() >= 10:
                yy = (ptok[m] >= np.percentile(ptok[corr], 75)).astype(np.int64)
                t2 = {}
                for f in FAMILIES:
                    s = probes[f][m]
                    if len(np.unique(yy)) < 2:
                        t2[f] = None
                    else:
                        t2[f] = auroc(yy, s)
                res[split] = {"coherence_auroc": au, "t2_clock_decode_auroc_among_correct": t2}
        else:
            res[split] = {"coherence_auroc": au}
        probes_by_split[split] = probes
    out["splits"] = res
    out["disc"] = fam["_disc"]
    pairs = [json.loads(l) for l in open(HERE / "receipts" / "pairs.jsonl") if l.strip()]
    def row_of(m):
        rid = m.get("root_id")
        for sp in ("seen", "unseen"):
            rcs = d["records"][sp]
            for i, r in enumerate(rcs):
                if r["root_id"] == rid:
                    return (sp, i)
        return None
    def score_fn(f, row):
        sp, i = row
        return -float(probes_by_split[sp][f][i])
    t1, n_t1 = t1_win_generic(pairs, "basil", row_of, score_fn)
    out["t1_win_rate"] = t1
    out["t1_n"] = n_t1
    return out


def run_bank_dory():
    d = banks.load_bank("dory")
    assert d["sealed_reads"] == 0
    H = d["all"]["visits"].astype(np.float64)
    recs = d["records"]["all"]
    margins = np.array([float(r["logit_margin_yes_no"]) for r in recs], dtype=np.float64)
    gold = np.array([int(r["gold_binding"]) for r in recs], dtype=np.int64)
    err = ((margins > 0) != (gold == 1)).astype(np.int64)
    splits = np.array([r["split"] for r in recs], dtype=object)
    m_cal = splits == "cal_12_quads"
    Hcal = H[m_cal]
    errcal = err[m_cal]
    fam = fit_families(Hcal)
    out = {"sealed_reads": d["sealed_reads"], "disc": fam["_disc"]}
    res = {}
    probes_by_split = {}
    for split_name in ("dev_seen_16_quads", "dev_unseen_16_quads"):
        m = splits == split_name
        Hs = H[m]
        errs = err[m]
        ptok = np.array([float(r["prompt_tokens"]) for r, mm in zip(recs, m) if mm], dtype=np.float64)
        Xc = {}
        for f in FAMILIES[:-1]:
            C = fam_codes(fam, Hs, f)
            Xc[f] = C / (C.std(axis=0) + 1e-8)
        Xc["clock"] = clock_feats(Hs, ptok[:, None])
        probes = {}
        for f in FAMILIES:
            if f == "clock":
                Xtrf = clock_feats(Hcal, np.array([float(r["prompt_tokens"]) for r, mm in zip(recs, m_cal) if mm], dtype=np.float64)[:, None])
                ytrf = errcal.astype(float)
            else:
                Cf = fam_codes(fam, Hcal, f)
                Xtrf = Cf / (Cf.std(axis=0) + 1e-8)
                ytrf = errcal.astype(float)
            probes[f] = ridge_probe(Xtrf, ytrf, Xc[f])
        term = 1 - errs
        au = {f: auroc(term, -probes[f]) for f in FAMILIES}
        corr = term == 1
        t2 = None
        if corr.sum() >= 10:
            hi = ptok >= np.percentile(ptok[corr], 75)
            lo = ptok <= np.percentile(ptok[corr], 25)
            msel = corr & (hi | lo)
            if msel.sum() >= 10:
                yy = (ptok[msel] >= np.percentile(ptok[corr], 75)).astype(np.int64)
                t2 = {}
                for f in FAMILIES:
                    if len(np.unique(yy)) < 2:
                        t2[f] = None
                    else:
                        t2[f] = auroc(yy, probes[f][msel])
        res[split_name] = {"coherence_auroc": au, "t2_clock_decode_auroc_among_correct": t2}
        probes_by_split[split_name] = probes
    out["splits"] = res
    pairs = [json.loads(l) for l in open(HERE / "receipts" / "pairs.jsonl") if l.strip()]
    quad_rows = {r["quad_id"]: i for i, r in enumerate(recs)}
    offs = {}
    for sp in ("dev_seen_16_quads", "dev_unseen_16_quads"):
        idxs = [i for i, r in enumerate(recs) if r["split"] == sp]
        offs[sp] = min(idxs) if idxs else 0
    def row_of(m):
        q = m.get("quad_id")
        i = quad_rows.get(q)
        if i is None:
            return None
        sp = recs[i]["split"]
        return (sp, i)
    def score_fn(f, row):
        sp, i = row
        return -float(probes_by_split[sp][f][i - offs[sp]])
    t1, n_t1 = t1_win_generic(pairs, "dory", row_of, score_fn)
    out["t1_win_rate"] = t1
    out["t1_n"] = n_t1
    return out


def main() -> int:
    rep = {"schema": "nk_river_01_eval_v1", "banks": {}}
    rep["banks"]["nb43"] = run_bank_centipede("nb43", 420, 1201501)
    rep["banks"]["inky"] = run_bank_centipede("inky", 52, 1202065)
    rep["banks"]["basil"] = run_bank_basil()
    rep["banks"]["dory"] = run_bank_dory()
    outp = HERE / "receipts" / "nk_river_01_eval_receipt.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("coherence_auroc", "t1_win_rate", "t1_n", "splits")} for k, v in rep["banks"].items()}, indent=1)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
