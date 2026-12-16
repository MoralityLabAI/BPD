"""Unit tests for data-ogre-bench-v1 (bench.py)."""
from __future__ import annotations

import json
import unittest

import bench


class TestDataOgreBenchV1(unittest.TestCase):
    def test_split_and_track_counts(self):
        self.assertEqual(len(bench.TASKS), 18)
        dev = [t for t in bench.TASKS if t.split == "dev"]
        hold = [t for t in bench.TASKS if t.split == "holdout"]
        self.assertEqual(len(dev), 12)
        self.assertEqual(len(hold), 6)
        for tr in ("A", "B", "C"):
            self.assertEqual(sum(1 for t in dev if t.track == tr), 4)
            self.assertEqual(sum(1 for t in hold if t.track == tr), 2)

    def test_track_a_reference_solutions_pass(self):
        refs = {
            "A_dev_goodfire_eq17_relu_polar": """```python
import numpy as np
def relu_polarization(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.maximum(0, a+b) + np.maximum(0, -a-b) - np.maximum(0, a-b) - np.maximum(0, -a+b)
def closed_form_polarization(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 2.0 * np.minimum(np.abs(a), np.abs(b)) * np.sign(a) * np.sign(b)
def verify_eq17(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    m = relu_polarization(a, b)
    c = closed_form_polarization(a, b)
    lhs = float(np.mean(m * a * b))
    rhs = float(np.mean(2.0 * np.minimum(np.abs(a), np.abs(b)) * np.abs(a) * np.abs(b)))
    return {
        "identity_max_abs_err": float(np.max(np.abs(m - c))),
        "odd_in_a_err": float(np.max(np.abs(relu_polarization(-a, b) + m))),
        "odd_in_b_err": float(np.max(np.abs(relu_polarization(a, -b) + m))),
        "homogeneity_err": float(np.max(np.abs(relu_polarization(2.5*a, 2.5*b) - 2.5*m))),
        "corr_m_a": float(abs(np.corrcoef(m, a)[0, 1])),
        "corr_m_b": float(abs(np.corrcoef(m, b)[0, 1])),
        "stein_rel_err": abs(lhs - rhs) / (abs(rhs) + 1e-12),
    }
```""",
            "A_dev_goodfire_l3_monitor": """```python
import numpy as np
def _r2(y, yhat):
    return float(1.0 - np.sum((y - yhat)**2) / (np.sum((y - np.mean(y))**2) + 1e-12))
def run_l3_monitor_diagnostic(seed=0):
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 600, 400, 8
    z_tr = rng.choice([-1.0, 1.0], size=n_tr)
    z_te = rng.choice([-1.0, 1.0], size=n_te)
    X_tr = 0.35 * rng.standard_normal((n_tr, d)); X_tr[:, 0] += 1.2 * z_tr
    X_te = 0.35 * rng.standard_normal((n_te, d)); X_te[:, 0] += 1.2 * z_te
    # Fit L1 on pass 1
    w1 = np.linalg.lstsq(X_tr, z_tr, rcond=None)[0]
    l1_p1 = _r2(z_te, X_te @ w1)
    # 90-deg rotation per pass (4 passes = rotate + swap sign with slight nonlinearity)
    Q = np.eye(d)
    Q[0, 0], Q[0, 1], Q[1, 0], Q[1, 1] = 0.0, -1.0, 1.0, 0.0
    # After 2 passes Q^2 = -I on (0,1), plus 1 extra half-rotation -> L1_final degrades sharply
    H_tr, H_te = X_tr.copy(), X_te.copy()
    for _ in range(2):
        H_tr = H_tr @ Q.T + 0.05 * np.tanh(H_tr)
        H_te = H_te @ Q.T + 0.05 * np.tanh(H_te)
    l1_fin = _r2(z_te, H_te @ w1)
    w2 = np.linalg.lstsq(H_tr, z_tr, rcond=None)[0]
    l2 = _r2(z_te, H_te @ w2)
    # L3 nonlinear features [H, H^2, tanh(H)]
    F_tr = np.hstack([H_tr, H_tr**2, np.tanh(H_tr)])
    F_te = np.hstack([H_te, H_te**2, np.tanh(H_te)])
    w3 = np.linalg.lstsq(F_tr, z_tr, rcond=None)[0]
    l3 = _r2(z_te, F_te @ w3)
    # L4 coda-lens readout
    coda = np.linalg.lstsq(H_tr + 0.1 * np.tanh(H_tr), z_tr, rcond=None)[0]
    l4 = _r2(z_te, (H_te + 0.1 * np.tanh(H_te)) @ coda)
    return {"L1_pass1": l1_p1, "L1_final": l1_fin, "L2_refit": l2, "L3_nonlinear": l3, "L4_coda": l4}
```""",
            "A_dev_alife_xenobots_voltage": """```python
import math
def step_voltage_and_fate(v, f, neighbors, organizer_clamps, g=0.25, lam=0.05, alpha=0.15, eps=None):
    n = len(v)
    if eps is None: eps = [0.0] * n
    v_next = []
    for i in range(n):
        if i in organizer_clamps:
            vn = max(-1.0, min(1.0, float(organizer_clamps[i])))
        else:
            nbr = neighbors[i]
            m = sum(v[j] for j in nbr) / len(nbr) if nbr else v[i]
            vn = max(-1.0, min(1.0, v[i] + g * (m - v[i]) - lam * v[i] + eps[i]))
        v_next.append(vn)
    f_next = [f[i] + alpha * (1.0 / (1.0 + math.exp(-9.0 * (v_next[i] - 0.10))) - f[i]) for i in range(n)]
    return v_next, f_next
def dice_score(fate, target_mask, threshold=0.5):
    pred = [x >= threshold for x in fate]
    tgt = [bool(t) for t in target_mask]
    denom = sum(pred) + sum(tgt)
    if denom == 0: return 1.0
    inter = sum(p and t for p, t in zip(pred, tgt))
    return 2.0 * inter / denom
```""",
            "A_dev_alife_syds_lightcone": """```python
import math
def lightcone_null_stats(obs_score, null_scores):
    n = len(null_scores)
    mu = sum(null_scores) / n
    var = sum((x - mu) ** 2 for x in null_scores) / n
    sd = math.sqrt(var)
    if sd > 1e-12:
        z = (obs_score - mu) / sd
    elif abs(obs_score - mu) <= 1e-12:
        z = 0.0
    else:
        z = math.copysign(float("inf"), obs_score - mu)
    p = (1 + sum(1 for s in null_scores if s >= obs_score)) / (n + 1)
    return {"null_mean": mu, "null_std": sd, "z_score": z, "p_emp": p}
def syds_impulse_restoration(x0, macro_target, k_restore=0.35, impulse=0.8, steps=12):
    x = x0 + impulse
    init_dev = abs(x - macro_target)
    for _ in range(steps):
        x = x + k_restore * (macro_target - x)
    fin_dev = abs(x - macro_target)
    return {"initial_deviation": init_dev, "final_deviation": fin_dev, "restored": fin_dev < 0.05 * init_dev}
```""",
            "A_hold_goodfire_signed_cov": """```python
import numpy as np
def detect_product_code_pair(X, y):
    n, d = X.shape
    lin = [abs(float(np.corrcoef(X[:, k], y)[0, 1])) for k in range(d)]
    best_val, best_pair = -1.0, (0, 1)
    for i in range(d):
        for j in range(i + 1, d):
            val = abs(float(np.mean(y * X[:, i] * X[:, j])))
            if val > best_val:
                best_val, best_pair = val, (i, j)
    return {"pair": best_pair, "max_linear_abs_corr": max(lin), "top_signed_cov": best_val}
```""",
            "A_hold_bpd_gauge_invariance": """```python
import numpy as np
def check_lora_gauge_invariance(A, B, M, top_k=4):
    A_p = M @ A
    B_p = B @ np.linalg.inv(M)
    dW = B @ A
    dW_p = B_p @ A_p
    dw_err = float(np.max(np.abs(dW_p - dW)))
    sv = np.linalg.svd(dW, compute_uv=False)[:top_k]
    sv_p = np.linalg.svd(dW_p, compute_uv=False)[:top_k]
    sv_err = float(np.max(np.abs(sv_p - sv)))
    return {
        "delta_w_max_abs_err": dw_err,
        "sv_max_abs_err": sv_err,
        "fro_norm_orig": float(np.linalg.norm(dW, "fro")),
        "fro_norm_prime": float(np.linalg.norm(dW_p, "fro")),
        "factor_norm_ratio_orig": float(np.linalg.norm(B, "fro") / (np.linalg.norm(A, "fro") + 1e-12)),
        "factor_norm_ratio_prime": float(np.linalg.norm(B_p, "fro") / (np.linalg.norm(A_p, "fro") + 1e-12)),
        "gauge_invariant": bool(dw_err < 1e-8 and sv_err < 1e-8),
    }
```""",
        }
        task_map = {t.task_id: t for t in bench.TASKS}
        for tid, code in refs.items():
            res = bench.score_task(task_map[tid], code)
            self.assertTrue(res["passed"], f"{tid} failed: {res}")
            self.assertEqual(res["score"], 1.0)

    def test_track_c_clean_vs_thrash(self):
        tmap = {t.task_id: t for t in bench.TASKS}
        t = tmap["C_dev_fork_lightcone_edit"]
        good = json.dumps({
            "steps": [
                {"tool": "pg_extract_outline", "args": {"path": r"C:\Users\patri\alife\xenobots\lightcone.py"}},
                {"tool": "pg_patch_file", "args": {"path": r"C:\Users\patri\alife\xenobots\lightcone.py", "old_text": "a", "new_text": "b"}},
                {"tool": "shell", "args": {"command": "python -m unittest tests/test_lightcone.py", "cwd": r"C:\Users\patri\alife\xenobots"}},
            ],
            "rationale": "Inspect outline, apply targeted patch, run unit test with explicit cwd.",
        })
        bad = json.dumps({
            "steps": [
                {"tool": "shell", "args": {"command": r"cd /d C:\Users\patri\alife\xenobots && echo ok"}},
                {"tool": "shell", "args": {"command": r"cd /d C:\Users\patri\alife\xenobots && echo ok"}},
                {"tool": "write", "args": {"path": r"C:\Users\patri\alife\xenobots\lightcone.py", "content": "..."}},
            ],
            "rationale": "Check shell and overwrite file.",
        })
        self.assertEqual(bench.score_task(t, good)["score"], 1.0)
        self.assertLess(bench.score_task(t, bad)["score"], 0.35)


if __name__ == "__main__":
    unittest.main()
