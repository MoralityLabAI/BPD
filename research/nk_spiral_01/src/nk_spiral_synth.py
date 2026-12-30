"""NK-SPIRAL-01 CPU synthetic experiment (deterministic seed 20261230)."""
import json, math
import numpy as np

SEED = 20261230
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}

def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])

def right_inv(P):
    # P (k x d) surjective -> d x k right inverse with P @ ri = I_k
    return P.T @ np.linalg.inv(P @ P.T)

# ---------------- R1: exact semiconjugacy loop + telescope ----------------
n, V, k = 8, 6, 4
Pm = []
for v in range(V + 1):
    M = rng.normal(size=(k, n))
    Q, _ = np.linalg.qr(M.T)
    Pm.append(Q[:, :k].T)
Gm = [rng.normal(size=(k, k)) for _ in range(V)]
Fm = [right_inv(Pm[v + 1]) @ Gm[v] @ Pm[v] for v in range(V)]
X = rng.normal(size=(200, n))
defects = [float(np.abs(X @ Fm[v].T @ Pm[v + 1].T - X @ Pm[v].T @ Gm[v].T).max()) for v in range(V)]
OUT["R1_per_visit_defect_max"] = max(defects)
x0 = rng.normal(size=n)
x = x0.copy(); y = Pm[0] @ x0
for v in range(V):
    x = Fm[v] @ x; y = Gm[v] @ y
OUT["R1_telescope_err"] = float(np.abs(Pm[V] @ x - y).max())
# ker-chain: F_v(ker P_v) subset ker P_{v+1} numerically
err_ker = 0.0
for v in range(V):
    U, s, Vt = np.linalg.svd(Pm[v], full_matrices=True)
    Nv = Vt[k:].T  # n x (n-k)
    U2, s2, Vt2 = np.linalg.svd(Pm[v + 1], full_matrices=True)
    Nv1 = Vt2[k:].T
    img = Fm[v] @ Nv
    proj = img - Nv1 @ (np.linalg.pinv(Nv1) @ img)
    err_ker = max(err_ker, float(np.abs(proj).max()))
OUT["R1_kerchain_max_residual"] = err_ker

# ---------------- R2: inward spiral wrong-answer attractor ----------------
def spiral_fixedpoint(c, theta, x0, V, target, label_if_wrong):
    A = c * rot2(theta)
    xs = [x0.copy()]
    for v in range(V):
        xs.append(A @ xs[-1])
    xs = np.array(xs)
    return xs

R = np.array([[3.0 / 5, -4.0 / 5], [4.0 / 5, 3.0 / 5]])
for c, name in [(0.5, "fast_c_half"), (0.99, "slow_c_99")]:
    A = c * R
    x0 = np.array([1.0, 2.0])
    V = 300
    xs = spiral_fixedpoint(c, 0.0, x0, V, None, None) if False else None
    traj = [x0.copy()]
    for v in range(V):
        traj.append(A @ traj[-1])
    traj = np.array(traj)
    conv_visit = None
    for v in range(1, V + 1):
        if np.linalg.norm(traj[v]) < 1e-3:
            conv_visit = v; break
    OUT[f"R2_{name}_final_norm"] = float(np.linalg.norm(traj[-1]))
    OUT[f"R2_{name}_conv_visit_1em3"] = conv_visit
    OUT[f"R2_{name}_semantic_attractor"] = 0.0
    OUT[f"R2_{name}_target"] = 1.0
    pred = int(math.ceil(math.log(1e-3 / np.linalg.norm(x0)) / math.log(c))) if c < 1 else None
    OUT[f"R2_{name}_predicted_conv_visit_logbound"] = pred
    OUT[f"R2_{name}_label"] = "REINFORCE_WRONG" if conv_visit is not None else "NONCONVERGENT_WITHIN_HORIZON"

# ---------------- R3: neutral rotation nonconvergent ----------------
th_rational = math.pi / 2  # order 4
th_irr = math.atan2(4.0, 3.0)  # 3-4-5 angle
for th, name in [(th_rational, "rational_order4"), (th_irr, "irrational_345")]:
    A = rot2(th)
    traj = [np.array([1.0, 0.0])]
    for v in range(200):
        traj.append(A @ traj[-1])
    traj = np.array(traj)
    norms = [float(np.linalg.norm(traj[v] - traj[0])) for v in range(1, 201)]
    drift = float(np.abs(np.linalg.norm(traj[-1]) - np.linalg.norm(traj[0])))
    settle = float(np.abs(traj[-1] - traj[-2]).max())
    OUT[f"R3_{name}_max_orbit_dev"] = max(norms)
    OUT[f"R3_{name}_final_settle_step"] = settle
    OUT[f"R3_{name}_label"] = "NONCONVERGENT_PERIODIC" if name == "rational_order4" else "NONCONVERGENT_QUASIPERIODIC_ABSTAIN"


# ---------------- R4: chart changes closed vs open ----------------
g0 = np.array([[1, 1], [0, 1]], dtype=float)
g0i = np.linalg.inv(g0)
g1 = np.array([[0, 1], [1, 0]], dtype=float)
g1i = np.linalg.inv(g1)
g2closed = g0.copy()
H = np.diag([2.0, 3.0])
# closed cycle: gauges g0 -> g1 -> g0
Phi = [np.array([[2.0, 0], [0, 3.0]]), np.array([[1.0, 1], [0, 1.0]])]
def gauge_two_sided(ga, gb, Phi_):  # Phi'_i = g_{i+1} Phi_i g_i^{-1} with ga=g_i, gb=g_{i+1}
    return gb @ Phi_ @ np.linalg.inv(ga)
Phic = [gauge_two_sided(g0, g1, Phi[0]), gauge_two_sided(g1, g0, Phi[1])]
Hc = Phic[1] @ Phic[0]
Horig = Phi[1] @ Phi[0]
tr_close = [float(np.trace(np.linalg.matrix_power(Hc, m)) - np.trace(np.linalg.matrix_power(Horig, m))) for m in range(1, 5)]
OUT["R4_closed_trace_power_diffs"] = [abs(x) for x in tr_close]
# open chain: g2 != g0
g2open = np.array([[0, 1], [1, 0]], dtype=float)
Phio = [gauge_two_sided(g0, g1, Phi[0]), gauge_two_sided(g1, g2open, Phi[1])]
Ho = Phio[1] @ Phio[0]
tr_open = [float(np.trace(np.linalg.matrix_power(Ho, m)) - np.trace(np.linalg.matrix_power(Horig, m))) for m in range(1, 5)]
OUT["R4_open_trace_power_diffs"] = tr_open
OUT["R4_open_eigs_Ho"] = [float(np.real(x)) for x in np.linalg.eigvals(Ho)]
OUT["R4_open_eigs_Horig"] = [float(np.real(x)) for x in np.linalg.eigvals(Horig)]
OUT["R4_open_det_equal"] = float(abs(np.linalg.det(Ho) - np.linalg.det(Horig)))
# Lean CE-O integer cross-check
Hg = np.array([[0, 3], [2, -2]], dtype=float)
OUT["R4_CE_O_trace_Hprime"] = float(np.trace(Hg))
OUT["R4_CE_O_trace_H"] = float(np.trace(np.diag([2.0, 3.0])))
OUT["R4_CE_O_pow2_Hprime_trace"] = float(np.trace(Hg @ Hg))
OUT["R4_CE_O_pow2_H_trace"] = float(np.trace(np.diag([4.0, 9.0])))


# ---------------- R5: approximate transport bounds across visits ----------------
def run_approx(V, d, eps, expand):
    rng5 = np.random.default_rng(SEED + 7)
    # latent linear dynamics with rotation-contraction blocks
    blocks = []
    dim = 0
    specs = []
    rem = d
    while rem > 0:
        if rem >= 2 and rng5.random() < 0.6:
            r = rng5.uniform(0.3, 0.7) if not expand else rng5.uniform(1.2, 1.6)
            th = rng5.uniform(0.2, 1.0)
            specs.append(('spiral', r, th)); rem -= 2
        else:
            mu = rng5.uniform(0.3, 0.7) if not expand else rng5.uniform(1.2, 1.6)
            specs.append(('real', mu, 0.0)); rem -= 1
    A = np.zeros((d, d))
    pos = 0
    for s in specs:
        if s[0] == 'spiral':
            A[pos:pos+2, pos:pos+2] = s[1] * rot2(s[2]); pos += 2
        else:
            A[pos, pos] = s[1]; pos += 1
    Fs = [A.copy() for _ in range(V)]
    for v in range(V):
        Fs[v] = Fs[v] + eps * rng5.normal(size=(d, d))
    # observers P_v random orthonormal rows k
    k = max(1, d // 2)
    Ps = []
    for v in range(V + 1):
        M = rng5.normal(size=(k, d)); Q, _ = np.linalg.qr(M.T); Ps.append(Q[:, :k].T)
    Gs = []
    defects = []
    for v in range(V):
        G = Ps[v + 1] @ Fs[v] @ np.linalg.pinv(Ps[v])
        Gs.append(G)
        X = rng5.normal(size=(100, d))
        lhs = X @ Fs[v].T @ Ps[v + 1].T
        rhs = X @ Ps[v].T @ G.T
        defects.append(float(np.abs(lhs - rhs).max()))
    Ls = [float(np.linalg.svd(G, compute_uv=False).max()) for G in Gs]
    TC = sum(defects[v] * np.prod(Ls[v+1:]) for v in range(V))
    # actual error
    x0 = rng5.normal(size=d)
    x = x0.copy(); y = Ps[0] @ x0
    for v in range(V):
        x = Fs[v] @ x; y = Gs[v] @ y
    e_actual = float(np.abs(Ps[V] @ x - y).max())
    return max(defects), TC, e_actual, float(np.max(Ls))
md_c, TC_c, ea_c, Lmax_c = run_approx(12, 6, 1e-3, expand=False)
md_e, TC_e, ea_e, Lmax_e = run_approx(12, 6, 1e-3, expand=True)
OUT["R5_contraction_max_defect"] = md_c
OUT["R5_contraction_TC_bound"] = TC_c
OUT["R5_contraction_actual_err"] = ea_c
OUT["R5_contraction_slack"] = TC_c / max(ea_c, 1e-300)
OUT["R5_contraction_max_L"] = Lmax_c
OUT["R5_expansion_max_defect"] = md_e
OUT["R5_expansion_TC_bound"] = TC_e
OUT["R5_expansion_actual_err"] = ea_e
OUT["R5_expansion_slack"] = TC_e / max(ea_e, 1e-300)
OUT["R5_expansion_max_L"] = Lmax_e


# ---------------- R6: stopped Omega/zeta spectral event weighting vs uniform vs PCA ----------------
rng6 = np.random.default_rng(SEED + 11)
d = 6
V = 24
sem_events = sorted(rng6.choice(V, size=5, replace=False).tolist())
traj = np.zeros((V, d))
x = np.zeros(d); x[4] = 1.0  # semantic axis coordinate 4 (0-indexed), small variance
Arot = 0.95 * rot2(0.37)
Brot = 0.9 * rot2(1.1)
for v in range(V):
    traj[v] = x
    xn = x.copy()
    xn[0:2] = Arot @ xn[0:2] + rng6.normal(size=2) * 0.05
    xn[2:4] = Brot @ xn[2:4]
    if v in sem_events:
        xn[4] = xn[4] + 0.3 * ((-1.0) ** v)
    xn[5] = 0.5 * xn[5] + rng6.normal() * 0.02
    x = xn
lens = rng6.integers(2, 7, size=V).tolist()
while sum(2.0 ** (-l) for l in lens) > 1.0:
    lens[int(rng6.integers(0, V))] = int(rng6.integers(2, 7))
codes = [format(i, '0' + str(l) + 'b')[:l] for i, l in zip(range(V), lens)]
vals = [int('1' + c, 2) for c in codes]
om = np.array([2.0 ** (-l) for l in lens]); om = om / om.sum()
zt = np.array([1.0 / (2.0 ** l + v_) for l, v_ in zip(lens, vals)]); zt = zt / zt.sum()
uni = np.full(V, 1.0 / V)
schemes = {"omega_stopped": om, "zeta": zt, "uniform": uni}
sem_axis = np.eye(d)[:, 4]
def defect_probe(P, Fv_list):
    ds = []
    rngp = np.random.default_rng(5)
    for v in range(V - 1):
        G = P @ Fv_list[v] @ np.linalg.pinv(P)
        Xp = rngp.normal(size=(60, d))
        lhs = Xp @ Fv_list[v].T @ P.T
        rhs = Xp @ P.T @ G.T
        ds.append(float(np.abs(lhs - rhs).max()))
    return max(ds)
Fv_list = [np.linalg.lstsq(traj[:V - 1], traj[1:], rcond=None)[0]] * (V - 1)
res6 = {}
for name, w in schemes.items():
    mu = (w[:, None] * traj).sum(axis=0)
    Cw = ((traj - mu) * np.sqrt(w)[:, None]).T @ ((traj - mu) * np.sqrt(w)[:, None])
    evals, evecs = np.linalg.eigh(Cw)
    P = evecs[:, ::-1][:, :2].T
    ov = float(abs(evecs[:, ::-1][:, 0] @ sem_axis))
    res6[name] = {"commutation_defect_max": defect_probe(P, Fv_list), "top1_overlap_semantic_axis": ov}
mu0 = traj.mean(axis=0)
C0 = (traj - mu0).T @ (traj - mu0)
ev0, evec0 = np.linalg.eigh(C0)
P0 = evec0[:, ::-1][:, :2].T
res6["ordinary_pca"] = {"commutation_defect_max": defect_probe(P0, Fv_list), "top1_overlap_semantic_axis": float(abs(evec0[:, ::-1][:, 0] @ sem_axis))}
OUT["R6_weighting"] = res6
OUT["R6_sem_event_visits"] = [int(v) for v in sem_events]
OUT["R6_code_lengths"] = [int(x) for x in lens[:8]]
import hashlib, os
src = open(__file__, "rb").read()
OUT["script_sha256"] = hashlib.sha256(src).hexdigest()
OUT["numpy_version"] = np.__version__
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "receipts"), exist_ok=True)
with open(os.path.join(os.path.dirname(__file__), "..", "receipts", "nk_spiral_01_receipt.json"), "w") as f:
    json.dump(OUT, f, indent=1, default=float)
print("receipt written")
