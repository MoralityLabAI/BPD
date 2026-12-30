"""NK-SPIRAL-05: Live Selective EBR/Loop Control on 108 Brand-New Fresh Nanbeige 4.3-3B XDNA2 NPU Roots.

Tests control, not just prediction, on 108 brand-new fresh roots (432 plays: 64 N1-N4 roots + 44 extra N4 roots,
giving 64 >= 59 fresh N1-N4 roots and 60 >= 59 fresh unseen-N4 roots), strictly on AMD Ryzen AI XDNA2 NPU
(0.0 MiB discrete GPU VRAM, cuda_initialized=False):
  - Stage 0: Freeze unmodified NK-SPIRAL-03 1D scalar observers (`obs_all_N1N4`, `obs_N1N3_only`), frozen
    confidence routers (`Router_P0_Conf`, `Router_Terminal_Conf`), 32 frozen shuffled-witness routers, and
    frozen NB-EBR-POSGATE-AB-01 positive-scalar EBR modules (`ebr_all`, `ebr_ood`). Commit & fsync manifest
    BEFORE any fresh root runs, and pass Phase-0 bit-exact split parity gate.
  - Stage 1 (Pass 0 ONLY, L0..L21 + norm): Cache `(h_after_loop0, h_L10)`; hash-chain & fsync `L21` routing
    scores BEFORE Pass 1 executes.
  - Stage 2 (Early/Mid Pass 1 ONLY, L22..L40): Hash-chain & fsync `L35` and `L40` routing scores + frozen
    binary control decisions (`route_cal50`, `route_cov70`) BEFORE `L41..L43` terminal answer & BEFORE any
    extra EBR/loop pass executes.
  - Stage 3 (Base Terminal, L41..L43 + lm_head): Obtain `base2` terminal verdict & `terminal_conf4`.
  - Stage 4 (Extra Pass Counterfactual Execution): Run frozen EBR Pass-1 replay (+1 loop pass = +0.50 full
    forward from cached Loop-0 state) + unguided native `loop3` negative control on first 64 fresh plays,
    logging exact paired outcomes and wall-clock latency to separate `live_control_outcomes.jsonl`.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(STUDY_DIR / "beholder_export"))

from bank_loader_firewall import SealedReserveGuard  # noqa: E402
from ebr_module_cpu import load_frozen_pos_scalar_ebr  # noqa: E402
from fresh_control_generator import (  # noqa: E402
    CLASS_TO_ID,
    DEMO_SYS,
    DEMO_TURNS,
    StageBPlaySpec,
    audit_control_disjointness,
    generate_stage_b_split,
    load_blc17_sealed_exclusion_set,
)
from prospective_nk_wbs import (  # noqa: E402
    ProspectiveNKWBSObserver,
    apply_platt_calibrator,
    fit_l2_logistic_pure_numpy,
    fit_platt_calibrator,
    predict_l2_logistic_pure_numpy,
    verify_causality_and_gl_invariance,
)

SEL_LAYERS = [10, 21, 28, 35, 40, 43]
FORECAST_HORIZONS = [0, 1, 2, 3, 4]
CONTROL_LOG_HORIZONS = [1, 3, 4]  # L21 (Pass-0 exit), L35, L40 (late Pass-1 primary control)
LAYER_MAP = {i: lyr for i, lyr in enumerate(SEL_LAYERS)}
COVERAGE_TARGETS = (1.0, 0.85, 0.70, 0.50)
TRUE_ID = 5702
FALSE_ID = 8457
N_SHUF_DRAWS = 32
CHART_RANK = 24


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak in {label}: {ctx!r}")


def _hash_observer(obs: ProspectiveNKWBSObserver) -> str:
    h = hashlib.sha256()
    h.update(f"rank={obs.r_eff}|V={obs.V_max}|frozen={obs.frozen}".encode("ascii"))
    for lst in (obs.pca_mu, obs.pca_U, obs.maha_mu, obs.maha_M, obs.mu_valid_v, obs.mu_wrong_v):
        for arr in lst:
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    for v_list in (obs.tau_ood_v, obs.lam_cal_mu, obs.lam_cal_sd):
        h.update(np.asarray(v_list, dtype=np.float64).tobytes())
    for t in sorted(obs.head_1d.keys()):
        for d_mod in (obs.head_1d[t], obs.platt_1d[t], obs.head_prefix[t], obs.platt_prefix[t]):
            for k in sorted(d_mod.keys()):
                h.update(np.ascontiguousarray(d_mod[k], dtype=np.float64).tobytes())
        h.update(json.dumps(obs.tau_margin_grid_1d[t], sort_keys=True).encode("ascii"))
        h.update(f"tau_ood_pref={obs.tau_ood_prefix[t]:.12g}".encode("ascii"))
    return h.hexdigest()


def fit_frozen_router_head(X_fit: np.ndarray, y_fit: np.ndarray, X_cal: np.ndarray, y_cal: np.ndarray) -> dict[str, Any]:
    best_l2, best_b = 1.0, 1e9
    for l2 in (0.1, 0.5, 2.0, 8.0):
        m = fit_l2_logistic_pure_numpy(X_fit, y_fit, l2=l2)
        b = float(np.mean((predict_l2_logistic_pure_numpy(X_cal, m) - y_cal) ** 2))
        if b < best_b:
            best_b, best_l2 = b, l2
    mod = fit_l2_logistic_pure_numpy(X_fit, y_fit, l2=best_l2)
    pl = fit_platt_calibrator(predict_l2_logistic_pure_numpy(X_cal, mod), y_cal)
    return {"model": mod, "platt": pl}


def apply_frozen_router_head(X: np.ndarray, head: dict[str, Any]) -> np.ndarray:
    return apply_platt_calibrator(predict_l2_logistic_pure_numpy(X, head["model"]), head["platt"])


def _permute_labels_preserving_balance(y: np.ndarray, root_idx: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    if root_idx is None:
        return rng.permutation(y_arr)
    uniq = np.unique(root_idx)
    blocks = [np.where(root_idx == u)[0] for u in uniq]
    if len({len(b) for b in blocks}) == 1:
        perm_b = rng.permutation(len(blocks))
        out = np.empty_like(y_arr)
        for dst_i, src_i in enumerate(perm_b):
            out[blocks[dst_i]] = y_arr[blocks[src_i]]
        return out
    return rng.permutation(y_arr)


class FrozenShuffledWitnessBank:
    def __init__(self, base_obs: ProspectiveNKWBSObserver, n_draws: int = 32) -> None:
        self.base_obs = base_obs
        self.n_draws = int(n_draws)
        self.draws: list[dict[str, Any]] = []

    def fit_and_freeze(
        self, H_fit: np.ndarray, y_fit: np.ndarray, root_fit: np.ndarray,
        H_cal: np.ndarray, y_cal: np.ndarray, horizons: list[int], rng: np.random.Generator,
    ) -> "FrozenShuffledWitnessBank":
        V = self.base_obs.V_max
        Zf = [self.base_obs._project_visit(H_fit[:, v, :], v) for v in range(V)]
        Zc = [self.base_obs._project_visit(H_cal[:, v, :], v) for v in range(V)]
        self.draws = []
        for _ in range(self.n_draws):
            y_sf = _permute_labels_preserving_balance(y_fit, root_fit, rng)
            y_sc = _permute_labels_preserving_balance(y_cal, None, rng)
            mv_l, mw_l, lmu_l, lsd_l = [], [], [], []
            lam_f = np.zeros((len(y_fit), V), dtype=np.float64)
            lam_c = np.zeros((len(y_cal), V), dtype=np.float64)
            for v in range(V):
                M = self.base_obs.maha_M[v]
                mv = Zf[v][y_sf == 0].mean(axis=0)
                mw = Zf[v][y_sf == 1].mean(axis=0)

                def _ll(Z: np.ndarray) -> np.ndarray:
                    dv, dw = Z - mv[None, :], Z - mw[None, :]
                    return 0.5 * (np.sum((dv @ M) * dv, axis=-1) - np.sum((dw @ M) * dw, axis=-1))

                lc = _ll(Zc[v])
                mu_l, sd_l = float(np.mean(lc)), max(float(np.std(lc)), 1e-6)
                lam_f[:, v] = (_ll(Zf[v]) - mu_l) / sd_l
                lam_c[:, v] = (lc - mu_l) / sd_l
                mv_l.append(mv); mw_l.append(mw); lmu_l.append(mu_l); lsd_l.append(sd_l)
            heads, platts = {}, {}
            for t in horizons:
                m1 = fit_l2_logistic_pure_numpy(lam_f[:, t : t + 1], y_sf, l2=1.0)
                pl1 = fit_platt_calibrator(predict_l2_logistic_pure_numpy(lam_c[:, t : t + 1], m1), y_sc)
                heads[t], platts[t] = m1, pl1
            self.draws.append({"mv": mv_l, "mw": mw_l, "lmu": lmu_l, "lsd": lsd_l, "heads": heads, "platts": platts})
        return self

    def predict_prefix_1d(self, H_prefix: np.ndarray, t: int) -> np.ndarray:
        assert H_prefix.shape[1] == t + 1
        Zt = self.base_obs._project_visit(H_prefix[:, t, :], t)
        M = self.base_obs.maha_M[t]
        out = np.empty((self.n_draws, len(Zt)), dtype=np.float64)
        for di, dr in enumerate(self.draws):
            dv, dw = Zt - dr["mv"][t][None, :], Zt - dr["mw"][t][None, :]
            lam = (0.5 * (np.sum((dv @ M) * dv, axis=-1) - np.sum((dw @ M) * dw, axis=-1)) - dr["lmu"][t]) / dr["lsd"][t]
            out[di] = apply_platt_calibrator(predict_l2_logistic_pure_numpy(lam[:, None], dr["heads"][t]), dr["platts"][t])
        return out


@torch.no_grad()
def compute_logit_conf4(runner: Any, h_exit_np: np.ndarray, batch_size: int = 32) -> np.ndarray:
    n = len(h_exit_np)
    out = np.empty((n, 4), dtype=np.float32)
    for st in range(0, n, batch_size):
        en = min(st + batch_size, n)
        hb = torch.from_numpy(h_exit_np[st:en].astype(np.float32)).to(torch.bfloat16).unsqueeze(1)
        lg = runner.store.lm_head(hb, use_npu=True)[:, 0, :].float()
        diff = lg[:, TRUE_ID] - lg[:, FALSE_ID]
        top2 = torch.topk(lg, 2, dim=-1).values
        logp = F.log_softmax(lg, dim=-1)
        probs = logp.exp()
        out[st:en] = torch.stack([diff.abs(), top2[:, 0] - top2[:, 1], probs.max(dim=-1).values, (probs * logp).sum(dim=-1)], dim=-1).numpy()
    return out


class FrozenControlBundle:
    """Exact frozen NK-SPIRAL-03 witness + frozen confidence routers + 32 frozen shuffled routers."""

    def __init__(
        self, name: str,
        H_fit: np.ndarray, y_fit: np.ndarray, r_fit: np.ndarray, p0_fit: np.ndarray, post_fit: np.ndarray,
        H_cal: np.ndarray, y_cal: np.ndarray, p0_cal: np.ndarray, post_cal: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        self.name = name
        self.obs = ProspectiveNKWBSObserver(chart_rank=CHART_RANK).fit_and_freeze(
            H_fit, y_fit, H_cal, y_cal, horizons=FORECAST_HORIZONS
        )
        self.observer_sha256 = _hash_observer(self.obs)
        self.router_p0_conf = fit_frozen_router_head(p0_fit, y_fit, p0_cal, y_cal)
        self.router_term_conf = fit_frozen_router_head(post_fit, y_fit, post_cal, y_cal)
        self.shuf_bank = FrozenShuffledWitnessBank(self.obs, n_draws=N_SHUF_DRAWS).fit_and_freeze(
            H_fit, y_fit, r_fit, H_cal, y_cal, CONTROL_LOG_HORIZONS, rng
        )
        self.n_fit = int(len(y_fit))
        self.n_cal = int(len(y_cal))

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "observer_sha256": self.observer_sha256,
            "chart_rank_eff": self.obs.r_eff,
            "n_fit": self.n_fit,
            "n_cal": self.n_cal,
            "tau_ood_prefix": {str(t): round(float(self.obs.tau_ood_prefix[t]), 6) for t in CONTROL_LOG_HORIZONS},
            "tau_margin_grid_1d": {
                str(t): {k: round(float(v), 6) for k, v in self.obs.tau_margin_grid_1d[t].items()}
                for t in CONTROL_LOG_HORIZONS
            },
        }


def load_archived_splits(npz_path: Path, guard: SealedReserveGuard, runner: Any) -> dict[str, Any]:
    p = guard.assert_allowed(npz_path, "nb43_stage_b_44v")
    d = np.load(p, allow_pickle=False)
    splits: dict[str, Any] = {}
    for sp in ("train", "cal", "dev_unseen"):
        H_sub = d[f"{sp}__H_visits"][:, SEL_LAYERS, :].astype(np.float32)
        h_e0 = d[f"{sp}__h_exit0"].astype(np.float32)
        y_cls = d[f"{sp}__y_cls"].astype(np.int64)
        y_fail = np.isin(y_cls, [1, 3]).astype(np.int64)
        rids = [str(x) for x in d[f"{sp}__root_ids"]]
        _, r_idx = np.unique(rids, return_inverse=True)
        splits[sp] = {
            "H": H_sub, "p0_conf4": compute_logit_conf4(runner, h_e0),
            "conf4": d[f"{sp}__terminal_conf4"].astype(np.float32),
            "y_fail": y_fail, "y_p2_free": d[f"{sp}__y_p2_free"].astype(np.int64),
            "root_ids_str": np.array(rids), "root_idx": r_idx.astype(np.int64),
            "regimes": np.array([str(x) for x in d[f"{sp}__regimes"]]),
        }
    H_all = np.concatenate([splits[s]["H"] for s in ("train", "cal", "dev_unseen")], axis=0)
    p0_all = np.concatenate([splits[s]["p0_conf4"] for s in ("train", "cal", "dev_unseen")], axis=0)
    c_all = np.concatenate([splits[s]["conf4"] for s in ("train", "cal", "dev_unseen")], axis=0)
    y_all = np.concatenate([splits[s]["y_fail"] for s in ("train", "cal", "dev_unseen")], axis=0)
    r_str = np.concatenate([splits[s]["root_ids_str"] for s in ("train", "cal", "dev_unseen")], axis=0)
    reg_all = np.concatenate([splits[s]["regimes"] for s in ("train", "cal", "dev_unseen")], axis=0)
    is_n4 = np.array([("N4" in rg) for rg in reg_all], dtype=bool)
    n13_roots = np.unique(r_str[~is_n4])
    cal_roots = set(n13_roots[np.arange(len(n13_roots)) % 5 == 4])
    m_fit = (~is_n4) & np.array([r not in cal_roots for r in r_str], dtype=bool)
    m_cal = (~is_n4) & np.array([r in cal_roots for r in r_str], dtype=bool)

    def _pack(m: np.ndarray) -> dict[str, Any]:
        _, ri = np.unique(r_str[m], return_inverse=True)
        return {"H": H_all[m], "p0_conf4": p0_all[m], "conf4": c_all[m], "y_fail": y_all[m], "root_idx": ri.astype(np.int64)}

    return {"std": splits, "n13": {"fit": _pack(m_fit), "cal": _pack(m_cal)}}


@torch.no_grad()
def build_prefix_kv(runner: Any, prefix_ids: list[int], rms_norm_fn: Any, noop_bus: Any, ebr_mod: Any = None, n_loops: int = 2) -> dict[Any, Any]:
    in_t = torch.tensor([prefix_ids], dtype=torch.long)
    S = in_t.shape[1]
    cos_b, sin_b = runner._get_rope(S, 0)
    kv: dict[Any, Any] = {}
    h = runner.store.embed(in_t).float().to(torch.bfloat16).float()
    h_mid = None
    for li in range(runner.num_layers):
        h = runner._run_layer(h, li, 0, cos_b, sin_b, kv, noop_bus, use_npu=True)
        if li == 10:
            h_mid = h.clone()
    h = rms_norm_fn(h, runner._final_norm_w, runner.rms_eps).to(torch.bfloat16).float()
    if ebr_mod is not None:
        h, _ = ebr_mod(h, h_mid)
        h = h.to(torch.bfloat16).float()
    for lp in range(1, n_loops):
        for li in range(runner.num_layers):
            h = runner._run_layer(h, li, lp, cos_b, sin_b, kv, noop_bus, use_npu=True)
        h = rms_norm_fn(h, runner._final_norm_w, runner.rms_eps).to(torch.bfloat16).float()
    return kv


@torch.no_grad()
def run_ebr_replay_pass1(
    runner: Any, h_after_l0: torch.Tensor, h_mid_l10: torch.Tensor, last_idx: torch.Tensor,
    pkv_ebr: dict[Any, Any], prefix_len: int, rms_norm_fn: Any, noop_bus: Any,
    ebr_mod: Any, expand_kv_fn: Any,
) -> tuple[torch.Tensor, float, float]:
    """Execute 1 extra EBR-refined Pass-1 replay (+22 layers = +0.50 full forward) from cached Loop-0 state."""
    t0 = time.perf_counter()
    B, S, _ = h_after_l0.shape
    b_ar = torch.arange(B, dtype=torch.long)
    cos_b, sin_b = runner._get_rope(S, prefix_len)
    kv_e = expand_kv_fn(pkv_ebr, B, max_new_tokens=S)
    he, stats = ebr_mod(h_after_l0, h_mid_l10)
    rel_dh_mean = float(stats["rel_delta_h"][b_ar, last_idx].mean().item())
    he = he.to(torch.bfloat16).float()
    for li in range(runner.num_layers):
        he = runner._run_layer(he, li, 1, cos_b, sin_b, kv_e, noop_bus, use_npu=True)
    he = rms_norm_fn(he, runner._final_norm_w, runner.rms_eps).to(torch.bfloat16).float()
    lg = runner.store.lm_head(he[b_ar, last_idx].to(torch.bfloat16).unsqueeze(1), use_npu=True)[:, 0, :].float()
    del kv_e
    return lg, time.perf_counter() - t0, rel_dh_mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb43-stageb", type=Path, required=True)
    ap.add_argument("--ebr-all-pt", type=Path, required=True)
    ap.add_argument("--ebr-ood-pt", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--flm-dir", type=Path, required=True)
    ap.add_argument("--engine-dir", type=Path, required=True)
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    sd = args.study_dir.resolve()
    rec_dir = sd / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NPU_DELI_FLM_DIR"] = str(args.flm_dir)
    os.environ["NPU_DELI_MODELS_DIR"] = str(args.model_dir.parent)
    if str(args.engine_dir) not in sys.path:
        sys.path.insert(0, str(args.engine_dir))

    from transformers import AutoTokenizer  # noqa: E402
    from npu_deli.batched_utils import expand_prefix_kv_cache  # noqa: E402
    from npu_deli.deli_hooks import DeliHookBus, SliceSite  # noqa: E402
    from npu_deli.nanbeige_runner import NanbeigeNPURunner, _rms_norm_f32  # noqa: E402
    from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

    noop_bus = DeliHookBus()
    self_test = verify_causality_and_gl_invariance(seed=20261230)
    assert self_test["all_passed"] is True

    # 1. Generate 108 brand-new fresh roots (432 plays) disjoint from ALL prior studies including NK-SPIRAL-04!
    blc17_excl = load_blc17_sealed_exclusion_set(sd / "configs" / "sealed_cohort_exclusions.json")
    fresh_n1n4 = generate_stage_b_split("fresh_ctrl_n1n4_64r", 64, 2026123101, blc17_excl, root_prefix="NKSPIRAL05_CTRL")
    fresh_n4_extra = generate_stage_b_split(
        "fresh_ctrl_n4_extra_44r", 44, 2026123102, blc17_excl, force_regime="N4_independent_prose", root_prefix="NKSPIRAL05_CTRL"
    )
    disj = audit_control_disjointness(
        {"fresh_ctrl_N1N4_64r": fresh_n1n4, "fresh_ctrl_N4_extra_44r": fresh_n4_extra}, blc17_excl
    )
    assert disj["verdict"] == "ACCEPT_DISJOINT_AND_SEALED", f"Disjointness failed: {disj}"
    print(f"[NK-SPIRAL-05] Disjointness PASSED: {disj['total_unique_digests_checked']} unique digests across all studies, 0 overlaps", flush=True)

    # 2. Load frozen EBR modules on CPU (0 VRAM) + frozen Nanbeige 4.3-3B on XDNA2 NPU (0 VRAM)!
    ebr_all, ebr_all_meta = load_frozen_pos_scalar_ebr(args.ebr_all_pt)
    ebr_ood, ebr_ood_meta = load_frozen_pos_scalar_ebr(args.ebr_ood_pt)
    assert not torch.cuda.is_initialized()

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    backend = Xdna2DeliBackend(args.flm_dir)
    runner = NanbeigeNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_load0
    assert not torch.cuda.is_initialized()
    assert abs(runner.rope_theta - 120_000_000.0) < 1.0
    print(f"[NK-SPIRAL-05] Loaded nanbeige-4.3-3b-npu in {load_s:.2f}s | cuda_init={torch.cuda.is_initialized()}", flush=True)

    try:
        # 3. Freeze exact NK-SPIRAL-03 witnesses + confidence routers strictly on archived nb43_44v!
        guard = SealedReserveGuard()
        arch = load_archived_splits(args.nb43_stageb, guard, runner)
        rng_fr = np.random.default_rng(20261230)
        s_tr, s_ca = arch["std"]["train"], arch["std"]["cal"]
        b_all = FrozenControlBundle(
            "obs_all_N1N4", s_tr["H"], s_tr["y_fail"], s_tr["root_idx"], s_tr["p0_conf4"], s_tr["conf4"],
            s_ca["H"], s_ca["y_fail"], s_ca["p0_conf4"], s_ca["conf4"], rng_fr,
        )
        n_tr, n_ca = arch["n13"]["fit"], arch["n13"]["cal"]
        b_n13 = FrozenControlBundle(
            "obs_N1N3_only", n_tr["H"], n_tr["y_fail"], n_tr["root_idx"], n_tr["p0_conf4"], n_tr["conf4"],
            n_ca["H"], n_ca["y_fail"], n_ca["p0_conf4"], n_ca["conf4"], rng_fr,
        )

        fm_path = rec_dir / "frozen_control_manifest.json"
        if args.resume and fm_path.is_file():
            fm_txt = fm_path.read_text(encoding="utf-8")
            fm = json.loads(fm_txt)
            assert fm["witnesses"]["obs_all_N1N4"]["observer_sha256"] == b_all.observer_sha256
            assert fm["witnesses"]["obs_N1N3_only"]["observer_sha256"] == b_n13.observer_sha256
            assert fm["ebr_modules"]["ebr_all"]["checkpoint_sha256"] == ebr_all_meta["checkpoint_sha256"]
            assert fm["ebr_modules"]["ebr_ood"]["checkpoint_sha256"] == ebr_ood_meta["checkpoint_sha256"]
            ts_frozen_ns = int(fm["frozen_before_fresh_monotonic_ns"])
            print(f"[NK-SPIRAL-05] --resume verified frozen manifest bit-identically", flush=True)
        else:
            ts_frozen_ns = time.perf_counter_ns()
            fm = {
                "schema": "NK-SPIRAL-05-FROZEN-CONTROL-MANIFEST/v1",
                "frozen_before_fresh_utc": utc_now_iso(),
                "frozen_before_fresh_monotonic_ns": ts_frozen_ns,
                "observer_source_pin": "MoralityLabAI/BPD@2e1f31d3b6603d76cf4d8b6fad792a8b83894e6c:research/nk-spiral-03/beholder_export/prospective_nk_wbs.py",
                "causality_and_gl_self_test": self_test,
                "sealed_reserve_firewall": guard.summary(),
                "witnesses": {"obs_all_N1N4": b_all.manifest_dict(), "obs_N1N3_only": b_n13.manifest_dict()},
                "ebr_modules": {"ebr_all": ebr_all_meta, "ebr_ood": ebr_ood_meta},
            }
            fm_txt = json.dumps(fm, indent=2, sort_keys=True) + "\n"
            assert_no_local_paths(fm_txt, "frozen_control_manifest.json")
            with fm_path.open("w", encoding="utf-8", newline="\n") as f:
                f.write(fm_txt); f.flush(); os.fsync(f.fileno())
            print(f"[NK-SPIRAL-05] FROZEN manifest committed | obs_all={b_all.observer_sha256[:12]} | obs_N1N3={b_n13.observer_sha256[:12]}", flush=True)

        # 4. Build 3 Prefix-KV caches ONCE (base3, ebr_all, ebr_ood)
        prefix_msgs: list[dict[str, str]] = [{"role": "system", "content": DEMO_SYS}]
        for u_t, a_t in DEMO_TURNS:
            prefix_msgs.extend([{"role": "user", "content": u_t}, {"role": "assistant", "content": a_t}])
        prefix_ids = tok.encode(
            tok.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False, preserve_thinking=False),
            add_special_tokens=False,
        )
        prefix_len = len(prefix_ids)
        pad_id = int(tok.pad_token_id or 0)
        tp0 = time.perf_counter()
        pkv_base3 = build_prefix_kv(runner, prefix_ids, _rms_norm_f32, noop_bus, None, n_loops=3)
        pkv_ebr_all = build_prefix_kv(runner, prefix_ids, _rms_norm_f32, noop_bus, ebr_all, n_loops=2)
        pkv_ebr_ood = build_prefix_kv(runner, prefix_ids, _rms_norm_f32, noop_bus, ebr_ood, n_loops=2)
        prefix_s = time.perf_counter() - tp0
        print(f"[NK-SPIRAL-05] Built 3 Prefix-KV caches (len={prefix_len}) in {prefix_s:.1f}s", flush=True)

        def _encode_chunk(chunk_items: list[StageBPlaySpec]) -> tuple[torch.Tensor, torch.Tensor, int]:
            c_ids = [
                tok.encode(f"<|im_start|>user\n{it.user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
                for it in chunk_items
            ]
            S = max(len(x) for x in c_ids)
            in_ids = torch.full((len(c_ids), S), pad_id, dtype=torch.long)
            last_idx = torch.tensor([len(x) - 1 for x in c_ids], dtype=torch.long)
            for bi, s in enumerate(c_ids):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            return in_ids, last_idx, S

        # 5. Live 4-Stage Split-Execution across all 108 fresh roots (432 plays = 27 batches of 16)
        all_fresh = fresh_n1n4 + fresh_n4_extra
        n_total = len(all_fresh)
        dec_path = rec_dir / "live_pre_terminal_control_decisions.jsonl"
        out_path = rec_dir / "live_control_outcomes.jsonl"
        chain_anchor = hashlib.sha256(fm_txt.encode("utf-8")).hexdigest()
        chain_prev = chain_anchor
        n_dec_lines, n_out_lines, resume_start, file_mode = 0, 0, 0, "w"

        if args.resume and dec_path.is_file() and out_path.is_file():
            existing_out = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            n_done = len(existing_out)
            assert n_done % args.batch_size == 0
            keep_dec, prev_chk = [], chain_anchor
            for raw_l in dec_path.read_text(encoding="utf-8").splitlines():
                if not raw_l.strip():
                    continue
                obj = json.loads(raw_l)
                if int(obj["play_idx"]) >= n_done:
                    break
                assert obj["prev_sha256"] == prev_chk
                got = obj.pop("row_sha256")
                calc = hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                assert got == calc
                prev_chk = got
                keep_dec.append(raw_l)
            assert len(keep_dec) == n_done * len(CONTROL_LOG_HORIZONS)
            dec_path.write_text("\n".join(keep_dec) + "\n", encoding="utf-8", newline="\n")
            chain_prev, n_dec_lines, n_out_lines, resume_start, file_mode = prev_chk, len(keep_dec), n_done, n_done, "a"
            print(f"[NK-SPIRAL-05] --resume intact at play {resume_start}/{n_total}", flush=True)

        t_npu0 = time.perf_counter()
        lat_base2_list, lat_ebr_list = [], []
        live_selective_bench: dict[str, Any] = {}

        with dec_path.open(file_mode, encoding="utf-8", newline="\n") as f_dec, out_path.open(file_mode, encoding="utf-8", newline="\n") as f_out:
            for start in range(resume_start, n_total, args.batch_size):
                end = min(start + args.batch_size, n_total)
                chunk = all_fresh[start:end]
                B = len(chunk)
                in_ids, last_idx, S = _encode_chunk(chunk)
                b_ar = torch.arange(B, dtype=torch.long)
                cos_b, sin_b = runner._get_rope(S, prefix_len)
                kv_base = expand_prefix_kv_cache(pkv_base3, B, max_new_tokens=S)

                def _append_dec(rec: dict[str, Any]) -> None:
                    nonlocal chain_prev, n_dec_lines
                    rec["prev_sha256"] = chain_prev
                    row_sha = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                    rec["row_sha256"] = row_sha
                    f_dec.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                    chain_prev = row_sha
                    n_dec_lines += 1

                # -------- STAGE 1: PASS 0 ONLY (L0..L21 + norm) --------
                t_b0 = time.perf_counter()
                h = runner.store.embed(in_ids).float().to(torch.bfloat16).float()
                h_mid_full = None
                h_L10_np, h_L21_np = None, None
                for li in range(runner.num_layers):
                    h = runner._run_layer(h, li, 0, cos_b, sin_b, kv_base, noop_bus, use_npu=True)
                    if li == 10:
                        h_mid_full = h.clone()
                        h_L10_np = h[b_ar, last_idx, :].numpy().copy()
                    elif li == 21:
                        h_L21_np = h[b_ar, last_idx, :].numpy().copy()
                h_after_l0 = _rms_norm_f32(h, runner._final_norm_w, runner.rms_eps).to(torch.bfloat16).float()
                h_exit0 = h_after_l0[b_ar, last_idx, :].to(torch.bfloat16)

                # Strictly pre-Pass-1 Pass-0 readout
                lg_p1 = runner.store.lm_head(h_exit0.unsqueeze(1), use_npu=True)[:, 0, :].float()
                d1 = lg_p1[:, TRUE_ID] - lg_p1[:, FALSE_ID]
                t2_1 = torch.topk(lg_p1, 2, dim=-1).values
                lp1 = F.log_softmax(lg_p1, dim=-1)
                p1_pr = lp1.exp()
                p0_conf4 = torch.stack([d1.abs(), t2_1[:, 0] - t2_1[:, 1], p1_pr.max(dim=-1).values, (p1_pr * lp1).sum(dim=-1)], dim=-1).numpy().astype(np.float32)

                H_p0 = np.stack([h_L10_np, h_L21_np], axis=1)
                pa_21 = b_all.obs.predict_prefix(H_p0, 1)
                pn_21 = b_n13.obs.predict_prefix(H_p0, 1)
                sh_a21 = b_all.shuf_bank.predict_prefix_1d(H_p0, 1)
                sh_n21 = b_n13.shuf_bank.predict_prefix_1d(H_p0, 1)
                p0_ra = apply_frozen_router_head(p0_conf4, b_all.router_p0_conf)
                p0_rn = apply_frozen_router_head(p0_conf4, b_n13.router_p0_conf)
                ts_s1 = time.perf_counter_ns()
                tu_s1 = utc_now_iso()
                tau70_a21 = b_all.obs.tau_margin_grid_1d[1]["cov_70"]
                tau70_n21 = b_n13.obs.tau_margin_grid_1d[1]["cov_70"]
                for bi, it in enumerate(chunk):
                    pfa, pfn = float(pa_21["prob_fail_1d"][bi]), float(pn_21["prob_fail_1d"][bi])
                    _append_dec({
                        "play_idx": start + bi, "split": it.split, "root_id": it.root_id, "variant": it.variant, "regime": it.regime,
                        "stage": "STAGE_1_PASS0_ONLY", "horizon_t": 1, "layer": 21, "ts_monotonic_ns": ts_s1, "ts_utc": tu_s1,
                        "all_w1d": round(pfa, 6), "all_ood_abstain": bool(pa_21["ood_abstain"][bi]),
                        "all_route_cal50": bool(pfa >= 0.5), "all_route_cov70_fail_or_abst": bool((pfa >= 0.5) or (abs(pfa - 0.5) < tau70_a21)),
                        "all_p0_conf_router": round(float(p0_ra[bi]), 6), "all_shuf32": [round(float(x), 4) for x in sh_a21[:, bi]],
                        "n13_w1d": round(pfn, 6), "n13_ood_abstain": bool(pn_21["ood_abstain"][bi]),
                        "n13_route_cal50": bool(pfn >= 0.5), "n13_route_cov70_fail_or_abst": bool((pfn >= 0.5) or (abs(pfn - 0.5) < tau70_n21)),
                        "n13_p0_conf_router": round(float(p0_rn[bi]), 6), "n13_shuf32": [round(float(x), 4) for x in sh_n21[:, bi]],
                    })
                f_dec.flush(); os.fsync(f_dec.fileno())

                # -------- STAGE 2: EARLY/MID PASS 1 ONLY (L22..L40) --------
                h1 = h_after_l0.clone()
                h_L28_np, h_L35_np, h_L40_np = None, None, None
                for li in range(0, 19):
                    h1 = runner._run_layer(h1, li, 1, cos_b, sin_b, kv_base, noop_bus, use_npu=True)
                    if li == 6:
                        h_L28_np = h1[b_ar, last_idx, :].numpy().copy()
                    elif li == 13:
                        h_L35_np = h1[b_ar, last_idx, :].numpy().copy()
                    elif li == 18:
                        h_L40_np = h1[b_ar, last_idx, :].numpy().copy()
                H_p1 = np.stack([h_L10_np, h_L21_np, h_L28_np, h_L35_np, h_L40_np], axis=1)
                ts_s2 = time.perf_counter_ns()
                tu_s2 = utc_now_iso()
                l40_route_mask_all = None
                for t_h in (3, 4):  # L35 and L40
                    pa_h = b_all.obs.predict_prefix(H_p1[:, : t_h + 1, :], t_h)
                    pn_h = b_n13.obs.predict_prefix(H_p1[:, : t_h + 1, :], t_h)
                    sh_ah = b_all.shuf_bank.predict_prefix_1d(H_p1[:, : t_h + 1, :], t_h)
                    sh_nh = b_n13.shuf_bank.predict_prefix_1d(H_p1[:, : t_h + 1, :], t_h)
                    tau70_a = b_all.obs.tau_margin_grid_1d[t_h]["cov_70"]
                    tau70_n = b_n13.obs.tau_margin_grid_1d[t_h]["cov_70"]
                    if t_h == 4:
                        l40_route_mask_all = (pa_h["prob_fail_1d"] >= 0.5)
                    for bi, it in enumerate(chunk):
                        pfa, pfn = float(pa_h["prob_fail_1d"][bi]), float(pn_h["prob_fail_1d"][bi])
                        _append_dec({
                            "play_idx": start + bi, "split": it.split, "root_id": it.root_id, "variant": it.variant, "regime": it.regime,
                            "stage": "STAGE_2_PRE_TERMINAL_PASS1", "horizon_t": t_h, "layer": LAYER_MAP[t_h], "ts_monotonic_ns": ts_s2, "ts_utc": tu_s2,
                            "all_w1d": round(pfa, 6), "all_ood_abstain": bool(pa_h["ood_abstain"][bi]),
                            "all_route_cal50": bool(pfa >= 0.5), "all_route_cov70_fail_or_abst": bool((pfa >= 0.5) or (abs(pfa - 0.5) < tau70_a)),
                            "all_p0_conf_router": round(float(p0_ra[bi]), 6), "all_shuf32": [round(float(x), 4) for x in sh_ah[:, bi]],
                            "n13_w1d": round(pfn, 6), "n13_ood_abstain": bool(pn_h["ood_abstain"][bi]),
                            "n13_route_cal50": bool(pfn >= 0.5), "n13_route_cov70_fail_or_abst": bool((pfn >= 0.5) or (abs(pfn - 0.5) < tau70_n)),
                            "n13_p0_conf_router": round(float(p0_rn[bi]), 6), "n13_shuf32": [round(float(x), 4) for x in sh_nh[:, bi]],
                        })
                f_dec.flush(); os.fsync(f_dec.fileno())

                # -------- STAGE 3: BASE TERMINAL COMPLETION (L41..L43 + lm_head) --------
                for li in range(19, runner.num_layers):
                    h1 = runner._run_layer(h1, li, 1, cos_b, sin_b, kv_base, noop_bus, use_npu=True)
                h_exit1_full = _rms_norm_f32(h1, runner._final_norm_w, runner.rms_eps).to(torch.bfloat16).float()
                lg_base2 = runner.store.lm_head(h_exit1_full[b_ar, last_idx].to(torch.bfloat16).unsqueeze(1), use_npu=True)[:, 0, :].float()
                dt_base2 = time.perf_counter() - t_b0
                lat_base2_list.append(dt_base2 / B)
                ts_s3 = time.perf_counter_ns()
                tu_s3 = utc_now_iso()

                term_conf4 = np.empty((B, 4), dtype=np.float32)
                for bi in range(B):
                    r2 = lg_base2[bi]
                    d2 = float((r2[TRUE_ID] - r2[FALSE_ID]).item())
                    t2 = torch.topk(r2, 2).values
                    lp2 = F.log_softmax(r2, dim=-1)
                    p2 = lp2.exp()
                    term_conf4[bi] = [abs(d2), float((t2[0] - t2[1]).item()), float(p2.max().item()), float((p2 * lp2).sum().item())]
                term_ra = apply_frozen_router_head(term_conf4, b_all.router_term_conf)
                term_rn = apply_frozen_router_head(term_conf4, b_n13.router_term_conf)

                # -------- STAGE 4: COUNTERFACTUAL EXTRA PASSES (+1 EBR loop pass; +loop3 neg ctrl on first 64 plays!) --------
                lg_loop3 = None
                dt_loop3 = None
                if start < 64:
                    t_l3 = time.perf_counter()
                    h2 = h_exit1_full.clone()
                    for li in range(runner.num_layers):
                        h2 = runner._run_layer(h2, li, 2, cos_b, sin_b, kv_base, noop_bus, use_npu=True)
                    h2 = _rms_norm_f32(h2, runner._final_norm_w, runner.rms_eps).to(torch.bfloat16).float()
                    lg_loop3 = runner.store.lm_head(h2[b_ar, last_idx].to(torch.bfloat16).unsqueeze(1), use_npu=True)[:, 0, :].float()
                    dt_loop3 = time.perf_counter() - t_l3
                del kv_base

                lg_ebr_all, dt_ea, rdh_ea = None, None, None
                lg_ebr_ood_map: dict[int, torch.Tensor] = {}
                dt_eo = None
                if chunk[0].split == "fresh_ctrl_n1n4_64r":
                    lg_ebr_all, dt_ea, rdh_ea = run_ebr_replay_pass1(
                        runner, h_after_l0, h_mid_full, last_idx, pkv_ebr_all, prefix_len, _rms_norm_f32, noop_bus, ebr_all, expand_prefix_kv_cache
                    )
                    lat_ebr_list.append(dt_ea / B)
                    # Also run ebr_ood strictly on the N4 plays in this batch so all 60 N4 roots have exact ebr_ood outcomes!
                    n4_idx = [bi for bi, it in enumerate(chunk) if it.regime == "N4_independent_prose"]
                    if n4_idx:
                        idx_t = torch.tensor(n4_idx, dtype=torch.long)
                        lg_eo_sub, dt_eo, _ = run_ebr_replay_pass1(
                            runner, h_after_l0[idx_t], h_mid_full[idx_t], last_idx[idx_t], pkv_ebr_ood, prefix_len, _rms_norm_f32, noop_bus, ebr_ood, expand_prefix_kv_cache
                        )
                        for k_i, bi in enumerate(n4_idx):
                            lg_ebr_ood_map[bi] = lg_eo_sub[k_i]
                    # On batch 0, ALSO benchmark actual live selective-subset EBR latency vs full-batch EBR latency!
                    if start == 0 and l40_route_mask_all is not None and np.any(l40_route_mask_all):
                        sel_idx = [int(i) for i in np.where(l40_route_mask_all)[0]]
                        st_t = torch.tensor(sel_idx, dtype=torch.long)
                        _, dt_sel, _ = run_ebr_replay_pass1(
                            runner, h_after_l0[st_t], h_mid_full[st_t], last_idx[st_t], pkv_ebr_all, prefix_len, _rms_norm_f32, noop_bus, ebr_all, expand_prefix_kv_cache
                        )
                        live_selective_bench = {
                            "batch_size_total": B,
                            "routed_by_nk_wbs_1d_L40_cal50": len(sel_idx),
                            "full_batch_ebr_replay_sec": round(dt_ea, 3),
                            "selective_routed_ebr_replay_sec": round(dt_sel, 3),
                            "measured_ebr_wall_speedup_x": round(dt_ea / max(dt_sel, 1e-6), 3),
                            "measured_ebr_time_saved_pct": round(100.0 * (1.0 - dt_sel / max(dt_ea, 1e-6)), 2),
                        }
                        print(f"  [LIVE SELECTIVE WALL BENCH] routed={len(sel_idx)}/{B} | full_ebr={dt_ea:.2f}s vs sel_ebr={dt_sel:.2f}s ({live_selective_bench['measured_ebr_wall_speedup_x']}x faster)", flush=True)
                else:
                    lg_eo_full, dt_eo, _ = run_ebr_replay_pass1(
                        runner, h_after_l0, h_mid_full, last_idx, pkv_ebr_ood, prefix_len, _rms_norm_f32, noop_bus, ebr_ood, expand_prefix_kv_cache
                    )
                    lat_ebr_list.append(dt_eo / B)
                    for bi in range(B):
                        lg_ebr_ood_map[bi] = lg_eo_full[bi]

                ts_s4 = time.perf_counter_ns()
                tu_s4 = utc_now_iso()
                assert ts_frozen_ns < ts_s1 < ts_s2 < ts_s3 < ts_s4
                assert not torch.cuda.is_initialized()

                n_b2_ok, n_ebr_ok, n_l3_ok = 0, 0, 0
                for bi, it in enumerate(chunk):
                    r1, r2 = lg_p1[bi], lg_base2[bi]
                    d1_v = float((r1[TRUE_ID] - r1[FALSE_ID]).item())
                    d2_v = float((r2[TRUE_ID] - r2[FALSE_ID]).item())
                    p2_txt = tok.decode([int(r2.argmax().item())]).strip()
                    ok1 = int(("True" if d1_v >= 0.0 else "False") == it.gold_str)
                    ok2 = int(p2_txt == it.gold_str)
                    n_b2_ok += ok2
                    t_name = "CORRECT_REVISION" if ((not ok1) and ok2) else ("REGRESSION" if (ok1 and not ok2) else ("STABLE_VALID" if (ok1 and ok2) else "STABLE_WRONG"))

                    ea_txt, ea_ok, ea_fmt = None, None, None
                    if lg_ebr_all is not None:
                        ea_txt = tok.decode([int(lg_ebr_all[bi].argmax().item())]).strip()
                        ea_fmt = bool(ea_txt in ("True", "False"))
                        ea_ok = int(ea_txt == it.gold_str)
                        n_ebr_ok += ea_ok

                    eo_txt, eo_ok, eo_fmt = None, None, None
                    if bi in lg_ebr_ood_map:
                        eo_txt = tok.decode([int(lg_ebr_ood_map[bi].argmax().item())]).strip()
                        eo_fmt = bool(eo_txt in ("True", "False"))
                        eo_ok = int(eo_txt == it.gold_str)
                        if lg_ebr_all is None:
                            n_ebr_ok += eo_ok

                    l3_txt, l3_ok, l3_fmt = None, None, None
                    if lg_loop3 is not None:
                        l3_txt = tok.decode([int(lg_loop3[bi].argmax().item())]).strip()
                        l3_fmt = bool(l3_txt in ("True", "False"))
                        l3_ok = int(l3_txt == it.gold_str)
                        n_l3_ok += l3_ok

                    f_out.write(json.dumps({
                        "play_idx": start + bi, "split": it.split, "root_id": it.root_id, "variant": it.variant, "regime": it.regime,
                        "is_rewrite": it.is_rewrite, "passage_sha256": it.passage_sha256, "gold_str": it.gold_str,
                        "base2_pred_text": p2_txt, "base2_format_ok": bool(p2_txt in ("True", "False")),
                        "base2_ok1_bin": bool(ok1), "base2_ok": ok2, "y_fail": 1 - ok2,
                        "transition_class": t_name, "y_cls": CLASS_TO_ID[t_name],
                        "term_conf_router_all": round(float(term_ra[bi]), 6),
                        "term_conf_router_n13": round(float(term_rn[bi]), 6),
                        "ebr_all_pred_text": ea_txt, "ebr_all_format_ok": ea_fmt, "ebr_all_ok": ea_ok,
                        "ebr_ood_pred_text": eo_txt, "ebr_ood_format_ok": eo_fmt, "ebr_ood_ok": eo_ok,
                        "loop3_pred_text": l3_txt, "loop3_format_ok": l3_fmt, "loop3_ok": l3_ok,
                        "ts_stage1_ns": ts_s1, "ts_stage2_ns": ts_s2, "ts_stage3_ns": ts_s3, "ts_stage4_ns": ts_s4,
                        "ts_stage3_utc": tu_s3, "ts_stage4_utc": tu_s4,
                    }, sort_keys=True, separators=(",", ":")) + "\n")
                    n_out_lines += 1
                f_out.flush(); os.fsync(f_out.fileno())
                l3_s = f" | loop3={n_l3_ok / B:.3f}" if lg_loop3 is not None else ""
                print(
                    f"  [LIVE CTRL NPU] {end:3d}/{n_total} ({chunk[0].split:23s}) b2={n_b2_ok / B:.3f} -> ebr={n_ebr_ok / B:.3f}{l3_s} | "
                    f"dt_b2={dt_base2:.1f}s dt_ebr={(dt_ea or dt_eo):.1f}s | fsync S1<S2<S3<S4",
                    flush=True,
                )

        npu_sec = time.perf_counter() - t_npu0
    finally:
        runner.close()
        backend.close()

    rr = {
        "schema": "NK-SPIRAL-05-LIVE-CONTROL-NPU-RECEIPT/v1",
        "model_repo": "Nanbeige/Nanbeige4.3-3B",
        "source_commit_pin": "1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "hardware": "AMD Ryzen AI XDNA2 NPU (nanbeige-4.3-3b-npu)",
        "discrete_gpu_vram_mib": 0.0,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "paid_compute_usd": 0.0,
        "model_load_sec": round(load_s, 2),
        "prefix_kv_build_sec": round(prefix_s, 2),
        "live_npu_sec": round(npu_sec, 2),
        "mean_base2_sec_per_play": round(float(np.mean(lat_base2_list)), 3) if lat_base2_list else None,
        "mean_ebr_replay_sec_per_play": round(float(np.mean(lat_ebr_list)), 3) if lat_ebr_list else None,
        "live_selective_batch_benchmark": live_selective_bench,
        "fresh_roots_total": 108,
        "fresh_plays_total": n_total,
        "pre_terminal_decision_lines": n_dec_lines,
        "control_outcome_lines": n_out_lines,
        "hash_chain_anchor_sha256": chain_anchor,
        "hash_chain_head_sha256": chain_prev,
        "disjointness_audit": disj,
        "sealed_reserve_firewall": guard.summary(),
    }
    rr_txt = json.dumps(rr, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(rr_txt, "live_control_npu_receipt.json")
    (rec_dir / "live_control_npu_receipt.json").write_text(rr_txt, encoding="utf-8", newline="\n")
    print(f"[NK-SPIRAL-05 LIVE NPU COMPLETE] plays={n_total} | dec_lines={n_dec_lines} | npu={npu_sec:.1f}s | cuda=False | sealed_reads=0", flush=True)


if __name__ == "__main__":
    main()
