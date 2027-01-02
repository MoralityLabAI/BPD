#!/usr/bin/env python3
"""BD-EXIT-02 Phase A: Extract `train` + `cal` Features ONLY (NEVER touches `test`!).

Extracts BOTH `typed` (#487 A->B->M->C preserving) AND `native_prefix` (#488 -> C8) schedules
on the identical 6-family balanced cohort (`gimme_kv_recall`, `gimme_kv_early_prior`, `gimme_logic_dep`,
`sc_kv_late_overwrite`, `sc_lineage_override`, `sc_kv_double_flip`) for `30m_q2_ord` and `30m_q1_ord`.
Saves compact `.npz` + `_meta.json` into `--cache-dir` (outside git).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_02.cohorts import build_reconciliation_cohorts  # noqa: E402
from bd_exit_02.schedules import C8, get_ladder  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_r487():
    pkg = types.ModuleType("deli_overlay")
    res = types.ModuleType("deli_overlay.resources")
    res.sha256_file = _sha256_file
    pkg.resources = res
    sys.modules.setdefault("deli_overlay", pkg)
    sys.modules.setdefault("deli_overlay.resources", res)
    spec = importlib.util.spec_from_file_location("runner_487_orig", ROOT / "bd_exit_02" / "runner_487_orig.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runner_487_orig"] = mod
    spec.loader.exec_module(mod)
    return mod.TrainedGimmeBF16Runner


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm().item()), float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def _make_ortho_unit(base: torch.Tensor, *avoid: torch.Tensor) -> torch.Tensor:
    v = base.float().clone()
    for _ in range(2):
        for av in avoid:
            n2 = float(torch.dot(av, av).item())
            if n2 > 1e-12:
                v = v - (torch.dot(v, av) / n2) * av
    nv = float(v.norm().item())
    if nv < 1e-12:
        v = torch.zeros_like(base, dtype=torch.float32)
        v[0] = 1.0
        return v
    return v / nv


def readout_cands(runner: Any, h_last: torch.Tensor, cand_ids: list[int]) -> torch.Tensor:
    xf = h_last.float()
    hn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + runner.rms_norm_eps) * runner._final_norm_w1
    wc = runner.weights["model.embed_tokens.weight"][cand_ids].float()
    return torch.matmul(wc, hn)


def extract_arm(
    arm_name: str,
    model_dir: Path,
    tok: Any,
    cohorts: dict[str, Any],
    cache_dir: Path,
    device: str,
    R487: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    runner = R487(arm_name, model_dir, device=device)
    H = runner.hidden_size
    embed_w = runner.weights["model.embed_tokens.weight"]
    print(f"[ExtractTrainCal] Loaded {arm_name} (sha={runner.weights_sha256[:16]}) on {runner.device}", flush=True)

    # Fixed deterministic stage-seeded transverse probe directions (zero prompt/label dependence!)
    stage_seeds = []
    for k in range(8):
        g = torch.Generator(device="cpu").manual_seed(2027909000 + k * 97)
        stage_seeds.append(torch.randn(H, generator=g, dtype=torch.float32).to(runner.device))

    ladders = {st: get_ladder(arm_name, st) for st in ("typed", "native_prefix")}
    stage_k_to_typed = {d["stage_k"]: d for d in ladders["typed"]}
    stage_k_to_pref = {d["stage_k"]: d for d in ladders["native_prefix"]}

    cache_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema": "bd-exit-02-train-cal-extraction-v1",
        "arm_name": arm_name,
        "weights_sha256_before": runner.weights_sha256,
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "splits": {},
    }

    for sp in ("train", "cal"):
        # STRICTLY refuse `test` in offline extraction!
        assert sp in ("train", "cal")
        plays = cohorts["splits"][sp]
        n_p = len(plays)
        ts = time.perf_counter()

        # Store per-schedule arrays aligned to each schedule's exact decision ladder
        store: dict[str, dict[str, np.ndarray]] = {}
        for st in ("typed", "native_prefix"):
            ns = len(ladders[st])
            store[st] = {
                "h_last_dec": np.zeros((n_p, ns, H), dtype=np.float32),
                "jvp6": np.zeros((n_p, ns, 6), dtype=np.float32),
                "pred_exit": np.zeros((n_p, ns), dtype=np.int8),
                "correct_exit": np.zeros((n_p, ns), dtype=np.int8),
                "margin_exit": np.zeros((n_p, ns), dtype=np.float32),
                "margin_lens": np.zeros((n_p, ns), dtype=np.float32),
            }
        gt_idx_arr = np.zeros((n_p,), dtype=np.int8)
        n_cands_arr = np.zeros((n_p,), dtype=np.int8)
        seq_len_arr = np.zeros((n_p,), dtype=np.int32)
        meta_plays = []

        for i, p in enumerate(plays):
            ids = tok(p["prompt"], return_tensors="pt", add_special_tokens=p["add_special_tokens"])["input_ids"].to(runner.device)
            cands = [int(tok.encode(cs, add_special_tokens=False)[0]) for cs in p["cand_strs"]]
            S = int(ids.shape[1])
            gt = int(p["gold_cand_idx"])
            cos, sin = runner.rope(S)

            with torch.inference_mode():
                h_emb = runner.embed(ids)
                h_prev_last = h_emb[0, -1].clone()
                h = h_emb
                for v in range(4):
                    h, _ = runner.run_physical_block(h, runner.physical_order[v], cos, sin, return_prefix_cache=False)
                prev_delta = h[0, -1] - h_prev_last

                # Cache trunk states & JVP6 once per trunk stage k=0..7, and collect tails for batched C8!
                h_states: list[torch.Tensor] = []
                jvp6_by_k: list[np.ndarray] = []
                ml_by_k: list[float] = []
                wc = embed_w[cands].float()

                for k in range(8):
                    h_in_last = h[0, -1].clone()
                    h_in_norm = float(h_in_last.norm().item())
                    need_jvp = (k in stage_k_to_typed) or (k in stage_k_to_pref)
                    stage_caches = []
                    for off in range(4):
                        v_idx = 4 + 4 * k + off
                        h, c = runner.run_physical_block(h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=need_jvp)
                        if need_jvp and c is not None:
                            stage_caches.append(c)

                    h_out_last = h[0, -1].clone()
                    delta_k = h_out_last - h_in_last
                    disp_abs = float(delta_k.norm().item())

                    # Unsupervised top1-top2 contrast direction from candidate logit lens (zero gold-label leakage!)
                    lg_lens = readout_cands(runner, h_out_last, cands)
                    top2_v, top2_i = torch.topk(lg_lens, k=2)
                    ml = float((top2_v[0] - top2_v[1]).item())
                    contrast_dir = wc[int(top2_i[0])] - wc[int(top2_i[1])]
                    contrast_dir = contrast_dir / (contrast_dir.norm() + 1e-8)

                    # Exact #487 [6, 1, H] centered-FD 3-direction JVP probe
                    prev_d_norm = float(prev_delta.norm().item())
                    u_k = (prev_delta / prev_d_norm) if prev_d_norm > 1e-12 else _make_ortho_unit(stage_seeds[k], h_in_last)
                    w_o = _make_ortho_unit(stage_seeds[k], h_in_last, u_k)
                    w_r = _make_ortho_unit(contrast_dir, h_in_last)
                    eps = 1e-3 * max(h_in_norm, 1.0)
                    pert = torch.stack([
                        h_in_last + eps * u_k, h_in_last - eps * u_k,
                        h_in_last + eps * w_o, h_in_last - eps * w_o,
                        h_in_last + eps * w_r, h_in_last - eps * w_r,
                    ], dim=0).unsqueeze(1)
                    yp = runner.run_stage_last_token_cached(pert, stage_caches)[:, 0, :]
                    ju = (yp[0] - yp[1]) / (2.0 * eps)
                    jo = (yp[2] - yp[3]) / (2.0 * eps)
                    jr = (yp[4] - yp[5]) / (2.0 * eps)
                    jp = ju * prev_d_norm
                    jvp6 = np.array([
                        float((delta_k - jp).norm().item() / (disp_abs + float(jp.norm().item()) + 1e-8)),
                        float(ju.norm().item()),
                        _cos_sim(delta_k, ju),
                        float((jo - w_o).norm().item()),
                        float(jo.norm().item()),
                        float((jr - w_r).norm().item()),
                    ], dtype=np.float32)

                    h_states.append(h.clone())
                    jvp6_by_k.append(jvp6)
                    ml_by_k.append(ml)
                    prev_delta = delta_k

                # Batch ALL 8 native_prefix C8 tails in a single [8, S, H] forward!
                hb_pref = torch.cat(h_states, dim=0)
                cos_b, sin_b = cos.expand(8, -1, -1), sin.expand(8, -1, -1)
                for ph in C8:
                    hb_pref, _ = runner.run_physical_block(hb_pref, ph, cos_b, sin_b, return_prefix_cache=False)
                for k, d in enumerate(ladders["native_prefix"]):
                    lg = readout_cands(runner, hb_pref[k, -1], cands)
                    t2 = torch.topk(lg, k=2).values
                    pred = int(torch.argmax(lg).item())
                    store["native_prefix"]["h_last_dec"][i, k] = h_states[k][0, -1].cpu().numpy()
                    store["native_prefix"]["jvp6"][i, k] = jvp6_by_k[k]
                    store["native_prefix"]["pred_exit"][i, k] = pred
                    store["native_prefix"]["correct_exit"][i, k] = int(pred == gt)
                    store["native_prefix"]["margin_exit"][i, k] = float((t2[0] - t2[1]).item())
                    store["native_prefix"]["margin_lens"][i, k] = ml_by_k[k]

                # Execute typed tails (sharing the already-computed C8 outputs wherever tail == C8!)
                for step_i, d in enumerate(ladders["typed"]):
                    sk = d["stage_k"]
                    if d["tail"] == C8:
                        pred = int(store["native_prefix"]["pred_exit"][i, sk])
                        m_ex = float(store["native_prefix"]["margin_exit"][i, sk])
                    else:
                        ht = h_states[sk]
                        for ph in d["tail"]:
                            ht, _ = runner.run_physical_block(ht, ph, cos, sin, return_prefix_cache=False)
                        lg = readout_cands(runner, ht[0, -1], cands)
                        t2 = torch.topk(lg, k=2).values
                        pred = int(torch.argmax(lg).item())
                        m_ex = float((t2[0] - t2[1]).item())
                    store["typed"]["h_last_dec"][i, step_i] = h_states[sk][0, -1].cpu().numpy()
                    store["typed"]["jvp6"][i, step_i] = jvp6_by_k[sk]
                    store["typed"]["pred_exit"][i, step_i] = pred
                    store["typed"]["correct_exit"][i, step_i] = int(pred == gt)
                    store["typed"]["margin_exit"][i, step_i] = m_ex
                    store["typed"]["margin_lens"][i, step_i] = ml_by_k[sk]

            gt_idx_arr[i] = gt
            n_cands_arr[i] = len(cands)
            seq_len_arr[i] = S
            meta_plays.append({
                "play_id": p["play_id"], "root_id": p["root_id"], "family": p["family"],
                "style": p["style"], "is_fc_trap": bool(p["is_fc_trap"]), "play_kind": p["play_kind"],
                "gold_cand_idx": gt, "n_cands": len(cands), "seq_len": S,
            })
            if (i + 1) % 48 == 0 or (i + 1) == n_p:
                print(f"  [{arm_name}/{sp}] {i+1}/{n_p} ({time.perf_counter()-ts:.1f}s)", flush=True)

        sp_rec: dict[str, Any] = {"n_plays": n_p, "elapsed_s": round(time.perf_counter() - ts, 2), "schedules": {}}
        for st in ("typed", "native_prefix"):
            npz_p = cache_dir / f"{arm_name}_{st}_{sp}.npz"
            np.savez_compressed(
                npz_p,
                **store[st],
                gt_idx=gt_idx_arr,
                n_cands=n_cands_arr,
                seq_len=seq_len_arr,
            )
            accs = [round(float(np.mean(store[st]["correct_exit"][:, s])), 4) for s in range(len(ladders[st]))]
            sp_rec["schedules"][st] = {
                "npz": npz_p.name,
                "npz_sha256": _sha256_file(npz_p),
                "acc_by_step": accs,
                "full_acc": accs[-1],
            }
            print(f"  [{arm_name}/{sp}/{st}] acc_by_step={[round(100*a,1) for a in accs]}", flush=True)

        meta_p = cache_dir / f"{arm_name}_{sp}_meta.json"
        meta_p.write_text(json.dumps({"plays": meta_plays}, indent=2) + "\n", encoding="utf-8")
        receipt["splits"][sp] = sp_rec

    receipt["weights_sha256_after"] = runner.verify_weights_unchanged()
    receipt["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p = ROOT / "receipts" / f"train_cal_extract_{arm_name}.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    del runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[ExtractTrainCal] Saved {out_p.name} in {receipt['elapsed_s']}s", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--train-roots", type=int, default=16)
    ap.add_argument("--cal-roots", type=int, default=12)
    ap.add_argument("--test-roots", type=int, default=20)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    cohorts = build_reconciliation_cohorts(
        tok,
        roots_per_family_split={"train": args.train_roots, "cal": args.cal_roots, "test": args.test_roots},
    )
    (ROOT / "receipts" / "cohort_manifest.json").write_text(
        json.dumps(cohorts["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    R487 = load_r487()
    for arm, mdir in (("30m_q2_ord", args.q2_dir), ("30m_q1_ord", args.q1_dir)):
        extract_arm(arm, mdir, tok, cohorts, args.cache_dir, args.device, R487)


if __name__ == "__main__":
    main()
