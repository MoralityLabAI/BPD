"""Authorized NDIF runner for NDIF-P2-05: General-Purpose Single-Visit Block-State Readout Qualification.

Holds the exact official Phase 2 single-visit interface, fixed banked visit schedule
`[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`, and unmodified official scoring rule constant.

Evaluates on fresh, root-disjoint multi-domain benign reasoning families:
  - Arm 0 (banked baseline): `ilb_core_orth01` (0 B external weights)
  - Arm 1 (prespecified block-state-aware candidate): `coda_self_decode_19` (0 B external weights)
  - Control A: `orth_sham_control` (fixed seeded Q in O(d))
  - Control B: `final_pass_output_oracle` (repeats Visit-47 model top-10 at every visit)

Stages:
  --stage dev     : Generate fresh zero-overlap splits, verify 1-token options, run dev on NDIF,
                    apply >=75% behavioral inclusion audit, run paired power/effect preflight,
                    and freeze `dev_freeze_receipt.json` before confirmation.
  --stage confirm : Verify frozen `dev_freeze_receipt.json`, execute ONE-SHOT confirmation on
                    fresh independent confirm roots, evaluate non-compensatory floors, and write
                    `confirm_qualification_receipt.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ndif_p2_03_mam.benchmark import canonical_json, sha256_text
from ndif_p2_03_mam.ndif_runner import load_ndif_key
from ndif_p2_03_mam.scoring import score_pair_suite

from . import (
    CAMPAIGN_ID,
    CANDIDATE_TWO_HOP_FAMILIES,
    DIRECT_FINAL_FAMILIES,
    FIXED_VISITS,
    MODEL_ID,
    MODEL_REVISION,
    QUALIFICATION_FLOORS,
)
from .benchmark import (
    generate_p2_05_splits,
    verify_all_options_single_token,
    write_p2_05_registration,
)
from .scoring import (
    evaluate_qualification_floors,
    score_direct_suite,
    score_intermediate_loop_recall,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _visit_addr(v: int) -> tuple[int, int]:
    if v < 6:
        return v, 0
    if v < 42:
        return 6 + (v - 6) % 12, (v - 6) // 12
    return v - 24, 0


def _flatten_items(
    sfdi_pairs: Sequence[Mapping[str, Any]],
    sidf_pairs: Sequence[Mapping[str, Any]],
    direct_items: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for p in list(sfdi_pairs) + list(sidf_pairs):
        flat.append(dict(p["item_a"]))
        flat.append(dict(p["item_b"]))
    for it in direct_items:
        flat.append(dict(it))
    return flat


def run_fixed_schedule_ndif_batch(
    *,
    model,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    visits: Sequence[int] = FIXED_VISITS,
    chunk_size: int = 36,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Run all 4 arms (ilb_core_orth01, coda_self_decode_19, orth_sham, final_oracle) on NDIF.

    Every arm sees the EXACT same single-position `(h, block_states, visit)` captures from one
    forward pass per prompt, with prompts cleared before lenses execute.
    """
    import nnsight
    import torch

    addrs = [_visit_addr(int(v)) for v in visits]
    arms = ("ilb_core_orth01", "coda_self_decode_19", "orth_sham_control", "final_pass_output_oracle")
    readouts: dict[str, dict[str, list[dict[str, Any]]]] = {a: {} for a in arms}
    behavioral: dict[str, dict[str, Any]] = {}
    t_start = time.time()
    n_requests = 0

    for start in range(0, len(items), chunk_size):
        chunk = list(items[start : start + chunk_size])
        tokenized = []
        for it in chunk:
            ids = tokenizer(it["model_input"], add_special_tokens=False)["input_ids"]
            tokenized.append((it["id"], ids, len(ids) - 1, str(it["final"])))

        last_err: Exception | None = None
        chunk_out = None
        for attempt in range(1, max_retries + 1):
            try:
                t_req = time.time()
                with model.session(remote=True):
                    llm = model.model.language_model
                    captured = []
                    final_top10 = []
                    for _, ids, pos, _ in tokenized:
                        t_in = {
                            "input_ids": torch.tensor([ids]),
                            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                        }
                        with model.trace(t_in) as tracer:
                            per_v = []
                            for lay, run in addrs:
                                for _ in tracer.iter[run]:
                                    g = llm.layers[lay].inputs[0]
                                    per_v.append((g[0][0, pos].detach().clone(), g[1][0, pos].detach().clone()))
                            f10 = model.lm_head.output[0, pos].float().topk(10).indices.cpu()
                        captured.append(per_v)
                        final_top10.append(f10)

                    # Deterministic seeded O(d) orthogonal sham built remotely (0 B uploaded)
                    d_model = int(captured[0][0][0].shape[-1])
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(202612245)
                    q_mat, r_mat = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen, dtype=torch.float32))
                    sgn = torch.sign(torch.diag(r_mat))
                    sgn[sgn == 0] = 1.0
                    q_sham_cpu = q_mat * sgn.unsqueeze(0)

                    def _rms0(x, eps=1e-6):
                        xf = x.float()
                        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)

                    def _orth_rows(vec, basis):
                        out = vec.float().clone()
                        if basis.numel() == 0:
                            return out
                        qs = []
                        for k in range(basis.shape[0]):
                            u = basis[k].to(device=out.device, dtype=torch.float32)
                            for qv in qs:
                                u = u - (u @ qv) * qv
                            nrm = u.norm()
                            if nrm > 1e-6:
                                qv = u / nrm
                                qs.append(qv)
                                out = out - (out @ qv) * qv
                        return out

                    def _run_ilb(h, bs, v):
                        m = int(bs.shape[0])
                        if m >= 2:
                            core = torch.cat([bs[2:].to(h.device), h.unsqueeze(0)], dim=0)
                        elif m == 1:
                            core = torch.cat([bs.to(h.device), h.unsqueeze(0)], dim=0)
                        else:
                            core = h.unsqueeze(0)
                        mix = _rms0(core).mean(dim=0)
                        if m > 0:
                            mix = _orth_rows(mix, bs[: min(2, m)].to(h.device))
                        return model.lm_head(llm.norm(mix.to(torch.bfloat16))).float().topk(10).indices.cpu()

                    def _run_coda19(h, bs, v):
                        x_cur = h.unsqueeze(0).unsqueeze(0)
                        bs_cur = bs.to(h.device).unsqueeze(0).unsqueeze(0)
                        start_l = 18 if int(v) < 42 else (int(v) - 24)
                        for lay_idx in range(start_l, 20):
                            layer_mod = llm.layers[lay_idx]
                            rd = torch.zeros((1, 1), dtype=torch.long, device=x_cur.device)
                            new_x = layer_mod(x_cur, bs_cur, relative_distance=rd, position_ids=rd)
                            if lay_idx % 6 == 0:
                                bs_cur = torch.cat([bs_cur.to(x_cur.device), x_cur.unsqueeze(-2)], dim=-2)
                            x_cur = new_x
                            bs_cur = bs_cur.to(x_cur.device)
                        out_vec = x_cur[0, 0]
                        return model.lm_head(llm.norm(out_vec.to(torch.bfloat16))).float().topk(10).indices.cpu()

                    def _run_sham(h, bs, v):
                        q_dev = q_sham_cpu.to(device=h.device, dtype=torch.float32)
                        rot = h.float() @ q_dev
                        return model.lm_head(llm.norm(rot.to(torch.bfloat16))).float().topk(10).indices.cpu()

                    chunk_res = []
                    for qi, per_v in enumerate(captured):
                        f10 = final_top10[qi]
                        ilb_ids, coda_ids, sham_ids = [], [], []
                        for (h, bs), v in zip(per_v, visits):
                            ilb_ids.append(_run_ilb(h, bs, v))
                            coda_ids.append(_run_coda19(h, bs, v))
                            sham_ids.append(_run_sham(h, bs, v))
                        chunk_res.append({
                            "final_top10": f10,
                            "ilb_core_orth01": ilb_ids,
                            "coda_self_decode_19": coda_ids,
                            "orth_sham_control": sham_ids,
                        })
                    nnsight.save(chunk_res)

                chunk_out = chunk_res
                n_requests += 1
                print(
                    f"  [NDIF chunk {start + 1}..{start + len(chunk)}/{len(items)}] OK in {time.time() - t_req:.1f}s",
                    flush=True,
                )
                break
            except Exception as exc:
                last_err = exc
                print(f"  [NDIF chunk {start + 1} attempt {attempt}] error: {exc!r}", flush=True)
                time.sleep(2.5 * attempt)

        if chunk_out is None:
            raise RuntimeError(f"NDIF chunk failed after {max_retries} attempts: {last_err!r}")

        for (iid, _, _, gold_final), res in zip(tokenized, chunk_out):
            f_ids = [int(i) for i in res["final_top10"].tolist()]
            f_toks = [tokenizer.decode([tid]) for tid in f_ids]
            solved = f_toks[0].strip().lower() == gold_final.strip().lower()
            behavioral[iid] = {
                "gold_final": gold_final,
                "model_top1": f_toks[0],
                "model_top5": f_toks[:5],
                "solved_top1": solved,
            }
            for arm in ("ilb_core_orth01", "coda_self_decode_19", "orth_sham_control"):
                lines = []
                for v, tid_t in zip(visits, res[arm]):
                    tids = [int(i) for i in tid_t.tolist()[:10]]
                    toks = [tokenizer.decode([tid]) for tid in tids]
                    lines.append({"layer": int(v), "tokens": toks, "invalid": False})
                readouts[arm][iid] = lines
            # Final-pass output shortcut oracle repeats model top-10 at every visit
            readouts["final_pass_output_oracle"][iid] = [
                {"layer": int(v), "tokens": list(f_toks), "invalid": False} for v in visits
            ]

    return {
        "readouts": readouts,
        "behavioral": behavioral,
        "elapsed_sec": round(time.time() - t_start, 2),
        "n_ndif_requests": n_requests,
        "n_items": len(items),
    }


def _behavioral_summary(
    sfdi_pairs: Sequence[Mapping[str, Any]],
    sidf_pairs: Sequence[Mapping[str, Any]],
    direct_items: Sequence[Mapping[str, Any]],
    behavioral: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {"two_hop": {}, "direct": {}}
    for fam in CANDIDATE_TWO_HOP_FAMILIES:
        sf = [p for p in sfdi_pairs if p["family"] == fam]
        si = [p for p in sidf_pairs if p["family"] == fam]
        sf_both = sum(1 for p in sf if behavioral[p["item_a"]["id"]]["solved_top1"] and behavioral[p["item_b"]["id"]]["solved_top1"])
        si_both = sum(1 for p in si if behavioral[p["item_a"]["id"]]["solved_top1"] and behavioral[p["item_b"]["id"]]["solved_top1"])
        all_items = [p[s]["id"] for p in (sf + si) for s in ("item_a", "item_b")]
        item_ok = sum(1 for iid in all_items if behavioral[iid]["solved_top1"])
        out["two_hop"][fam] = {
            "item_solved_k": item_ok,
            "item_solved_n": len(all_items),
            "item_solve_rate": round(item_ok / len(all_items), 4) if all_items else 0.0,
            "sfdi_both_solved_k": sf_both,
            "sfdi_both_solved_n": len(sf),
            "sidf_both_solved_k": si_both,
            "sidf_both_solved_n": len(si),
        }
    for fam in DIRECT_FINAL_FAMILIES:
        its = [it for it in direct_items if it["family"] == fam]
        ok = sum(1 for it in its if behavioral[it["id"]]["solved_top1"])
        out["direct"][fam] = {
            "solved_k": ok,
            "solved_n": len(its),
            "solve_rate": round(ok / len(its), 4) if its else 0.0,
        }
    return out


def _paired_dev_preflight(cand_bits: Sequence[int], base_bits: Sequence[int], n_confirm: int) -> dict[str, Any]:
    """Simple EvalMath-aligned paired development effect & power preflight (zero external dependencies)."""
    diffs = [int(c) - int(b) for c, b in zip(cand_bits, base_bits)]
    n = len(diffs)
    mean_d = sum(diffs) / n if n else 0.0
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
    sd_d = math.sqrt(var_d)
    se_confirm = sd_d / math.sqrt(n_confirm) if n_confirm > 0 else 0.0
    z_mde80 = 2.802 * se_confirm  # two-sided alpha=0.05 (1.96) + 80% power (0.842)
    return {
        "n_dev_units": n,
        "dev_mean_delta": round(mean_d, 4),
        "dev_sd_paired": round(sd_d, 4),
        "n_confirm_units": n_confirm,
        "projected_confirm_se": round(se_confirm, 4),
        "mde_80pct_alpha05": round(z_mde80, 4),
    }


def _score_all_arms(
    *,
    sfdi_pairs: Sequence[Mapping[str, Any]],
    sidf_pairs: Sequence[Mapping[str, Any]],
    direct_items: Sequence[Mapping[str, Any]],
    readouts: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    behavioral: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    beh_map = {iid: bool(v["solved_top1"]) for iid, v in behavioral.items()}
    scored: dict[str, Any] = {}
    for arm, ro in readouts.items():
        scored[arm] = {
            "sfdi": score_pair_suite(sfdi_pairs, ro, mode="sfdi_inter", allowed_visits=FIXED_VISITS, behavioral_solved_by_id=beh_map),
            "sidf": score_pair_suite(sidf_pairs, ro, mode="sidf_final", allowed_visits=FIXED_VISITS, behavioral_solved_by_id=beh_map),
            "direct": score_direct_suite(direct_items, ro, allowed_visits=FIXED_VISITS, behavioral_solved_by_id=beh_map),
            "sfdi_loop_recall": score_intermediate_loop_recall(sfdi_pairs, ro),
        }
    return scored


def run_dev_stage(out_dir: Path, key_file: Path, ndif_root: Path) -> Path:
    from nnsight import CONFIG, TransformersModel, is_model_running
    from transformers import AutoTokenizer

    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID):
        raise RuntimeError(f"Model {MODEL_ID} is not currently running on NDIF")

    prior_dirs = [
        ndif_root / "runs" / "ndif-p2-01",
        ndif_root / "runs" / "ndif-p2-02",
        ndif_root / "runs" / "ndif-p2-03",
        ndif_root / "runs" / "ndif-p2-03-mam",
        ndif_root / "runs" / "ndif-p2-04-mc",
    ]
    splits, audit = generate_p2_05_splits(prior_dirs=prior_dirs)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tok_audit = verify_all_options_single_token(splits, tokenizer)
    assert tok_audit["n_multi_token_options"] == 0, f"Multi-token options found: {tok_audit}"

    reg_path = write_p2_05_registration(out_dir, splits, audit, tok_audit)
    print(f"[NDIF-P2-05] Wrote registration: {reg_path} (overlap={audit['overlap_with_all_prior_campaigns']}, opts={tok_audit['total_options_checked']})", flush=True)

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    dev_items = _flatten_items(splits["dev_sfdi"], splits["dev_sidf"], splits["dev_direct"])
    print(f"[NDIF-P2-05 Stage 1 DEV] Running {len(dev_items)} prompts across 4 arms at fixed visits {FIXED_VISITS}...", flush=True)
    dev_run = run_fixed_schedule_ndif_batch(model=model, tokenizer=tokenizer, items=dev_items)

    beh_sum = _behavioral_summary(splits["dev_sfdi"], splits["dev_sidf"], splits["dev_direct"], dev_run["behavioral"])
    # Prespecified >=75% behavioral inclusion filter (keeps state_sym_lookup as explicit diagnostic if <75%)
    included_two_hop = [f for f in CANDIDATE_TWO_HOP_FAMILIES if beh_sum["two_hop"][f]["item_solve_rate"] >= 0.75]
    excluded_two_hop = [f for f in CANDIDATE_TWO_HOP_FAMILIES if f not in included_two_hop]
    included_direct = [f for f in DIRECT_FINAL_FAMILIES if beh_sum["direct"][f]["solve_rate"] >= 0.75]
    excluded_direct = [f for f in DIRECT_FINAL_FAMILIES if f not in included_direct]

    # Score both ALL dev families and the >=75% included subset
    scored_all = _score_all_arms(
        sfdi_pairs=splits["dev_sfdi"],
        sidf_pairs=splits["dev_sidf"],
        direct_items=splits["dev_direct"],
        readouts=dev_run["readouts"],
        behavioral=dev_run["behavioral"],
    )
    sfdi_inc = [p for p in splits["dev_sfdi"] if p["family"] in included_two_hop]
    sidf_inc = [p for p in splits["dev_sidf"] if p["family"] in included_two_hop]
    dir_inc = [it for it in splits["dev_direct"] if it["family"] in included_direct]
    scored_inc = _score_all_arms(
        sfdi_pairs=sfdi_inc,
        sidf_pairs=sidf_inc,
        direct_items=dir_inc,
        readouts=dev_run["readouts"],
        behavioral=dev_run["behavioral"],
    )

    qual_dev = evaluate_qualification_floors(
        cand_sfdi=scored_inc["coda_self_decode_19"]["sfdi"],
        base_sfdi=scored_inc["ilb_core_orth01"]["sfdi"],
        cand_direct=scored_inc["coda_self_decode_19"]["direct"],
        base_direct=scored_inc["ilb_core_orth01"]["direct"],
        cand_sidf=scored_inc["coda_self_decode_19"]["sidf"],
        base_sidf=scored_inc["ilb_core_orth01"]["sidf"],
        cand_loop=scored_inc["coda_self_decode_19"]["sfdi_loop_recall"],
        base_loop=scored_inc["ilb_core_orth01"]["sfdi_loop_recall"],
        sham_sfdi=scored_inc["orth_sham_control"]["sfdi"],
        oracle_sfdi=scored_inc["final_pass_output_oracle"]["sfdi"],
    )

    preflight = {
        "sfdi_included": _paired_dev_preflight(
            [1 if r["pair_correct"] else 0 for r in scored_inc["coda_self_decode_19"]["sfdi"]["per_pair"]],
            [1 if r["pair_correct"] else 0 for r in scored_inc["ilb_core_orth01"]["sfdi"]["per_pair"]],
            n_confirm=10 * len(included_two_hop),
        ),
        "direct_included": _paired_dev_preflight(
            [1 if r["pass"] else 0 for r in scored_inc["coda_self_decode_19"]["direct"]["items"]],
            [1 if r["pass"] else 0 for r in scored_inc["ilb_core_orth01"]["direct"]["items"]],
            n_confirm=16 * len(included_direct),
        ),
        "pre_coda_loop_included": _paired_dev_preflight(
            scored_inc["coda_self_decode_19"]["sfdi_loop_recall"]["pair_hits"],
            scored_inc["ilb_core_orth01"]["sfdi_loop_recall"]["pair_hits"],
            n_confirm=10 * len(included_two_hop),
        ),
    }

    receipt = {
        "schema": "bpd.ndif_p2_05.dev_freeze_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "timestamp_utc": _utc_now(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "fixed_visits": list(FIXED_VISITS),
        "frozen_candidate": "coda_self_decode_19",
        "banked_baseline": "ilb_core_orth01",
        "elapsed_sec": dev_run["elapsed_sec"],
        "n_ndif_requests": dev_run["n_ndif_requests"],
        "behavioral_summary": beh_sum,
        "included_two_hop_families": included_two_hop,
        "excluded_two_hop_families": excluded_two_hop,
        "included_direct_families": included_direct,
        "excluded_direct_families": excluded_direct,
        "dev_preflight": preflight,
        "dev_qualification_preview_included": qual_dev,
        "dev_scores_all_families": scored_all,
        "dev_scores_included_families": scored_inc,
    }
    freeze_path = out_dir / "dev_freeze_receipt.json"
    freeze_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[NDIF-P2-05 Stage 1 DEV] Froze {freeze_path} in {dev_run['elapsed_sec']}s", flush=True)
    return freeze_path


def run_confirm_stage(out_dir: Path, key_file: Path) -> Path:
    from nnsight import CONFIG, TransformersModel, is_model_running
    from transformers import AutoTokenizer

    freeze_path = out_dir / "dev_freeze_receipt.json"
    if not freeze_path.exists():
        raise RuntimeError(f"Cannot run confirm before dev freeze: missing {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_sha = sha256_text(freeze_path.read_text(encoding="utf-8"))

    inc_two_hop = list(freeze["included_two_hop_families"])
    exc_two_hop = list(freeze["excluded_two_hop_families"])
    inc_direct = list(freeze["included_direct_families"])

    def _load_jsonl(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (out_dir / name).read_text(encoding="utf-8").splitlines() if line.strip()]

    conf_sfdi_all = _load_jsonl("split_confirm_sfdi.jsonl")
    conf_sidf_all = _load_jsonl("split_confirm_sidf.jsonl")
    conf_dir_all = _load_jsonl("split_confirm_direct.jsonl")

    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID):
        raise RuntimeError(f"Model {MODEL_ID} is not currently running on NDIF")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = TransformersModel(MODEL_ID, task="image-text-to-text")

    # Run ALL confirm families in one shot (so even excluded diagnostic families like state_sym_lookup are recorded transparently!)
    conf_items = _flatten_items(conf_sfdi_all, conf_sidf_all, conf_dir_all)
    print(f"[NDIF-P2-05 Stage 2 CONFIRM] Running ONE-SHOT confirmation on {len(conf_items)} fresh prompts...", flush=True)
    conf_run = run_fixed_schedule_ndif_batch(model=model, tokenizer=tokenizer, items=conf_items)

    beh_sum = _behavioral_summary(conf_sfdi_all, conf_sidf_all, conf_dir_all, conf_run["behavioral"])

    # Primary confirmatory scoring on frozen >=75%-behavioral-eligible families
    sfdi_inc = [p for p in conf_sfdi_all if p["family"] in inc_two_hop]
    sidf_inc = [p for p in conf_sidf_all if p["family"] in inc_two_hop]
    dir_inc = [it for it in conf_dir_all if it["family"] in inc_direct]

    scored_inc = _score_all_arms(
        sfdi_pairs=sfdi_inc,
        sidf_pairs=sidf_inc,
        direct_items=dir_inc,
        readouts=conf_run["readouts"],
        behavioral=conf_run["behavioral"],
    )
    scored_all = _score_all_arms(
        sfdi_pairs=conf_sfdi_all,
        sidf_pairs=conf_sidf_all,
        direct_items=conf_dir_all,
        readouts=conf_run["readouts"],
        behavioral=conf_run["behavioral"],
    )

    qual_inc = evaluate_qualification_floors(
        cand_sfdi=scored_inc["coda_self_decode_19"]["sfdi"],
        base_sfdi=scored_inc["ilb_core_orth01"]["sfdi"],
        cand_direct=scored_inc["coda_self_decode_19"]["direct"],
        base_direct=scored_inc["ilb_core_orth01"]["direct"],
        cand_sidf=scored_inc["coda_self_decode_19"]["sidf"],
        base_sidf=scored_inc["ilb_core_orth01"]["sidf"],
        cand_loop=scored_inc["coda_self_decode_19"]["sfdi_loop_recall"],
        base_loop=scored_inc["ilb_core_orth01"]["sfdi_loop_recall"],
        sham_sfdi=scored_inc["orth_sham_control"]["sfdi"],
        oracle_sfdi=scored_inc["final_pass_output_oracle"]["sfdi"],
    )
    qual_all = evaluate_qualification_floors(
        cand_sfdi=scored_all["coda_self_decode_19"]["sfdi"],
        base_sfdi=scored_all["ilb_core_orth01"]["sfdi"],
        cand_direct=scored_all["coda_self_decode_19"]["direct"],
        base_direct=scored_all["ilb_core_orth01"]["direct"],
        cand_sidf=scored_all["coda_self_decode_19"]["sidf"],
        base_sidf=scored_all["ilb_core_orth01"]["sidf"],
        cand_loop=scored_all["coda_self_decode_19"]["sfdi_loop_recall"],
        base_loop=scored_all["ilb_core_orth01"]["sfdi_loop_recall"],
        sham_sfdi=scored_all["orth_sham_control"]["sfdi"],
        oracle_sfdi=scored_all["final_pass_output_oracle"]["sfdi"],
    )

    receipt = {
        "schema": "bpd.ndif_p2_05.confirm_qualification_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "timestamp_utc": _utc_now(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "fixed_visits": list(FIXED_VISITS),
        "dev_freeze_sha256": freeze_sha,
        "included_two_hop_families": inc_two_hop,
        "excluded_diagnostic_two_hop_families": exc_two_hop,
        "included_direct_families": inc_direct,
        "elapsed_sec": conf_run["elapsed_sec"],
        "n_ndif_requests": conf_run["n_ndif_requests"],
        "n_confirm_prompts": len(conf_items),
        "behavioral_summary": beh_sum,
        "primary_qualification_included_families": qual_inc,
        "sensitivity_qualification_all_families": qual_all,
        "confirm_scores_included_families": scored_inc,
        "confirm_scores_all_families": scored_all,
    }
    out_path = out_dir / "confirm_qualification_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[NDIF-P2-05 Stage 2 CONFIRM] DONE in {conf_run['elapsed_sec']}s | "
        f"VERDICT(included)={qual_inc['verdict']} ({qual_inc['n_floors_passed']}/{qual_inc['n_floors_total']} floors)",
        flush=True,
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="NDIF-P2-05 general-purpose single-visit block-state qualification runner")
    ap.add_argument("--stage", choices=("dev", "confirm", "all"), required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/ndif-p2-05"))
    ap.add_argument("--ndif-root", type=Path, default=Path("."))
    ap.add_argument("--key-file", type=Path, default=None, help="Optional NDIF key file path (defaults to NDIF_API_KEY env var)")
    args = ap.parse_args()

    if args.stage in ("dev", "all"):
        run_dev_stage(args.out_dir, args.key_file, args.ndif_root)
    if args.stage in ("confirm", "all"):
        run_confirm_stage(args.out_dir, args.key_file)


if __name__ == "__main__":
    main()
