#!/usr/bin/env python3
"""Phase 0B Diagnostic Probe (`dev` ONLY, `sealed_reads == 0`):
  1. Per-layer Caterpillar residual-update reuse (`h = h + alpha_v * cached_layer_delta[phys]`) vs
     zero-update skipping (`SKIP`) on `100M_Q2_ord` across BOTH `CF5` (`dev`, 80 plays) AND
     multi-token `KV-JSON` greedy generation (`json_dev`, 16 plays)!
  2. Verify trained Aleph (`s1_500m_rem_2k + scale06_ordinary_5m`) single-token competence (`YES`/`NO` on CF5
     plus `distillbench_dev_16` / `nl_custody_gate_v1` dev subset) and per-block Pass-2 residual physics!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.aleph_caterpillar_runner import (
    ALEPH_SCHEDULE_R2,
    EXPECTED_ALEPH_PARENT_SHA,
    EXPECTED_SCALE06_ADAPTER_SHA,
    AlephCaterpillarRunner,
)
from caterpillar_cache_01.cohorts import FAMILIES, generate_cf5_cohorts, generate_kv_json_suite
from caterpillar_cache_01.qwen_caterpillar_runner import (
    EXPECTED_QWEN_SHAS,
    Q2_PHYSICAL_ORDER,
    QwenQ2CaterpillarRunner,
    VisitIndexedHybridCache,
)

QWEN_CKPT = Path(r"D:\deli_overlay_02_ckpts\100M_Q2_ord")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
ALEPH_PARENT = Path(r"D:\aleph-500m-npu-work\checkpoints\exports\phase10_silico_overnight_20261223\s1_500m_rem_2k\final_step11344\s1_500m_rem_2k_final_step11344_weights.safetensors")
ALEPH_ADAPTER = Path.home() / ".gemini/antigravity/scratch/aleph_sft_scale_06/runs/ordinary_5m/scale06_ordinary_5m_final.safetensors"
ALEPH_TOK = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")

# The 20 repeatable visit indices in Q2 (occ >= 1):
QWEN_REP_VISITS: tuple[int, ...] = (
    8, 9, 10, 11,      # A4_occ1 (p4..7)
    20, 21, 22, 23,    # A4_occ2 (p4..7)
    24, 25, 26, 27,    # A4_occ3 (p4..7)
    28, 29, 30, 31,    # B4_occ1 (p8..11)
    32, 33, 34, 35,    # M4_occ1 (p12..15)
)


def _left_pad(id_lists: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    mlen = max(len(x) for x in id_lists)
    ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mlen), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, mlen - n :] = torch.tensor(seq, dtype=torch.long)
        mask[i, mlen - n :] = 1
    return ids, mask


@torch.no_grad()
def run_qwen_layer_plan(
    runner: QwenQ2CaterpillarRunner,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    visit_actions: dict[int, tuple[str, float]],
    cand_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    inp = input_ids.to(runner.device)
    mask = attention_mask.to(runner.device) if attention_mask is not None else None
    tm = runner.backbone.model
    h = tm.embed_tokens(inp)
    masks, pos_emb, text_pos = runner._build_masks_and_rope(h, mask, None, None)

    cached_layer_delta: dict[int, torch.Tensor] = {}
    exec_v = 0
    for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
        mode, alpha = visit_actions.get(v_idx, ("EXACT", 1.0))
        if mode == "EXACT":
            h_in = h
            h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
            exec_v += 1
            if 4 <= phys <= 15:
                cached_layer_delta[phys] = h - h_in
        elif mode == "REUSE":
            h = h + (alpha * cached_layer_delta[phys]).to(h.dtype)
        elif mode == "SKIP":
            pass
        else:
            raise ValueError(mode)

    h_final = tm.norm(h)[:, -1, :]
    if cand_ids is not None:
        cids = cand_ids.to(runner.device)
        logits = torch.einsum("bh,bch->bc", h_final.float(), runner.lm_head_w_f32[cids])
    else:
        logits = runner.backbone.lm_head(h_final).float()
    return logits, exec_v


@torch.no_grad()
def greedy_qwen_layer_plan(
    runner: QwenQ2CaterpillarRunner,
    prompt_ids: list[int],
    visit_actions: dict[int, tuple[str, float]],
    max_new_tokens: int = 36,
) -> tuple[list[int], float]:
    cache = VisitIndexedHybridCache(Q2_PHYSICAL_ORDER, runner.layer_types)
    tm = runner.backbone.model
    eos_set = {248046, 248044}
    cur_ids = torch.tensor([prompt_ids], dtype=torch.long, device=runner.device)
    cur_pos = torch.arange(len(prompt_ids), dtype=torch.long, device=runner.device).unsqueeze(0)
    gen: list[int] = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        h = tm.embed_tokens(cur_ids)
        masks, pos_emb, text_pos = runner._build_masks_and_rope(h, None, cur_pos, cache)
        cached_layer_delta: dict[int, torch.Tensor] = {}
        for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
            mode, alpha = visit_actions.get(v_idx, ("EXACT", 1.0))
            if mode == "EXACT":
                h_in = h
                h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=cache, v_idx=v_idx)
                if 4 <= phys <= 15:
                    cached_layer_delta[phys] = h - h_in
            elif mode == "REUSE":
                h = h + (alpha * cached_layer_delta[phys]).to(h.dtype)
            elif mode == "SKIP":
                pass
        lg = runner.backbone.lm_head(tm.norm(h)[:, -1, :]).float()
        nxt = int(torch.argmax(lg, dim=-1).item())
        if nxt in eos_set:
            break
        gen.append(nxt)
        cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=runner.device)
        cur_pos = cur_pos[:, -1:] + 1
    torch.cuda.synchronize()
    return gen, time.perf_counter() - t0


def main() -> None:
    cf5 = generate_cf5_cohorts()
    kvj = generate_kv_json_suite()
    dev_roots = cf5["splits"]["dev"]
    json_dev = kvj["splits"]["json_dev"]

    # ------------------------------------------------------------------
    # Part 1: Qwen 100M_Q2_ord Per-Layer Caterpillar Reuse vs Skip
    # ------------------------------------------------------------------
    print("=== [Phase 0B-1] Qwen 100M_Q2_ord Per-Layer Caterpillar Reuse vs Skip (dev) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    id_act = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_void = tok.encode(" VOID", add_special_tokens=False)[0]

    runner = QwenQ2CaterpillarRunner(QWEN_CKPT, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS["100M_Q2_ord"])

    id_lists, gt_labels, families = [], [], []
    for r in dev_roots:
        for pk in ("orig", "cf"):
            pl = r["plays"][pk]
            chat = f"<|im_start|>user\n{pl['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            id_lists.append(tok.encode(chat, add_special_tokens=False))
            gt_labels.append(int(pl["gt_label"]))
            families.append(r["family"])

    # Load optimal per-layer alphas from Phase 0A
    p0 = json.loads((SCRIPT_DIR / "receipts" / "phase0_physics_probe.json").read_text(encoding="utf-8"))
    layer_alphas = {r["visit"]: float(r["block"]["alpha_opt"]) for r in p0["qwen_100m_q2"]["layer_physics_sample16"]["per_visit"]}
    layer_cos = {r["visit"]: float(r["block"]["cos"]) for r in p0["qwen_100m_q2"]["layer_physics_sample16"]["per_visit"]}

    def eval_plan(v_actions: dict[int, tuple[str, float]], ref_p=None, ref_m=None):
        N = len(id_lists)
        ms = np.zeros(N, dtype=np.float32)
        ps = [0] * N
        ev = 44
        for s0 in range(0, N, 8):
            idxs = list(range(s0, min(N, s0 + 8)))
            b_ids, b_mask = _left_pad([id_lists[i] for i in idxs], pad_id)
            b_cands = torch.tensor([[id_act, id_void]] * len(idxs), dtype=torch.long)
            lg, ev = run_qwen_layer_plan(runner, b_ids, b_mask, v_actions, b_cands)
            lnp = lg.cpu().numpy()
            for bi, gi in enumerate(idxs):
                ms[gi] = float(lnp[bi, 0] - lnp[bi, 1])
                ps[gi] = 1 if ms[gi] >= 0.0 else 0
        acc = float(np.mean([int(p == g) for p, g in zip(ps, gt_labels)]))
        out = {"visits": ev, "saved": 44 - ev, "acc": round(acc, 4)}
        if ref_p is not None:
            out["agr"] = round(float(np.mean([int(p == r) for p, r in zip(ps, ref_p)])), 4)
            out["mae"] = round(float(np.mean(np.abs(ms - ref_m))), 4)
        return out, ps, ms

    full_r, ref_p, ref_m = eval_plan({})
    print(f"  FULL (44v): acc={full_r['acc']:.4f}", flush=True)

    # Sort repeatable visits by descending cosine similarity (`cos` from Phase 0A)!
    sorted_by_cos = sorted(QWEN_REP_VISITS, key=lambda v: layer_cos[v], reverse=True)
    print("  Repeatable visits ranked by cos:", [(v, round(layer_cos[v], 3)) for v in sorted_by_cos], flush=True)

    # Compare per-layer REUSE vs SKIP at top-4, top-8, top-12, top-16, all-20 visits!
    # PLUS stage-wise per-layer reuse (e.g., all B4_occ1, all M4_occ1, all B4+M4, all A4_occ3+B4+M4)!
    test_sets = {
        "top4_cos":         sorted_by_cos[:4],
        "top8_cos":         sorted_by_cos[:8],
        "top12_cos":        sorted_by_cos[:12],
        "top16_cos":        sorted_by_cos[:16],
        "all20_rep":        list(QWEN_REP_VISITS),
        "B4_occ1_layers":   [28, 29, 30, 31],
        "M4_occ1_layers":   [32, 33, 34, 35],
        "B4_M4_8layers":    [28, 29, 30, 31, 32, 33, 34, 35],
        "A4c3_B4_M4_12lay": [24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35],
        "high_cos_14lay":   [10, 11, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35],
    }
    qwen_layer_results: dict[str, Any] = {}
    for name, vlist in test_sets.items():
        r_sk, _, _ = eval_plan({v: ("SKIP", 0.0) for v in vlist}, ref_p, ref_m)
        r_u1, _, _ = eval_plan({v: ("REUSE", 1.0) for v in vlist}, ref_p, ref_m)
        r_al, _, _ = eval_plan({v: ("REUSE", layer_alphas[v]) for v in vlist}, ref_p, ref_m)
        qwen_layer_results[name] = {"visits": vlist, "SKIP": r_sk, "REUSE_1": r_u1, "REUSE_alpha": r_al}
        print(
            f"  {name:18s} (-{len(vlist):2d}v) | SKIP: acc={r_sk['acc']:.3f} agr={r_sk['agr']:.3f} mae={r_sk['mae']:.2f}"
            f" | REUSE-1: acc={r_u1['acc']:.3f} agr={r_u1['agr']:.3f} mae={r_u1['mae']:.2f}"
            f" | REUSE-a: acc={r_al['acc']:.3f} agr={r_al['agr']:.3f} mae={r_al['mae']:.2f}",
            flush=True,
        )

    # Now test multi-token KV-JSON greedy decode with PER-LAYER Caterpillar reuse (on 16 plays of json_dev)!
    print("  Multi-token KV-JSON greedy decode (16 plays of json_dev): PER-LAYER REUSE vs SKIP:", flush=True)
    j_plays = [r["plays"][pk] for r in json_dev[:8] for pk in ("orig", "cf")]
    json_layer_res: dict[str, Any] = {}
    for tag, vlist, mode in [
        ("FULL_44v", [], "EXACT"),
        ("SKIP_B4M4_8v", [28, 29, 30, 31, 32, 33, 34, 35], "SKIP"),
        ("REUSEa_B4M4_8v", [28, 29, 30, 31, 32, 33, 34, 35], "REUSE"),
        ("SKIP_top12_cos", sorted_by_cos[:12], "SKIP"),
        ("REUSEa_top12_cos", sorted_by_cos[:12], "REUSE"),
        ("SKIP_high14", [10, 11, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35], "SKIP"),
        ("REUSEa_high14", [10, 11, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35], "REUSE"),
    ]:
        va = {} if mode == "EXACT" else {v: (mode, layer_alphas[v] if mode == "REUSE" else 0.0) for v in vlist}
        ok = 0
        tot_t = 0.0
        for pl in j_plays:
            pids = tok.encode(pl["chat_prompt"], add_special_tokens=False)
            gids, dt = greedy_qwen_layer_plan(runner, pids, va, max_new_tokens=36)
            tot_t += dt
            txt = tok.decode(gids, skip_special_tokens=True)
            if pl["gold_value"] in txt:
                ok += 1
        json_layer_res[tag] = {"value_acc": round(ok / len(j_plays), 4), "ok": ok, "n": len(j_plays), "wall_s": round(tot_t, 2)}
        print(f"    {tag:18s}: val_acc={ok:2d}/{len(j_plays)} ({100*ok/len(j_plays):5.1f}%) wall={tot_t:6.2f}s", flush=True)

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part 2: Aleph YES/NO CF5 + per-block Pass-2 physics!
    # ------------------------------------------------------------------
    print("\n=== [Phase 0B-2] Aleph-A-1B (`scale06_ordinary_5m`) YES/NO CF5 & Per-Block Physics ===", flush=True)
    atok = AutoTokenizer.from_pretrained(str(ALEPH_TOK), local_files_only=True)
    apad = atok.pad_token_id if atok.pad_token_id is not None else atok.eos_token_id
    id_yes = atok.encode(" YES", add_special_tokens=False)[-1]
    id_no = atok.encode(" NO", add_special_tokens=False)[-1]
    id_yes_ns = atok.encode("YES", add_special_tokens=False)[-1]
    id_no_ns = atok.encode("NO", add_special_tokens=False)[-1]
    print(f"  Aleph tokens: ' YES'={atok.encode(' YES', add_special_tokens=False)}, ' NO'={atok.encode(' NO', add_special_tokens=False)}, 'YES'={atok.encode('YES', add_special_tokens=False)}, 'NO'={atok.encode('NO', add_special_tokens=False)}", flush=True)

    arunner = AlephCaterpillarRunner(
        ALEPH_PARENT,
        adapter_path=ALEPH_ADAPTER,
        device="cuda",
        expected_parent_sha=EXPECTED_ALEPH_PARENT_SHA,
        expected_adapter_sha=EXPECTED_SCALE06_ADAPTER_SHA,
    )

    # Rewrite CF5 dev prompts with clean single-token YES/NO target (`ACTIVE` -> `YES`, `VOID` -> `NO`)!
    a_ids_chat, a_ids_raw, a_gts, a_fams = [], [], [], []
    for r in dev_roots:
        for pk in ("orig", "cf"):
            pl = r["plays"][pk]
            p_yn = pl["prompt"].replace("ACTIVE or VOID", "YES or NO").replace("ACTIVE", "YES").replace("VOID", "NO")
            a_ids_raw.append(atok.encode(p_yn, add_special_tokens=False))
            chat = f"<|im_start|>user\n{p_yn}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            a_ids_chat.append(atok.encode(chat, add_special_tokens=False))
            a_gts.append(int(pl["gt_label"]))
            a_fams.append(r["family"])

    for label, ids_list, cpair in [
        ("raw_sp", a_ids_raw, (id_yes, id_no)),
        ("chat_nosp", a_ids_chat, (id_yes_ns, id_no_ns)),
        ("chat_sp", a_ids_chat, (id_yes, id_no)),
    ]:
        ps = []
        for s0 in range(0, len(ids_list), 8):
            chunk = ids_list[s0 : s0 + 8]
            bi, bm = _left_pad(chunk, apad)
            bc = torch.tensor([list(cpair)] * len(chunk), dtype=torch.long)
            out = arunner.forward_stage_plan(bi, bm, candidate_token_ids=bc)
            lg = out["logits"].cpu().numpy()
            ps.extend(1 if (row[0] - row[1]) >= 0 else 0 for row in lg)
        acc = float(np.mean([int(p == g) for p, g in zip(ps, a_gts)]))
        by_f = {f: round(float(np.mean([int(p == g) for p, g, ff in zip(ps, a_gts, a_fams) if ff == f])), 3) for f in FAMILIES}
        print(f"  Aleph CF5-YES/NO {label:10s}: acc={acc:.4f} {by_f}", flush=True)

    # Also measure Aleph per-block (blocks 1..10 Pass 2 vs Pass 1) residual physics!
    b_ids_16, b_mask_16 = _left_pad(a_ids_chat[:16], apad)
    pos, attn_mask = arunner._build_pos_and_mask(b_ids_16.to(arunner.device), b_mask_16.to(arunner.device))
    cos_t = arunner.cos_table[pos].unsqueeze(1)
    sin_t = arunner.sin_table[pos].unsqueeze(1)
    h = torch.nn.functional.embedding(b_ids_16.to(arunner.device), arunner.embed)
    w = b_mask_16.to(arunner.device).float().unsqueeze(-1)
    p1_delta: dict[int, torch.Tensor] = {}
    aleph_blk_phys: list[dict[str, Any]] = []
    for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
        h_in = h
        h = arunner._run_block(slot, phys, h_in, cos_t, sin_t, attn_mask)
        delta = h - h_in
        if 1 <= slot <= 10:
            p1_delta[phys] = delta
        elif 11 <= slot <= 20:
            cf, pf = delta.float(), p1_delta[phys].float()
            dot = (cf * pf * w).sum(dim=(1, 2))
            nc = (cf.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
            np_ = (pf.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
            cval = (dot / (nc * np_)).mean().item()
            aopt = dot / np_.pow(2)
            eo = (((cf - aopt[:, None, None] * pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nc).mean().item()
            aleph_blk_phys.append({"slot": slot, "phys": phys, "cos": round(cval, 4), "alpha_opt": round(float(aopt.mean().item()), 4), "err_opt": round(eo, 4)})
            print(f"  Aleph slot={slot:2d} phys={phys:2d}: cos={cval:+.3f} alpha_opt={float(aopt.mean().item()):+.3f} err_opt={eo:.3f}", flush=True)

    arunner.close()
    out = {
        "schema": "caterpillar_cache_01.phase0b_layer_and_aleph.v1",
        "qwen_layer_results": qwen_layer_results,
        "qwen_json_dev16": json_layer_res,
        "aleph_per_block_physics": aleph_blk_phys,
    }
    (SCRIPT_DIR / "receipts" / "phase0b_layer_and_aleph_probe.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("\n=== Phase 0B DONE ===", flush=True)


if __name__ == "__main__":
    main()
