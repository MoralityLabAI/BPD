#!/usr/bin/env python3
"""Phase 0C Fast Batched Check (dev ONLY, sealed_reads=0):
  1. Batched (`bs=8`) Qwen `100M_Q2_ord` multi-token KV-JSON decode per-stage sensitivity.
  2. Aleph-A-1B (`scale06_ordinary_5m`) true single-token CF5 competence & Pass-2 per-block reuse vs skip.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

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
from phase0b_layer_and_aleph_probe import _left_pad

QWEN_CKPT = Path(r"D:\deli_overlay_02_ckpts\100M_Q2_ord")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
ALEPH_PARENT = Path(r"D:\aleph-500m-npu-work\checkpoints\exports\phase10_silico_overnight_20261223\s1_500m_rem_2k\final_step11344\s1_500m_rem_2k_final_step11344_weights.safetensors")
ALEPH_ADAPTER = Path.home() / ".gemini/antigravity/scratch/aleph_sft_scale_06/runs/ordinary_5m/scale06_ordinary_5m_final.safetensors"
ALEPH_TOK = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")


@torch.no_grad()
def batched_greedy_qwen_layer_plan(
    runner: QwenQ2CaterpillarRunner,
    prompt_id_lists: list[list[int]],
    pad_id: int,
    visit_actions: dict[int, tuple[str, float]],
    max_new_tokens: int = 32,
) -> tuple[list[list[int]], float]:
    bsz = len(prompt_id_lists)
    b_ids, b_mask = _left_pad(prompt_id_lists, pad_id)
    b_ids = b_ids.to(runner.device)
    cur_mask = b_mask.to(runner.device)
    pos_ids = (cur_mask.cumsum(dim=-1) - 1).clamp_min(0)
    cache = VisitIndexedHybridCache(Q2_PHYSICAL_ORDER, runner.layer_types)
    tm = runner.backbone.model
    eos_set = {248046, 248044}
    finished = torch.zeros((bsz,), dtype=torch.bool, device=runner.device)
    cols: list[torch.Tensor] = []
    nxt = b_ids[:, -1:]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(max_new_tokens):
        if step == 0:
            cur_ids, cur_pos = b_ids, pos_ids
        else:
            step_pos = pos_ids[:, -1:] + 1
            pos_ids = torch.cat([pos_ids, step_pos], dim=1)
            cur_ids, cur_pos = nxt, step_pos

        h = tm.embed_tokens(cur_ids)
        masks, pos_emb, text_pos = runner._build_masks_and_rope(h, cur_mask, cur_pos, cache)
        cached_delta: dict[int, torch.Tensor] = {}
        for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
            mode, alpha = visit_actions.get(v_idx, ("EXACT", 1.0))
            if mode == "EXACT":
                h_in = h
                h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=cache, v_idx=v_idx)
                if 4 <= phys <= 15:
                    cached_delta[phys] = h - h_in
            elif mode == "REUSE":
                h = h + (alpha * cached_delta[phys]).to(h.dtype)
            elif mode == "SKIP":
                pass
        lg = runner.backbone.lm_head(tm.norm(h)[:, -1, :]).float()
        nxt = torch.argmax(lg, dim=-1, keepdim=True)
        cols.append(nxt)
        cur_mask = torch.cat([cur_mask, torch.ones_like(nxt)], dim=1)
        for eid in eos_set:
            finished |= (nxt[:, 0] == eid)
        if bool(finished.all().item()):
            break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mat = torch.cat(cols, dim=1).cpu().tolist()
    trimmed = []
    for row in mat:
        cut = next((i for i, t in enumerate(row) if t in eos_set), len(row))
        trimmed.append(row[:cut])
    return trimmed, dt


@torch.no_grad()
def run_aleph_block_plan(arunner: AlephCaterpillarRunner, inp: torch.Tensor, mask: torch.Tensor, slot_actions: dict[int, tuple[str, float]], cand_ids: torch.Tensor):
    inp = inp.to(arunner.device)
    mask_1d = mask.to(arunner.device)
    pos, attn_mask = arunner._build_pos_and_mask(inp, mask_1d)
    cos = arunner.cos_table[pos].unsqueeze(1)
    sin = arunner.sin_table[pos].unsqueeze(1)
    h = torch.nn.functional.embedding(inp, arunner.embed)
    p1_delta: dict[int, torch.Tensor] = {}
    exec_v = 0
    for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
        mode, alpha = slot_actions.get(slot, ("EXACT", 1.0))
        if mode == "EXACT":
            h_in = h
            h = arunner._run_block(slot, phys, h_in, cos, sin, attn_mask)
            exec_v += 1
            if 1 <= slot <= 10:
                p1_delta[phys] = h - h_in
        elif mode == "REUSE":
            h = h + (alpha * p1_delta[phys]).to(h.dtype)
        elif mode == "SKIP":
            pass
    hf = (h[:, -1, :].float() * torch.rsqrt(h[:, -1, :].float().pow(2).mean(-1, keepdim=True) + arunner.norm_eps)) * arunner.norm_f32
    lg = torch.einsum("bh,bch->bc", hf, arunner.embed_f32[cand_ids.to(arunner.device)])
    return lg, exec_v


def main() -> None:
    cf5 = generate_cf5_cohorts()
    kvj = generate_kv_json_suite()
    dev_roots = cf5["splits"]["dev"]
    json_dev = kvj["splits"]["json_dev"]
    p0 = json.loads((SCRIPT_DIR / "receipts" / "phase0_physics_probe.json").read_text(encoding="utf-8"))
    p0b = json.loads((SCRIPT_DIR / "receipts" / "phase0b_layer_and_aleph_probe.json").read_text(encoding="utf-8"))
    layer_alphas = {r["visit"]: float(r["block"]["alpha_opt"]) for r in p0["qwen_100m_q2"]["layer_physics_sample16"]["per_visit"]}

    # 1. Batched (bs=16) Qwen KV-JSON per-stage sensitivity!
    print("=== [Phase 0C-1] Batched (bs=16) Qwen 100M_Q2_ord KV-JSON Per-Stage Sensitivity ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    qrun = QwenQ2CaterpillarRunner(QWEN_CKPT, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS["100M_Q2_ord"])
    j_plays = [r["plays"][pk] for r in json_dev[:8] for pk in ("orig", "cf")]  # 16 plays in 1 batch!
    j_pids = [tok.encode(pl["chat_prompt"], add_special_tokens=False) for pl in j_plays]

    for tag, vlist, mode in [
        ("FULL_44v",        [], "EXACT"),
        ("SKIP_A4c1_4v",    [8, 9, 10, 11], "SKIP"),
        ("REUSEa_A4c1_4v",  [8, 9, 10, 11], "REUSE"),
        ("SKIP_A4c3_4v",    [24, 25, 26, 27], "SKIP"),
        ("REUSE1_A4c3_4v",  [24, 25, 26, 27], "REUSE1"),
        ("REUSEa_A4c3_4v",  [24, 25, 26, 27], "REUSE"),
        ("SKIP_B4c1_4v",    [28, 29, 30, 31], "SKIP"),
        ("REUSE1_B4c1_4v",  [28, 29, 30, 31], "REUSE1"),
        ("REUSEa_B4c1_4v",  [28, 29, 30, 31], "REUSE"),
        ("SKIP_M4c1_4v",    [32, 33, 34, 35], "SKIP"),
        ("REUSE1_M4c1_4v",  [32, 33, 34, 35], "REUSE1"),
        ("SKIP_A4c3B4_8v",  [24, 25, 26, 27, 28, 29, 30, 31], "SKIP"),
        ("REUSE1_A4c3B4_8v",[24, 25, 26, 27, 28, 29, 30, 31], "REUSE1"),
        ("REUSE1_A4c3BM_12",[24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35], "REUSE1"),
    ]:
        if mode == "EXACT":
            va = {}
        elif mode == "SKIP":
            va = {v: ("SKIP", 0.0) for v in vlist}
        elif mode == "REUSE1":
            va = {v: ("REUSE", 1.0) for v in vlist}
        else:
            va = {v: ("REUSE", layer_alphas[v]) for v in vlist}
        outs, dt = batched_greedy_qwen_layer_plan(qrun, j_pids, pad_id, va, max_new_tokens=32)
        txts = [tok.decode(g, skip_special_tokens=True) for g in outs]
        ok = sum(int(pl["gold_value"] in tx) for pl, tx in zip(j_plays, txts))
        print(f"  {tag:18s}: val={ok:2d}/16 ({100*ok/16:5.1f}%) wall={dt:5.2f}s | ex0={txts[0].replace(chr(10),' ')[:60]!r}", flush=True)

    qrun.close()
    del qrun
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Aleph true single-token answers on CF5 dev + live per-block REUSE vs SKIP!
    print("\n=== [Phase 0C-2] Aleph-A-1B Single-Token CF5 Competence & Per-Block Reuse ===", flush=True)
    atok = AutoTokenizer.from_pretrained(str(ALEPH_TOK), local_files_only=True)
    apad = atok.pad_token_id if atok.pad_token_id is not None else atok.eos_token_id
    arun = AlephCaterpillarRunner(
        ALEPH_PARENT, adapter_path=ALEPH_ADAPTER, device="cuda",
        expected_parent_sha=EXPECTED_ALEPH_PARENT_SHA, expected_adapter_sha=EXPECTED_SCALE06_ADAPTER_SHA,
    )

    best_cfg = None
    best_acc = -1.0
    for tag, pos_w, neg_w, wrap in [
        ("TrueFalse_chat", "True", "False", "chat"),
        ("YesNo_chat", "Yes", "No", "chat"),
        ("AB_chat", "A", "B", "chat"),
        ("TrueFalse_json", "true", "false", "json"),
    ]:
        pos_ids = atok.encode(pos_w, add_special_tokens=False)
        neg_ids = atok.encode(neg_w, add_special_tokens=False)
        if len(pos_ids) != 1 or len(neg_ids) != 1:
            print(f"  Skip {tag}: multi-token {pos_ids} / {neg_ids}", flush=True)
            continue
        id_lists, gts, fams = [], [], []
        for r in dev_roots:
            for pk in ("orig", "cf"):
                pl = r["plays"][pk]
                p = pl["prompt"].replace("ACTIVE or VOID", f"{pos_w} or {neg_w}").replace("ACTIVE", pos_w).replace("VOID", neg_w)
                if wrap == "chat":
                    txt = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                else:
                    txt = f"<|im_start|>user\n{p} Return JSON {{\"status\":{pos_w}|{neg_w}}}.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{{\"status\":"
                id_lists.append(atok.encode(txt, add_special_tokens=False))
                gts.append(int(pl["gt_label"]))
                fams.append(r["family"])
        ps, ms = [], []
        for s0 in range(0, len(id_lists), 8):
            ch = id_lists[s0 : s0 + 8]
            bi, bm = _left_pad(ch, apad)
            bc = torch.tensor([[pos_ids[0], neg_ids[0]]] * len(ch), dtype=torch.long)
            lg, _ = run_aleph_block_plan(arun, bi, bm, {}, bc)
            for row in lg.cpu().numpy():
                m = float(row[0] - row[1])
                ms.append(m)
                ps.append(1 if m >= 0 else 0)
        acc = float(np.mean([int(p == g) for p, g in zip(ps, gts)]))
        by_f = {f: round(float(np.mean([int(p == g) for p, g, ff in zip(ps, gts, fams) if ff == f])), 3) for f in FAMILIES}
        print(f"  Aleph {tag:16s}: acc={acc:.4f} mean|m|={np.mean(np.abs(ms)):.2f} {by_f}", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_cfg = (tag, (pos_ids[0], neg_ids[0]), id_lists, gts, ps, np.array(ms, dtype=np.float32))

    if best_cfg is not None:
        tag, cpair, id_lists, gts, ref_p, ref_m = best_cfg
        a_alphas = {r["slot"]: float(r["alpha_opt"]) for r in p0b["aleph_per_block_physics"]}
        print(f"\n  Aleph best format={tag} (FULL acc={best_acc:.4f}) -> Per-block Pass-2 SKIP vs REUSE:", flush=True)
        for name, slots in [
            ("slot_11_12_anti", [11, 12]),
            ("slot_14_17_pos",  [14, 15, 16, 17]),
            ("slot_17_20_tail", [17, 18, 19, 20]),
            ("slot_14_20_7blk", [14, 15, 16, 17, 18, 19, 20]),
            ("slot_11_20_all10",[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),
        ]:
            for mode in ("SKIP", "REUSE_1", "REUSE_a"):
                sa = {s: ("SKIP", 0.0) if mode == "SKIP" else ("REUSE", 1.0 if mode == "REUSE_1" else a_alphas[s]) for s in slots}
                ps, ms = [], []
                for s0 in range(0, len(id_lists), 8):
                    ch = id_lists[s0 : s0 + 8]
                    bi, bm = _left_pad(ch, apad)
                    bc = torch.tensor([list(cpair)] * len(ch), dtype=torch.long)
                    lg, _ = run_aleph_block_plan(arun, bi, bm, sa, bc)
                    for row in lg.cpu().numpy():
                        m = float(row[0] - row[1])
                        ms.append(m)
                        ps.append(1 if m >= 0 else 0)
                acc = float(np.mean([int(p == g) for p, g in zip(ps, gts)]))
                agr = float(np.mean([int(p == r) for p, r in zip(ps, ref_p)]))
                mae = float(np.mean(np.abs(np.array(ms) - ref_m)))
                print(f"    {name:18s} {mode:8s}: acc={acc:.3f} agr={agr:.3f} mae={mae:.2f}", flush=True)

    arun.close()
    print("\n=== Phase 0C DONE ===", flush=True)


if __name__ == "__main__":
    main()
