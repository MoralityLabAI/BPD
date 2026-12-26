#!/usr/bin/env python3
"""Harvest exact 3-pass attention-residual middle states [B1, B2] & margin adjoints Λ on NDIF (BWD_BATCH_SIZE=2).

Splits cleanly into three ~20-25s NDIF sessions (`train_h1`, `train_h2`, `eval`) using Q4b-verified
`BWD_BATCH_SIZE=2` + `empty_cache()` so NDIF's 66 GiB GPU slice always has >6 GiB headroom and never OOMs.
Caches compact fp16 tensors (~11.3 MB) in `local_artifacts/inky_3pass_attres_adjoints.pt` (gitignored)
and writes SHA-256 custody receipt `receipts/bae04_3pass_adjoint_harvest.json`.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.ndif_auth import configure_ndif
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    flatten_plays,
    generate_bae04_stagecraft_splits,
)

MODEL_ID = "thinkingmachines/inkling-2-mini"
BWD_BATCH_SIZE = 2


def _harvest_chunk_remote(
    model: Any,
    llm: Any,
    chunk_name: str,
    prompts: list[str],
    act_id: int,
    void_id: int,
) -> dict[str, Any]:
    import nnsight

    t_s = time.perf_counter()
    print(f"[Harvest] NDIF remote session `{chunk_name}` ({len(prompts)} plays, bwd_bs={BWD_BATCH_SIZE})...", flush=True)
    with model.session(remote=True):
        import gc
        import torch

        D = int(llm.config.hidden_size)
        b1_l, b2_l, g1_l, g2_l, m_l = [], [], [], [], []
        for s in range(0, len(prompts), BWD_BATCH_SIZE):
            batch = prompts[s : s + BWD_BATCH_SIZE]
            bsz = len(batch)
            eps1 = [torch.nn.Parameter(torch.zeros(bsz, D)) for _ in range(3)]
            eps2 = [torch.nn.Parameter(torch.zeros(bsz, D)) for _ in range(3)]
            b1_b, b2_b = [], []
            with model.trace(batch) as tracer:
                for p_idx in tracer.iter[:3]:
                    o11 = llm.layers[11].output
                    b1_b.append(o11[:, -1].detach().to(torch.float16).cpu())
                    e1 = eps1[p_idx].unsqueeze(1).to(o11.device, o11.dtype)
                    llm.layers[11].output = torch.cat([o11[:, :-1, :], o11[:, -1:, :] + e1], dim=1)

                    o17 = llm.layers[17].output
                    b2_b.append(o17[:, -1].detach().to(torch.float16).cpu())
                    e2 = eps2[p_idx].unsqueeze(1).to(o17.device, o17.dtype)
                    llm.layers[17].output = torch.cat([o17[:, :-1, :], o17[:, -1:, :] + e2], dim=1)

                logits = model.output.logits[:, -1].float()
                margins = logits[:, act_id] - logits[:, void_id]
                margins.sum().backward()
                m_det = margins.detach().float().cpu()
            b1_l.append(torch.stack(b1_b, dim=1))
            b2_l.append(torch.stack(b2_b, dim=1))
            g1_l.append(torch.stack([p.grad.detach().to(torch.float16).cpu() for p in eps1], dim=1))
            g2_l.append(torch.stack([p.grad.detach().to(torch.float16).cpu() for p in eps2], dim=1))
            m_l.append(m_det)
            del eps1, eps2, b1_b, b2_b
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out = nnsight.save(
            {
                "B1": torch.cat(b1_l, dim=0),
                "B2": torch.cat(b2_l, dim=0),
                "G1": torch.cat(g1_l, dim=0),
                "G2": torch.cat(g2_l, dim=0),
                "margins": torch.cat(m_l, dim=0),
            }
        )
    el = round(time.perf_counter() - t_s, 2)
    print(
        f"[Harvest] `{chunk_name}` DONE in {el}s! B1={tuple(out['B1'].shape)} "
        f"G1_rms={float(out['G1'].float().pow(2).mean().sqrt()):.5f} "
        f"G2_rms={float(out['G2'].float().pow(2).mean().sqrt()):.5f}",
        flush=True,
    )
    return {"elapsed_s": el, "data": dict(out)}


def main() -> None:
    t0 = time.perf_counter()
    art_dir = HERE / "local_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    cache_p = art_dir / "inky_3pass_attres_adjoints.pt"

    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    qual = json.loads((HERE / "receipts" / "ndif_qualification.json").read_text(encoding="utf-8"))
    act_id = int(qual["token_ids"]["selected_active_id"])
    void_id = int(qual["token_ids"]["selected_void_id"])

    sc = generate_bae04_stagecraft_splits()
    train_plays = flatten_plays(sc["splits"]["train"])
    eval_plays = flatten_plays(sc["splits"]["eval"])
    tr_p = [p["prompt"] for p in train_plays]
    ev_p = [p["prompt"] for p in eval_plays]

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model

    who_before = nnsight.whoami().get("runtime_limit")
    mid = len(tr_p) // 2
    assert mid % 2 == 0
    r_tr1 = _harvest_chunk_remote(model, llm, "train_h1", tr_p[:mid], act_id, void_id)
    r_tr2 = _harvest_chunk_remote(model, llm, "train_h2", tr_p[mid:], act_id, void_id)
    r_ev = _harvest_chunk_remote(model, llm, "eval", ev_p, act_id, void_id)
    who_after = nnsight.whoami().get("runtime_limit")

    bundle = {
        "train": {
            k: torch.cat([r_tr1["data"][k], r_tr2["data"][k]], dim=0)
            for k in ("B1", "B2", "G1", "G2", "margins")
        },
        "eval": r_ev["data"],
        "stagecraft_manifest": sc["manifest"],
        "act_id": act_id,
        "void_id": void_id,
    }
    torch.save(bundle, cache_p)
    cache_sha = hashlib.sha256(cache_p.read_bytes()).hexdigest()

    # Verify finite adjoints across all 3 passes
    g1_rms = [round(float(bundle["train"]["G1"][:, p].float().pow(2).mean().sqrt()), 6) for p in range(3)]
    g2_rms = [round(float(bundle["train"]["G2"][:, p].float().pow(2).mean().sqrt()), 6) for p in range(3)]
    assert all(x > 0 for x in g1_rms) and all(x > 0 for x in g2_rms)
    assert torch.isfinite(bundle["train"]["G1"]).all() and torch.isfinite(bundle["eval"]["G2"]).all()

    rec = {
        "schema": "bae04-inky-3pass-adjoint-harvest-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "bwd_batch_size": BWD_BATCH_SIZE,
        "cache_sha256": cache_sha,
        "cache_size_mb": round(cache_p.stat().st_size / (1024 * 1024), 3),
        "train_shapes": {k: list(v.shape) for k, v in bundle["train"].items()},
        "eval_shapes": {k: list(v.shape) for k, v in bundle["eval"].items()},
        "train_adjoint_rms_by_pass": {"B1_layers_6_11": g1_rms, "B2_layers_12_17": g2_rms},
        "session_times_s": {
            "train_h1": r_tr1["elapsed_s"],
            "train_h2": r_tr2["elapsed_s"],
            "eval": r_ev["elapsed_s"],
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "ndif_runtime_before": who_before,
        "ndif_runtime_after": who_after,
    }
    out_p = HERE / "receipts" / "bae04_3pass_adjoint_harvest.json"
    out_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[Harvest] COMPLETE in {rec['total_elapsed_s']}s -> {cache_p.name} ({rec['cache_size_mb']} MB, SHA={cache_sha[:16]})", flush=True)
    print(f"[Harvest] Adjoint RMS by pass: B1={g1_rms}, B2={g2_rms}", flush=True)


if __name__ == "__main__":
    main()
