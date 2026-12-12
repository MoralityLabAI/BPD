"""Run the frozen SQUID-to-native intervention plan as a bounded CUDA pilot."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DEACTIVATE_ASYNC_LOAD="1")
import numpy as np

from forward import VISITS, forward, load_rows, save_bank, sha, write_json

ROOTS = tuple(f"SWL01-INKLING-SPRINT-20261205/evaluation/{r}/E1/table/action" for r in ("0000", "0001"))


def run(args):
    sprint, old = args.sprint.resolve(), args.old.resolve()
    local = sprint / "outputs/swl01/local"
    out = local / "causal-native"
    out.mkdir(exist_ok=True)
    ledger = out / "ledger.jsonl"
    assert not ledger.exists()
    started = time.monotonic()
    deadline = datetime.fromisoformat(args.stop_start)
    now = lambda: datetime.now(timezone.utc)
    phase_seconds = lambda: (deadline - now()).total_seconds()
    assert (local / "capture-evaluation-manifest.json").is_file()
    plan = sprint / "work/swl-local/causal-plan.npz"
    rows = {row["id"]: row for row in load_rows(sprint / "work/swl-local/inputs-evaluation.jsonl")}
    with np.load(plan, allow_pickle=False) as source:
        ids = source["ids"].astype(str).tolist()
        arms = source["arms"].astype(str).tolist()
        directions, strengths, source_visits = (source[k] for k in ("directions", "strengths", "visits"))
    assert set(ids) <= set(ROOTS) and ids == sorted(set(ids)) and ids
    assert directions.shape == (len(ids), len(arms), 2304)
    assert strengths.shape == directions.shape[:2] and source_visits.shape == (len(ids),)
    assert set(source_visits.tolist()) == {12}
    assert np.isfinite(directions).all() and np.isfinite(strengths).all() and (strengths >= 0.5).all()
    sae = next(arm for arm in arms if "sae" in arm.lower())
    random = next((arm for arm in arms if "isotropic" in arm.lower()), None)
    if random is None:
        random = next(arm for arm in arms if "random" in arm.lower())
    order = ["clean", "identity", sae, random, *[arm for arm in arms if arm not in (sae, random)]]
    write_json(out / "launch-plan.json", {"input_plan_sha256": sha(plan), "ids": ids, "arms_execution_order": order,
                                          "stop_start_utc": deadline.isoformat(), "source_sha256": sha(Path(__file__))})
    if phase_seconds() < 180:
        write_json(out / "gate.json", {"eligible": False, "reason": "under three minutes to final allowed forward start"})
        return

    sys.path[:0] = [str(old / "work/gpu-research-packages"), str(old / "outputs/LoopedTransformers")]
    import psutil
    from safetensors import safe_open
    import torch
    from research_gym.inkling_routing_01 import checkpoint as ck

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    host = psutil.virtual_memory().available
    free, total = torch.cuda.mem_get_info()
    if free < 14*1024**3 or host < 8*1024**3:
        write_json(out / "gate.json", {"eligible": False, "reason": "resident model clearance or host memory insufficient",
                                       "host_available_bytes": host, "cuda_free_bytes": free})
        return
    cfg = json.loads((sprint / "work/bpd-readout/preflight.json").read_bytes())
    shard = Path("D:/models/inkling-2-mini") / ck.WEIGHTS
    snapshot = old / "work/bpd-site17/snapshot"
    assert cfg["native_sha256"] == ck.FILE_HASHES[ck.WEIGHTS]
    assert (shard.stat().st_size, shard.stat().st_mtime_ns) == (cfg["native_bytes"], cfg["native_mtime_ns"])
    write_json(out / "gate.json", {"eligible": True, "host_available_bytes": host, "cuda_free_bytes": free,
                                   "cuda_total_bytes": total, "native_checkpoint_sha256": cfg["native_sha256"],
                                   "scope": "SQUID NVFP4-trained/selected directions transferred to native packed-offload checkpoint runtime"})
    with safe_open(shard, framework="pt", device="cpu") as weights, torch.inference_mode():
        model, packed = ck.load_model(snapshot, weights, "cuda")
        assert packed == 176
        with ledger.open("x", encoding="utf-8") as notes:
            for i, root in enumerate(ids):
                clean = None
                for arm in order:
                    if phase_seconds() <= 0:
                        print("Stopped starting forwards at deadline", flush=True)
                        return
                    visit = int(source_visits[i])
                    edits = None
                    if arm == "identity":
                        edits = {arm: {"visit": visit, "delta": torch.zeros(2304, device="cuda")}}
                    if arm not in ("clean", "identity"):
                        j = arms.index(arm)
                        axis = torch.from_numpy(directions[i, j]).float().to("cuda")
                        assert float(axis.norm()) > 0
                        edits = {arm: {"visit": visit, "delta": axis/axis.norm()*float(strengths[i, j])}}
                    print(f"Starting {root} {arm} at {now().isoformat()}", flush=True)
                    h, logits, dose = forward(torch, model, rows[root]["input_ids"], edits)
                    scores = logits[0].cpu().numpy()
                    lp = logits[0].float().log_softmax(-1).cpu().numpy()
                    if arm == "clean":
                        clean = (scores.copy(), lp.copy(), h[0].copy(), int(scores.argmax()))
                    else:
                        assert clean is not None
                    id_tail = root.split("/")[-4]
                    path = out / f"root-{id_tail}-{arm}.npz"
                    save_bank(path, id=np.asarray(root), arm=np.asarray(arm), visits=np.asarray(VISITS),
                              source_visit=np.asarray(visit), activations=h[0], native_final_logits=scores,
                              native_final_logprobs=lp, state_delta_l2=np.linalg.norm(h[0]-clean[2], axis=-1))
                    finite_dose = dose.get(arm)
                    delta = float(lp[clean[3]] - clean[1][clean[3]])
                    record = {"id": root, "arm": arm, "visit": visit, "token": int(scores.argmax()),
                              "clean_top_token": clean[3], "clean_top_token_logprob": float(lp[clean[3]]),
                              "clean_top_token_logprob_delta": delta,
                              "clean_logit_max_abs_delta": float(np.max(np.abs(scores-clean[0]))),
                              "state_delta_l2": np.linalg.norm(h[0]-clean[2], axis=-1).tolist(),
                              "delivered": finite_dose, "npz": path.name, "npz_sha256": sha(path),
                              "seconds_from_launch": time.monotonic()-started}
                    notes.write(json.dumps(record, allow_nan=False)+"\n")
                    notes.flush()
                    print(f"Saved {path.name}, delta {delta:.6g}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sprint", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--stop-start", default="2026-12-05T11:44:00+00:00")
    run(p.parse_args())
