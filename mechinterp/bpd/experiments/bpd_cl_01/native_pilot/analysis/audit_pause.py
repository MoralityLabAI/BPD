"""Read an interrupted native pilot on CPU and return checksums and state counts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summary(directory):
    folder = Path(directory)
    registration = json.loads((folder / "registration.json").read_bytes())
    result = {"status": "paused_before_pilot", "registration": sha(folder / "registration.json"),
              "captures": {}, "seeds": {}, "pilot_capture": (folder / "pilot-capture.json").exists(),
              "pilot_lock": (folder / "pilot-lock.json").exists()}
    assert not result["pilot_capture"] and not result["pilot_lock"]
    for split in ("fit", "tune"):
        p = folder / (split + "-capture.json")
        r = json.loads(p.read_bytes())
        assert r["registration"] == result["registration"] and sha(folder / (split + "-states.safetensors")) == r["sha256"]
        result["captures"][split] = r
    assert not torch.cuda.is_initialized()
    for seed in registration["seeds"]:
        base = folder / f"seed-{seed}"
        item = result["seeds"][str(seed)] = {"completed_updates": 0, "snapshot_sha256": {},
                                              "native_receipt": (base / "receipt.json").exists(),
                                              "selection": (base / "selection.json").exists(),
                                              "pilot_report": (base / "pilot-report.json").exists()}
        assert not any(item[k] for k in ("native_receipt", "selection", "pilot_report"))
        for p in sorted(base.glob("ck-*.safetensors")):
            item["snapshot_sha256"][p.name] = sha(p)
        cache = base / "resume.pt"
        if not cache.exists():
            continue
        raw = torch.load(cache, map_location="cpu", weights_only=True)
        assert raw["registration"] == result["registration"] and raw["seed"] == seed
        assert set(raw) == {"registration", "seed", "training", "rec_v", "rec_u", "rec_optimizer", "history", "snapshots"}
        t = raw["training"]
        assert set(t) == {"ci", "wrapping", "optimizer", "pgd", "rng", "cuda_rng", "cpu_rng"}
        assert all(t[k].dtype == torch.uint8 and t[k].numel() > 0 for k in ("rng", "cuda_rng", "cpu_rng"))
        assert all(v.device.type == "cpu" and torch.isfinite(v).all() for k in ("ci", "wrapping") for v in t[k].values())
        assert all(v.device.type == "cpu" and torch.isfinite(v).all() for v in (raw["rec_v"], raw["rec_u"]))
        n = len(raw["history"])
        assert [h["root"] for h in raw["history"]] == registration["native_update_roots"][:n]
        assert [h["update"] for h in raw["history"]] == list(range(1, n + 1))
        assert all(r["sha256"] == item["snapshot_sha256"][f"ck-{s}.safetensors"] for s, r in raw["snapshots"].items())
        assert all(r["parity"] == 0 for r in raw["snapshots"].values())
        pgd = t["pgd"]
        assert all(set(pgd[k]) == set(pgd["sources"]) for k in ("exp_avg", "exp_avg_sq"))
        assert pgd["sources"] and pgd["step_count"] > 0
        for k in ("sources", "exp_avg", "exp_avg_sq"):
            assert all(v.device.type == "cpu" and torch.isfinite(v).all() for v in pgd[k].values())
            assert all(v.shape == pgd["sources"][s].shape for s, v in pgd[k].items())
        optimizers = {}
        for label, optimizer in (("native", t["optimizer"]), ("reconstruction", raw["rec_optimizer"])):
            moments = list(optimizer["state"].values())
            assert moments and all("step" in m and "exp_avg" in m and "exp_avg_sq" in m for m in moments)
            assert all(torch.isfinite(m[k]).all() for m in moments for k in ("exp_avg", "exp_avg_sq"))
            optimizers[label] = dict(states=len(moments), groups=len(optimizer["param_groups"]),
                                     steps=dict(Counter(int(m["step"]) for m in moments)))
        item.update(completed_updates=n, resume_sha256=sha(cache), resume_bytes=cache.stat().st_size,
                    history=raw["history"], snapshot_metrics=raw["snapshots"], adam=optimizers,
                    adversary=dict(step=pgd["step_count"], source_shapes={k:list(v.shape) for k,v in pgd["sources"].items()}),
                    rng_state_bytes={k:t[k].numel()*t[k].element_size() for k in ("rng", "cuda_rng", "cpu_rng")},
                    ci_state_entries=len(t["ci"]), wrapper_state_entries=len(t["wrapping"]),
                    reconstruction_shapes={"V":list(raw["rec_v"].shape),"U":list(raw["rec_u"].shape)})
    assert not torch.cuda.is_initialized()
    return result


if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:])
    result = summary(source)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print({k:v["completed_updates"] for k,v in result["seeds"].items()})
