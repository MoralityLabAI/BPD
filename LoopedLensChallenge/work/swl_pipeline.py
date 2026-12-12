"""Fit the pinned SWL01 model on training rows and release the one-time evaluation and causal plan."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "2"
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/swl01/local"
BANK = ROOT / "outputs/swl01/bank"
GYM = ROOT / "work/swl01-source/tournament/storyworld_sae"
WORK = ROOT / "work/swl-local"
sys.path.insert(0, str(GYM))
from gym import analyze, intervene


def wait(path):
    deadline = time.monotonic()+820
    while not path.is_file():
        if time.monotonic()>deadline:
            raise TimeoutError(str(path))
        time.sleep(1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    train = OUT/"capture-train-calibration.npz"
    train_meta = OUT/"capture-train-calibration-manifest.json"
    train_targets = BANK/"evaluator/train_calibration_targets.npz"
    fitted = OUT/"frozen"
    wait(train_meta)
    if not (fitted/"frozen.json").exists():
        analyze.fit(train, train_meta, train_targets, fitted, n_features=32, k=4, steps=96, rank=8, ridge=1.0, seed=177)
    selection = OUT / "feature-selection.json"
    if not selection.exists():
        intervene.select_features(fitted,train,train_meta,selection,visit=12,targets=train_targets,
                                  target_name="p_A_xor_C",feature_count=4)
    print("Feature selection frozen",sha(selection),flush=True)
    subprocess.run([sys.executable,str(WORK/"normalize.py"),"evaluation"],check=True)
    capture = OUT/"capture-evaluation.npz"
    meta = OUT/"capture-evaluation-manifest.json"
    wait(meta)
    # The panel is defined from the public case identities and the frozen dictionaries.
    rows = json.loads(meta.read_bytes())["rows"]
    roster = sorted({row["root_id"] for row in rows})
    plans = []
    names = ["sae_donor","pca_donor","random_projected_donor","residual_transfer","isotropic_noise"]
    status = []
    for i,root in enumerate(roster[:2]):
        recipient = root+"/E1/table/action"
        donor = root+"/E2/table/action"
        panel = OUT/f"panel-{i}"
        if not (panel/"plan.json").exists():
            intervene.plan(fitted,selection,capture,meta,BANK/"public/evaluation.jsonl",panel,
                           recipient_id=recipient,donor_id=donor,requested_l2=1.0,
                           minimum_retained_fraction=0.5,noise_seed=919+i)
        plan = json.loads((panel/"plan.json").read_bytes())
        with np.load(panel/"deltas.npz",allow_pickle=False) as data:
            deltas = np.stack([data["delta_"+name] for name in names])
        norms = np.linalg.norm(deltas,axis=1)
        supported = bool(np.min(norms)>=0.5 and np.ptp(norms)<1e-5)
        status.append({"root":root,"requested_l2":1.0,"eligible":supported,"strengths":norms.tolist(),
                       "source_dose":plan["dose"],"plan_sha256":sha(panel/"plan.json")})
        if supported:
            plans.append((recipient,deltas,norms))
    (OUT/"causal-admission.json").write_text(json.dumps(status,indent=2)+"\n")
    if plans:
        temp = WORK/"plan.partial.npz"
        np.savez(temp, ids=np.array([p[0] for p in plans]),visits=np.full(len(plans),12),arms=np.array(names),
                 directions=np.stack([p[1] for p in plans]).astype(np.float32),
                 strengths=np.stack([p[2] for p in plans]).astype(np.float32))
        temp.replace(WORK/"causal-plan.npz")
    print("Native causal panel released",len(plans),flush=True)
    if not (OUT/"evaluation/results.json").is_file():
        analyze.evaluate(capture,meta,BANK/"evaluator/evaluation_targets.npz",fitted,OUT/"evaluation")
    print("All frozen probes evaluated.",flush=True)


if __name__=="__main__":
    main()
