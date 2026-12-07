"""Independent receipt/kernel replay for MRD-02 development artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from Manifold.gym.mrd02 import native_readout as study
from Manifold.gym.mrd01_v2 import native_ci as v2


def read(path):
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    d=a.directory
    status=read(d/"status.json")
    manifest=read(d/"root_manifest.json")
    captures=read(d/"capture_receipts.json")
    expected=read(d/"scores.json")
    summary=read(d/"summary.json")
    scales=read(d/"kernel_scales.json")
    assert status["stage"]=="development_complete"
    assert not status["confirmation_generated"] and not status["confirmation_scored"]
    assert status["hard_memory_cap_bytes"]<=6*1024**3
    assert status["checkpoint_sha256"]==v2.trm.TRM_CHECKPOINTS["gaoxin492"]["sha256"]
    nfit=len(manifest["pairs"]["fit"]); ndev=len(manifest["pairs"]["dev"])
    assert nfit==summary["fit_roots"] and ndev==summary["development_roots"]
    excluded=manifest["excluded_orbit_hashes"]
    assert len(excluded)==480 and len(set(excluded))==480
    seen=set(excluded); all_receipts=[]
    for split in ("fit","dev"):
        assert len(captures[split])==len(manifest["pairs"][split])
        for roots,rows in zip(manifest["pairs"][split],captures[split]):
            assert len(roots)==len(rows)==2
            r1,r2=roots
            sig=r1["orbit_invariant_sha256"]
            mask="".join("0" if ch=="." else "1" for ch in r1["question"])
            assert hashlib.sha256(repr(v2.mask_signature(mask)).encode()).hexdigest()==sig
            assert sig not in seen and sig==r2["orbit_invariant_sha256"]
            seen.add(sig)
            assert r1["question"].translate(str.maketrans("12","21"))==r2["question"]
            for root,row in zip(roots,rows):
                assert root["id"]==row["id"] and root["cell"]==row["cell"] and root["label"]==row["label"]
                assert row["native_parity"] and row["wall_seconds"]<=25
                assert row["shape"]==[97,512]
                assert len(row["features"])==8
                for key,f in row["features"].items():
                    assert f["shape"]==([81,10] if key=="input_onehot" else [97,512])
                    assert len(f["sha256"])==64
                all_receipts.append(row)
    with np.load(d/"linear_grams.npz",allow_pickle=False) as data:
        K={key:data[key] for key in data.files}
    assert len(K)==29 and len(scales)==20
    assert set(K)==set(expected)
    for key,matrix in K.items():
        assert matrix.shape==(nfit+ndev,nfit+ndev)
        assert np.isfinite(matrix).all()
        assert np.allclose(matrix,matrix.T,rtol=1e-12,atol=1e-12)
        assert abs(np.trace(matrix[:nfit,:nfit])/nfit-1)<1e-10
        assert np.linalg.eigvalsh(matrix).min()>-1e-8
    for v in study.VISITS:
        for scope in ("cell","all","context"):
            assert np.array_equal(K[f"v{v}_joint_{scope}"],(K[f"v{v}_h_{scope}"]+K[f"v{v}_l_{scope}"])/2)
    got=study.evaluate(K,nfit)
    max_error=0.0
    for key,row in got.items():
        ref=expected[key]
        max_error=max(max_error,float(np.max(np.abs(np.asarray(row["dev_scores"])-np.asarray(ref["dev_scores"])))))
        assert np.allclose(row["dev_scores"],ref["dev_scores"],rtol=1e-10,atol=1e-10)
        assert row["paired_correct"]==ref["paired_correct"]
        assert row["shuffled_accuracies"]==ref["shuffled_accuracies"]
    replay=study.summarize(got,captures["dev"],nfit)
    assert replay==summary
    report={"scope":"saved Gram/receipt replay, not a second native forward campaign",
            "native_capture_receipts":len(all_receipts),"distinct_new_orbits":nfit+ndev,
            "kernel_count":len(K),"maximum_score_replay_error":max_error,
            "maximum_capture_wall_seconds":max(r["wall_seconds"] for r in all_receipts),
            "maximum_reported_child_rss_kib":max(r["child_peak_rss_kib"] for r in all_receipts),
            "readout_gate_pass":summary["early_readout_gate_pass"],
            "allocation":summary["allocation"],"confirmation_generated":False}
    v2.save(d/"replay_audit.json",report)
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
