"""Verify study artifacts and write the final delivered manifest and contest results."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/swl01"


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def run():
    acceptance=read(OUT/"contest/coda-server-acceptance.json")
    upload=read(OUT/"contest/coda-upload.json")
    assert acceptance["submission_id"]==upload["submission_id"] and acceptance["remaining"]==0
    archive=OUT/"contest/coda-submitted.zip"
    assert digest(archive)==upload["sha256"]==acceptance["zip_sha256"]
    with ZipFile(archive) as z:
        assert set(z.namelist())==set(upload["files_sha256"])
        for name,expected in upload["files_sha256"].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest(OUT/"contest/coda-candidate"/name)==expected
    registration=read(ROOT/"outputs/original-local-freeze.json")
    assert all(upload["files_sha256"][k]==v for k,v in registration["arms"]["B"]["False"].items())
    save("lens.json",dict(candidate=upload["candidate"],submission_id=upload["submission_id"],
        submission_directory="contest/coda-candidate",archive="contest/coda-submitted.zip",
        archive_sha256=upload["sha256"],files_sha256=upload["files_sha256"],model="thinkingmachines/Inkling-2-Mini",
        visits=registration["challenger"],native_coda_visits=registration["core_coda"],
        readout="One designated token per visit. Native full-sequence coda from the source visit on the first six, native logit lens on the last four.",
        approval=upload["owner_approval"],license="MIT"))
    assert read(OUT/"bank-audit.json")["passed"]
    for directory,train,eval_manifest in ((OUT/"local","capture-train-calibration-manifest.json","capture-evaluation-manifest.json"),
                                        (OUT/"ndif-fit","manifest.json","evaluation-capture/manifest.json")):
        frozen=read(directory/"frozen/frozen.json")
        assert all(digest(directory/"frozen"/name)==sha for name,sha in frozen["artifacts_sha256"].items())
        assert all(read(directory/v)["complete"] for v in (train,eval_manifest))
        evaluation=read(directory/"evaluation/results.json")
        assert evaluation["n_roots"]==6 and evaluation["n_cases"]==24 and evaluation["frozen_sha256"]==digest(directory/"frozen/frozen.json")
        assert set(r["root_id"] for r in read(directory/eval_manifest)["rows"]).isdisjoint(frozen["exposure_root_ids"])
    local=OUT/"local"
    for stem,n in (("train-calibration",64),("evaluation",24)):
        file=local/f"capture-{stem}.npz"
        assert digest(file)==read(local/f"capture-{stem}-manifest.json")["capture_sha256"]
        with np.load(file) as data:
            assert data["activations"].shape==(n,6,2304) and data["native_final_logits"].shape==(n,200058)
            assert data["query_input"].shape==(n,3,2304)
            assert all(np.isfinite(data[k]).all() for k in ("activations","native_final_logits","query_input"))
    ledger=[json.loads(s) for s in (local/"causal-native/ledger.jsonl").read_bytes().splitlines()]
    assert len(ledger)==14 and set(Counter(r["id"] for r in ledger).values())=={7}
    assert all(digest(local/"causal-native"/r["npz"])==r["npz_sha256"] for r in ledger)
    assert all(r["clean_logit_max_abs_delta"]==0 for r in ledger if r["arm"]=="identity")
    assert len(read(OUT/"contest/swl-dose-repair.json")["panels"])==2
    reports=read(OUT/"api/full-allowance-summary.json")
    assert all(reports["by_effort"][k]["exact"]==n for k,n in [("0.0",2),("low",96)])
    assert reports["wire_finishes"]=={"stop":107}
    if acceptance["status"]=="scored":
        baseline=read(OUT/"contest/status.json")["submissions"][0]
        assert baseline["id"]==upload["prior_id"]
        baseline_rate=baseline["metrics"]["pass_rate"]
        coda_rate=acceptance["metrics"]["pass_rate"]
        save("contest/grade.json",dict(submission_id=acceptance["submission_id"],
            verified_utc=acceptance["verified_utc"],public_pass_rate=coda_rate,
            prior_submission_id=baseline["id"],prior_public_pass_rate=baseline_rate,
            change_percentage_points=round(100*(coda_rate-baseline_rate),4),flagged=acceptance["flagged"],
            submitted_archive_sha256=digest(archive),scope="Official public leaderboard aggregate"))
    save("results.json",dict(contest=acceptance,decision="Owner approved frozen full-sequence coda under MIT after reviewing the failed four-family release gate.",
        development=dict(roots=72,incumbent_original=24,incumbent_repeat=25,schedule_control=25,
            coda_original=32,coda_repeat=28,l5_coda=29,l6_coda=28,
            historical_heldback=dict(incumbent=25,coda=28,improving_families=3,holm_adjusted_p=0.6875)),
        runtime=dict(dev_72_seconds=89.282,projection_roots=390,per_root_safety_factor=2,projected_minutes=16.12),
        behavioral=dict(primary_planned=144,primary_oracle_exact=48,primary_length_limited=96,
            uncapped_retries_exact=96,separate_effort_zero_diagnostic_exact=16,separate_diagnostic_planned=18,
            separate_effort_zero_uncapped_retries_exact=2,actual_inspection_secret_worlds=["evaluation/0003"],
            realized_reward_after_paid_observation=3),
        native=dict(training_roots=12,calibration_roots=4,held_out_roots=6,local_visits=[12,17,24,29,36,41],
            ndif_semantic_visits=[12,42,47],local_causal_forwards=14,local_causal_roots=2,
            ndif_causal_roots=2,local_causal_summary="local/causal-native/effects.json",ndif_causal_summary="contest/swl-dose-repair.json",
            fit="local/frozen/frozen.json",held_out_semantics="local/evaluation/results.json",interpretation="findings.md"),
        full_paired_development="../readouts/development/paired.jsonl",hybrid_comparison="../bpd-hybrid/scores.json",
        historical_handoff="Original preparation ZIP and Markdown contents were unavailable. Contest sources and dev roots are bound to the local December 4 freeze."))
    files={str(p.relative_to(OUT)).replace("\\","/"):digest(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="artifact-sha256.json"}
    save("artifact-sha256.json",files)
    print("Verified",len(files),"artifacts and",len(ledger),"causal forwards")


if __name__=="__main__":
    run()
