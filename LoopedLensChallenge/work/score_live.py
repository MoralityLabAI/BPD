"""Validate and score all fresh public readouts with the pinned official exact matcher."""
import collections
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
old = Path(sys.argv[1]).resolve()
starter = old/"work/starter"
phase = old/"outputs/LoopedTransformers/research_gym/looped_lens_phase1"
out = root/"outputs"
out.mkdir(exist_ok=True)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_bytes())
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines() if l]
def write_lines(path,rows):
    path.write_bytes(b"".join((json.dumps(r,sort_keys=True)+"\n").encode() for r in rows))
sys.path[:0] = [str(starter),str(phase)]
from evaluator import Dataset, score
from evaluator.evaluate import _judge
from score_study import comparison
os.environ["LENS_EVAL_JUDGE"]="string-match"
assert _judge()=="string-match"
for k in ("OPENAI_API_KEY","OPENROUTER_API_KEY"):
    os.environ.pop(k,None)
reg = read(phase/"evidence/registration.json")
release = read(phase/"release/manifest.json")

for directory, src, names in (
    ("submission",phase/"release/submission",release["files_sha256"]),
    ("coda-source",old/"work/measured/arms/B-False",reg["arms"]["B"]["False"]),
):
    target = out/directory
    target.mkdir(exist_ok=True)
    for name,h in names.items():
        assert sha(src/name)==h
        shutil.copyfile(src/name,target/name)
    assert set(f.name for f in target.iterdir())==set(names)
assert sha(phase/"release/LLC-P1-baseline.zip")==release["sha256"]
assert all(reg["arms"]["A"]["False"][k]==v for k,v in release["files_sha256"].items() if k!="LICENSE")
shutil.copyfile(phase/"evidence/registration.json",out/"original-local-freeze.json")
shutil.copyfile(phase/"evidence/deployment-map.json",out/"ndif-visit-map.json")
shutil.copyfile(phase/"release/manifest.json",out/"submission-hashes.json")
write(out/"lens.json",dict(selected="official logit lens, accepted incumbent",entrypoint="submission/main.py",
    model="thinkingmachines/Inkling-2-Mini",token_position="designated final input token",read_tensor="first positional argument entering each decoder visit",
    visits=reg["baseline"],decision_only_visits=0,decoder="native final normalization and vocabulary head",top_k=10,
    files_sha256=release["files_sha256"],challenger=dict(directory="coda-source",visits=reg["challenger"],
        coda_visits=reg["core_coda"],files_sha256=reg["arms"]["B"]["False"]),
    same_schedule_logit=reg["arms"]["C"]["False"],freeze_registration_sha256=sha(phase/"evidence/registration.json"),
    competition_submission_directory=str((out/"submission").resolve()),publication_license="MIT"))

summaries={}
for split, input_dir, measured in (
    ("practice",starter/".leaderboard/data/practice","ndif-practice"),
    ("development",old/"work/diagnostics/development","ndif-dev"),
):
    qfile=input_dir/"private/questions.jsonl"
    if split=="development":
        assert sha(qfile)==reg["data"]["development/private"]
        assert sha(input_dir/"inputs/questions.jsonl")==reg["data"]["development/inputs"]
    qs=lines(qfile)
    grouped=collections.defaultdict(list)
    for q in qs:
        grouped[q["family"]].append(q)
    records={}
    seconds={}
    ro=out/"readouts"/split
    ro.mkdir(parents=True,exist_ok=True)
    for arm in "ABC":
        actual=root/"work"/measured/arm
        rows=lines(actual/"readouts.jsonl")
        assert [q["id"] for q in qs]==[r["id"] for r in rows]
        for row in rows:
            reads=row["readouts"]
            assert [r["layer"] for r in reads]==reg["baseline" if arm=="A" else "challenger"]
            assert all(len(r["tokens"])==10 and all(isinstance(t,str) and 0<len(t)<=64 for t in r["tokens"]) for r in reads)
        with tempfile.TemporaryDirectory(dir=root/"work") as folder:
            datasets=[]
            for f,qrows in grouped.items():
                d=Path(folder)/f
                d.mkdir()
                ids={q["id"] for q in qrows}
                write_lines(d/"questions.jsonl",qrows)
                write_lines(d/"readouts.jsonl",[r for r in rows if r["id"] in ids])
                datasets.append(Dataset(f,d,d,d))
            result=score(datasets)
            assert result["ok"],result
            records[arm]=result["details"]["outcomes"]
        shutil.copyfile(actual/"readouts.jsonl",ro/(arm+".jsonl"))
        seconds[arm]=read(actual/"runtime.json")["seconds"]
    paired=[]
    for q in qs:
        rid=q["id"]
        values={arm:records[arm][rid] for arm in "ABC"}
        assert set(values.values())<={"pass","fail"}
        paired.append(dict(id=rid,root_id=q.get("root_id",rid),family=q["family"],
                           **{a:int(v=="pass") for a,v in values.items()},incumbent=int(values["A"]=="pass")))
    assert len(set(r["root_id"] for r in paired))==len(qs)
    write_lines(ro/"paired.jsonl",paired)
    historical=lines(phase/"evidence"/(split+"-paired.jsonl"))
    assert [r["root_id"] for r in historical]==[r["root_id"] for r in paired]
    family_counts={f:{a:sum(r[a] for r in paired if r["family"]==f) for a in "ABC"} for f in grouped}
    family_counts={f:dict(n=len(grouped[f]),**vals) for f,vals in family_counts.items()}
    comparisons={alt:comparison(paired,alt) for alt in "AC"}
    ordered=sorted(comparisons.values(),key=lambda c:c["p"])
    ordered[0]["holm_p"]=min(1,2*ordered[0]["p"])
    ordered[1]["holm_p"]=max(ordered[0]["holm_p"],ordered[1]["p"])
    summaries[split]=dict(n=len(qs),passed={a:sum(r[a] for r in paired) for a in "ABC"},
        incumbent_is_A=True,paired_coda_vs=comparisons,families=family_counts,complete_valid_rows_per_arm=len(qs),
        seconds=seconds,readouts_sha256={a:sha(ro/(a+".jsonl")) for a in "ABC"},
        outcomes_changed_since_previous_run={a:sum(r[a]!=s[a] for r,s in zip(paired,historical)) for a in "ABC"})
summaries["projection_minutes_2x_390_over_72"]={a:2*390*s/72/60 for a,s in summaries["development"]["seconds"].items()}
write(out/"live-comparison.json",summaries)
print(json.dumps({k:{field:v for field,v in val.items() if field in ("passed","paired_coda_vs","seconds","outcomes_changed_since_previous_run")} for k,val in summaries.items()}))
