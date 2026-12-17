"""Recompute and verify all integer accuracy counts; generate preflight inputs.
Use Python 3.13.5 / NumPy 2.3.5, OPENBLAS_NUM_THREADS=1.
Run from this directory: python replay.py
"""
from pathlib import Path
from fractions import Fraction
import csv, json, hashlib, os, subprocess, sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
here=Path(__file__).resolve().parent
os.chdir(here)
raw=subprocess.check_output([sys.executable,"pilot.py"])
Path("results.json").write_bytes(raw)
data=json.loads(raw); expected=list(csv.DictReader(open("accuracy_counts.csv"),delimiter=";"))
assert len(data["roots"])==len(expected)==12
for root,row in zip(data["roots"],expected):
    assert root["seed"]==int(row["seed"])
    for label,counts in row.items():
        if label=="seed":continue
        group,key=("edits",label[5:]) if label.startswith("edit_") else ("arms",label)
        assert not root[group][key]["failed"]
        assert [round(a*256) for a in root[group][key]["acc"]]==list(map(int,counts.split(","))), (row["seed"],label)
print("All 792 accuracy counts verified.")
print("Full receipt SHA256", hashlib.sha256(raw).hexdigest())
print("Original SHA256 e37360128d1452d18d2c5d73ca1a8c17965261b47eb705d7b7b833ebe9648a98")
for lane in ("training","edit"):
    rows=[]
    for root in data["roots"]:
        a=root["arms"] if lane=="training" else root["edits"]; d=5
        v=Fraction(a["target"]["acc"][d])-(Fraction(a["random1"]["acc"][d])+Fraction(a["random2"]["acc"][d]))/2
        s=Fraction(a["random1"]["acc"][d])-Fraction(a["random2"]["acc"][d])
        rows.append(dict(unit_id=str(root["seed"]),paired_effect=str(v),sham_effects=[str(s)]))
    spec=dict(schema_version=1,experiment_id="BPD-RLG-01-"+lane,independent_unit="independent teacher/init/evaluation seed",alpha="0.05",scientific_min_effect="0.08",target_effect="0.20",measurement_resolution="1/256",sham_quantile="0.95",sham_confidence="0.95",planned_comparisons=48,confirm_units_planned=64,pilot=rows,pilot_from_development_only=True,heldout_sealed=False,units_independent=True)
    Path("pilot_"+lane+".json").write_text(json.dumps(spec,indent=2)+"\n")
    code=subprocess.call([sys.executable,"preflight.py","--pilot","pilot_"+lane+".json","--report","--strict","--out","preflight_"+lane+".json"])
    assert code==2, (lane,code)
    print(lane, json.loads(Path("preflight_"+lane+".json").read_text())["verdict"],"strict exit",code)
