"""KCCL-05 receipt ledger and optional replay. No confirmation runner."""
import hashlib, json, math, subprocess, sys
from pathlib import Path
p=Path(__file__).resolve().parent
def read(name):
    return json.loads((p/name).read_text())
manifest=read("PROVENANCE.json")
for name,expected in manifest["sha256"].items():
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==expected,name
for name,expected in manifest["git_blobs"].items():
    b=(p/name).read_bytes()
    assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==expected,name
shards=[read(f"receipts/roots_{i}_{i+7}.json") for i in range(0,64,8)]
rows=[r for s in shards for r in s["rows"]]
summary=read("summary.json")
pilot=read("pilot.json")["pilot"]
assert len(rows)==len(pilot)==len({r["seed"] for r in rows})==64
assert sum(s["checks"] for s in shards)==summary["checks"]==1224192
for i,row in enumerate(rows):
    assert row["root"]==i
    c=row["causal"]
    assert c["den"]==768 and c["new_den"]==48
    assert all(c["correct"][k]==c["before"]-c["corrupt"][k]+c["recover"][k] for k in range(5))
    assert pilot[i]==dict(unit_id=f"dev-{i}",paired_effect=f'{c["correct"][0]-c["correct"][1]}/768',sham_effects=[f'{v-c["correct"][1]}/768' for v in c["correct"][2:]])
    for j,ph in enumerate(row["phases"]):
        assert ph["regime"]==[0,1,0,2][j]
        for k,a in enumerate(ph["score"]):
            assert (a["old_den"],a["new_den"],a["expired_den"])==((312 if j==0 else 360),96,(16 if j==0 else 24))
            for key in ["old","new","expired"]:
                assert 0<=a[key]<=a[key+"_den"]
            if 2<=k<=6:
                assert a["solves"]==(80 if j==0 else 96)
                assert a["residual"]<=(.05 if k==6 else 1e-8)+1e-12
for j,ph in enumerate(summary["phases"]):
    for k,a in enumerate(ph["score"]):
        for key in ("old","new","expired","old_den","new_den","expired_den","iters","solves","fallback"):
            assert a[key]==sum(r["phases"][j]["score"][k][key] for r in rows)
for k,a in enumerate(summary["overall"]):
    for key in ("old","new","expired","old_den","new_den","expired_den","iters","solves","fallback"):
        assert a[key]==sum(ph["score"][k][key] for ph in summary["phases"])
    for stage in ("fit","update","query"):
        for key in ("ops","sqrt"):
            assert a["cost"][stage][key]==sum(r["costs"][a["arm"]][stage][key] for r in rows)
    assert a["total_ops"]==sum(v["ops"] for v in a["cost"].values())
assert summary["maxPrimalDual"]<1e-7 and summary["maxInverseError"]<1e-4
assert max(summary["maxDose"],summary["maxDelivery"])<1e-8
if "--replay" in sys.argv:
    for i in range(0,64,8):
        actual=subprocess.check_output(["node",str(p/"gym.js"),str(i),str(i+8)])
        assert actual==(p/f"receipts/roots_{i}_{i+7}.json").read_bytes(), f"replay mismatch {i}"
    proc=subprocess.run([sys.executable,str(p/"preflight.py"),"--pilot",str(p/"pilot.json"),"--strict","--report"],capture_output=True)
    assert proc.returncode==2
    assert proc.stdout==(p/"preflight.json").read_bytes()
print("KCCL05_HASH_LEDGER_PASS"+("_REPLAY_PASS" if "--replay" in sys.argv else ""))
