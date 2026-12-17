"""Verify KCCL-11 development receipts, masks, and optional replay."""
import hashlib,json,subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda n:json.loads((p/n).read_text())
m=read("PROVENANCE.json")
for n,h in m["sha256"].items():
    assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
for n,h in m["git_blobs"].items():
    b=(p/n).read_bytes()
    assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==h,n
shards=[read(f"receipts/roots_{i}_{i+7}.json") for i in range(0,64,8)]
rows=[r for s in shards for r in s["rows"]]
s=read("summary.json"); pilot=read("pilot.json")["pilot"]; codec=read("codec_receipt.json")
assert [r["root"] for r in rows]==list(range(64))
assert len({r["seed"] for r in rows})==64
assert sum(a["checks"] for a in shards)==s["checksOriginal"]==1029454
for i,r in enumerate(rows):
    a=r["primary"]["counts"]
    assert r["primary"]["den"]==4096
    assert pilot[i]==dict(unit_id=f"dev-{i}",paired_effect=f"{a[0]-a[1]}/4096",sham_effects=[f"{v-a[2]}/4096" for v in a[3:]])
    assert len(r["primary"]["batches"])==16
    assert a==[sum(b["counts"][k] for b in r["primary"]["batches"]) for k in range(6)]
    for b in r["primary"]["batches"]:
        assert all(len(set(ids))==len(ids)==b["dose"] for ids in b["selected"])
        assert b["counts"][0]>=b["counts"][1]
    all_masks=r["prior"]+[w for phase in r["phases"] for w in phase["offers"]]
    for arm,f in r["final"].items():
        admitted=set(range(8))
        for j,ph in enumerate(r["phases"]):
            v=ph["arms"][arm]
            assert v["retainedBefore"]==v["retainedAfter"]==len(admitted)
            assert v["oldCorrect"]==32*len(admitted)
            assert v["den"]==256 and v["oldDen"]==32*(8+j*8)
            assert v["correct"]==32*v["served"]==v["parityCalls"]
            assert len(set(v["admitted"]))==v["served"]
            assert all(8+8*j<=id<16+8*j for id in v["admitted"])
            admitted.update(v["admitted"])
            assert v["headCount"]+v["spills"]==len(admitted)
            assert v["bytes"]==56+9*v["rank"]+max(1,(v["rank"]+7)//8)*v["headCount"]+8*v["spills"]<=208
        B=[int(w,16) for w,_ in f["basis"]]
        actual={}
        for id,c in f["heads"]:
            w=0
            for k,x in enumerate(B):
                if c&(1<<k): w^=x
            assert w==int(all_masks[id],16)
            actual[id]=w
        for id,w in f["spillRecords"]:
            assert id not in actual and w==all_masks[id]
            actual[id]=int(w,16)
        assert set(actual)==admitted and f["served"]==len(admitted)
for j,ph in enumerate(s["phases"]):
    for arm,a in ph["arms"].items():
        for k,v in a.items():
            assert v==sum(r["phases"][j]["arms"][arm][k] for r in rows),(j,arm,k)
assert s["primary"]["counts"]==[sum(r["primary"]["counts"][k] for r in rows) for k in range(6)]
assert codec["peakBytes"]==178 and codec["totalServed"]==3584
assert all(a["finalRank"]==10 and a["finalServed"]==56 and a["finalBytes"]==178 for a in codec["allRoots"])
proc=subprocess.run([sys.executable,str(p/"preflight.py"),"--pilot",str(p/"pilot.json"),"--strict","--report"],capture_output=True)
assert proc.returncode==2 and proc.stdout==(p/"preflight.json").read_bytes()
if "--replay" in sys.argv:
    count=0
    for i,old in zip(range(0,64,8),shards):
        for name in ("gym_registered.js","gym.js"):
            new=json.loads(subprocess.check_output(["node",str(p/name),str(i),str(i+8)]))
            assert new["rows"]==old["rows"],(name,i)
            if name=="gym_registered.js": assert new==old
            else: count+=new["checks"]
    assert count==s["checksCorrected"]==1039600
    assert json.loads(subprocess.check_output(["node",str(p/"codec.js")]))==codec
print("KCCL11_HASH_LEDGER_PREFLIGHT_PASS"+("_REPLAY_PASS" if "--replay" in sys.argv else ""))
