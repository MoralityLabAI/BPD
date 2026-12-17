"""Verify KCCL-12 immutable development receipts; no confirmation generator."""
import hashlib,json,subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda n:json.loads((p/n).read_text())
m=read("PROVENANCE.json")
for n,v in m["locks"].items():
    b=(p/n).read_bytes()
    assert hashlib.sha256(b).hexdigest()==v["sha256"],n
    assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==v["git_blob"],n
shards=[read(f"receipts/roots_{i}_{i+7}.json") for i in range(0,64,8)]
rows=[r for s in shards for r in s["rows"]]
s=read("summary.json");pilot=read("pilot.json")["pilot"]
assert [r["root"] for r in rows]==list(range(64))
assert len({r["seed"] for r in rows})==64
assert sum(a["checks"] for a in shards)==s["assertions"]==4663091
widths=[0,4,8,16,8,16]
for i,r in enumerate(rows):
    assert len(r["phases"])==6 and r["labels"]==2016 and r["diagnosticLabels"]==2304
    for arm,h in r["final"].items():
        prev=r["initial"][arm]["served"]
        assert prev==8 and r["initial"][arm]["den"]==256
        rank=r["initial"][arm]["rank"]
        for j,phase in enumerate(r["phases"]):
            v=phase["arms"][arm]
            assert v["den"]==256 and 0<=v["served"]<=8
            assert v["correct"]+v["flips"]==v["served"]*32
            assert v["certified"]<=32*v["served"] and v["violations"]==0
            assert v["bytes"]<=1200 and rank<=v["rank"]<=10
            assert v["preserved"]==prev and v["stored"]==prev+v["served"]
            assert sum(v["types"])==v["served"] and v["maxRelativeBound"]<=.0625+1e-14
            prev=v["stored"]; rank=v["rank"]
        assert h["stored"]==h["served"]==prev and h["den"]==1792
        assert h["correct"]+h["flips"]==prev*32 and h["violations"]==0
        assert h["correct"]==r["initial"][arm]["correct"]+sum(v["arms"][arm]["correct"] for v in r["phases"])
        raw=bytes.fromhex(h["serializedHex"])
        assert len(raw)==h["bytes"]<=1200
        assert raw[:4]==bytes([0x12,h["rank"],56,0])
        off=25+37*h["rank"];tags=int.from_bytes(raw[4:25],"little");counts=[0]*6
        for k in range(56):
            t=(tags>>(3*k))&7
            assert t<=5
            if t:
                counts[t]+=1
                d=36 if t>=4 else h["rank"]
                off+=5+(d*widths[t]+7)//8
                assert off<=len(raw)
        assert off==len(raw) and counts==h["types"] and sum(counts)==h["stored"]
    pr=r["primary"];a=pr["counts"]
    assert pr["den"]==2048 and len(pr["batches"])==8
    assert a==[sum(b["counts"][k] for b in pr["batches"]) for k in range(6)]
    for b in pr["batches"]:
        assert b["eligible"][0]>=b["eligible"][1]
        assert all(0<=v<=32*n for v,n in zip(b["counts"],b["eligible"]))
        if b["dose"]==2:
            assert len(b["selected"])==6
            assert all(len(ids)==2 and ids[0]<ids[1] for ids in b["selected"])
        else: assert all(v==b["counts"][0] for v in b["counts"])
    assert pilot[i]==dict(unit_id=f"dev-{i}",paired_effect=f"{a[0]-a[1]}/2048",sham_effects=[f"{v-a[2]}/2048" for v in a[3:]])
assert s["primary"]["counts"]==[sum(r["primary"]["counts"][k] for r in rows) for k in range(6)]
for a in s["overall"]:
    arm=a["arm"]
    for k in ("served","correct","den","certified","violations","flips","materialMacs","queryMacs","trials","preserved"):
        assert a[k]==sum(v["arms"][arm][k] for r in rows for v in r["phases"]),(arm,k)
assert s["gates"]==dict(capacityAndCertificateAndRetention=True,service90=True,accuracy90=True,beatsGreedy=True)
proc=subprocess.run([sys.executable,str(p/"preflight.py"),"--pilot",str(p/"pilot.json"),"--strict","--report"],capture_output=True)
assert proc.returncode==2 and proc.stdout==(p/"preflight.json").read_bytes()
if "--replay" in sys.argv:
    for i in range(0,64,8):
        new=subprocess.check_output(["node",str(p/"gym.js"),str(i),str(i+8)])
        assert new==(p/f"receipts/roots_{i}_{i+7}.json").read_bytes(),i
print("KCCL12_HASH_LEDGER_PREFLIGHT_PASS"+("_REPLAY_PASS" if "--replay" in sys.argv else ""))
