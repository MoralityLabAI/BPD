"""Recompute the full horizon analysis. Use --build to verify all proof batches."""
import argparse
from pathlib import Path

import numpy as np
from tracefixer.schema import canonical_sha256

from certify import verify_proofs
from estimate import report, load_margins
from gate import plan
from mechanism import diagnostic
from protocol import (HERE,FITS,PAIRS,PRIOR,ROOTS,previous,get,read,frozen,
                      sha256_file,panel,spec,training)
from trajectories import construct
from verify import same
from windows_bpd import infer


def check_cohort(fits):
    known,reads = {fits["original"]},set()
    for source in (previous.parent,previous):
        old = source.read("fits")
        assert old["original"]==fits["original"]
        assert old["model"]==fits["model"] and old["modeling"]==fits["modeling"]
        known.update(f["new"]["meter"] for f in old["fits"])
        reads.update(f[key]["read"] for f in old["fits"] for key in ("new","familiar"))
    assert len(known)==193 and len(fits["fits"])==FITS
    assert max(fits["largest_pair_cosine"],fits["largest_prior_cosine"])<.99
    assert sum(sum(b["used"]) for b in fits["batches"])==FITS*2*PAIRS
    for i,(f,group) in enumerate(zip(fits["fits"],training(),strict=True)):
        assert f["trial_sha"]==canonical_sha256(group)
        assert f["index"]==i and f["seed"]==48123000+i
        assert min(group)>=900000 and max(group)<1000000
        assert f["gamma"]>0 and f["ridge"]>0 and 0<=f["new"]["correct"]<=2*PAIRS
        assert f["new"]["meter"] not in known and f["new"]["read"] not in reads
        known.add(f["new"]["meter"])
        reads.add(f["new"]["read"])


def check_panel(tx,rx):
    assert tx["identity_max"]==rx["identity_max"]==tx["replay_max"]==rx["early_max"]==0
    assert tx["weight"]==get("tx-dev")["weight"] and tx["router"]==get("tx-dev")["router"]
    assert rx["weight"]==get("rx-dev")["weight"] and rx["axis"]==get("rx-dev")["axis"]
    assert len(tx["full_checks"])==2 and len(tx["adapters"])==1+FITS
    prompts,receiver,families = set(),set(),set()
    for split in ("cal","test"):
        prompts.update(map(tuple,get("sender-"+split,PRIOR)["ids"]))
        receiver.update(r["prompt_sha256"] for r in get("receiver-"+split,PRIOR)["rows"])
    for sender,reader in [(get("tx-dev"),get("rx-dev")),(get("tx-test"),get("rx-test")),
                          (previous.parent.read("tx"),previous.parent.read("rx")),
                          (previous.read("tx"),previous.read("rx"))]:
        prompts.update(tuple(r["ids"]) for r in sender["rows"])
        families.update(r["family"] for r in sender["rows"])
        receiver.update(r["prompt_sha256"] for r in reader["rows"])
    for j,(a,b,c) in enumerate(zip(tx["rows"],rx["rows"],panel(),strict=True)):
        assert all(a[k]==v for k,v in c.items()) and a["family"] not in families
        assert tuple(a["ids"]) not in prompts and len(a["ids"])==7
        prompts.add(tuple(a["ids"]))
        assert b["root"]==f"quote43-bpdlink-horizon-{8000+j}" and b["seed"]==208000+j
        assert b["prompt_sha256"] not in receiver and len(b["arms"])==7
        receiver.add(b["prompt_sha256"])
        for pair in b["arms"]:
            assert len(pair)==2
            for arm in pair:
                assert arm["requested"]==22.661096572875977
                assert abs(arm["delivered"]/arm["requested"]-1)<=.02
                assert abs(arm["radius_change"])<=.002
    for i,f in enumerate(tx["adapters"]):
        assert i==f["index"] and f["max_radius"]<=.002 and len(f["route"])==ROOTS
        assert f["opposite"]==sum(p[0]!=p[1] for p in f["route"])
        assert f["cue_correct"]==sum(p[r["keep"].index(True)]==int(r["cue"]=="B")
                                      for p,r in zip(f["route"],tx["rows"],strict=True))
    assert tx["adapters"][0]["route"]==[r["route"] for r in tx["rows"]]


def check(doc,fields):
    record = dict(doc)
    record.pop("receipt_sha256")
    same(record,fields)


def replay(planner,build=None):
    lock,fits,tx,rx,scores,result,paths,proof,diag = docs = [
        read(k) for k in ("lock","fits","tx","rx","scores","result","paths","proof-check","diagnostic")]
    for doc in docs:
        for name,digest in doc["source"].items():
            file = (HERE/name).resolve()
            assert file.is_relative_to(PRIOR) and sha256_file(file)==digest,name
    assert lock["dev"]==get("rx-dev")["receipt_sha256"] and lock["spec"]==spec()
    assert lock["planner"]==get("gate")["planner"]==sha256_file(planner)
    same(plan(spec(),planner),lock["report"])
    run = frozen()
    assert all(d["frozen"]==run for d in (fits,tx,rx,scores))
    assert tx["fits"]==fits["receipt_sha256"]
    assert scores["tx"]==tx["receipt_sha256"] and scores["rx"]==rx["receipt_sha256"]
    assert scores["basis"]==previous.read("freeze")["basis"]
    assert scores["bpd"]==previous.read("freeze")["bpd"] and scores["closure"]<1.e-4
    check_cohort(fits)
    check_panel(tx,rx)
    path = HERE/"observations.npz"
    assert scores["observations"]==sha256_file(path)
    h = load_margins()
    assert h.size==scores["cells"]==358400 and scores["reorder_max"]==0
    assert scores["ties"]==int((h==0).sum())
    with np.load(path,allow_pickle=False) as f:
        for mask in (0,5478):
            np.testing.assert_array_equal(infer(f["a"],f["b"],scores["seed"]^mask),h)
    check(result,report())
    check(diag,diagnostic())
    data,meta = construct()
    assert data==(HERE/"paths.jsonl").read_bytes()
    check(paths,dict(archive=sha256_file(HERE/"paths.jsonl"),**meta))
    assert proof["paths"]==paths["receipt_sha256"]
    for key,filename in [("proofs","proofs"),("openings","openings"),("verification_key","vk")]:
        assert proof[key]==sha256_file(HERE/(filename+".json"))
    print("Verified nine receipts, 100 fits, 358400 pair margins twice, all contrasts,",
          "mixed controls and 11200 fixed-point signs on 100 paths.")
    if build:
        check(proof,verify_proofs(build.resolve()))
    else:
        print("Only proof file digests checked. Give --build to execute the Groth16 verifier.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("planner",type=Path)
    parser.add_argument("--build",type=Path)
    args = parser.parse_args()
    replay(args.planner,args.build)
