"""Operator-local entry point. A fresh pilot capture requires three frozen selections."""
import argparse
import gc
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import torch
from safetensors.torch import load_file

from .. import reference
from .native import capture, configure, load, train_seed
from .readout import ARMS, CORE, DIAGNOSTIC, LAYERS, bag, bridge_error, predict, stats, stage_rows, tune
from .registration import code_hashes, common_args
from .worlds import FAMILIES, SEEDS, canonical_bytes, file_hash, read_jsonl


def legacy(records):
    by_world={f:{} for f in FAMILIES}
    for r in records:
        vs=by_world[r["family"]].setdefault(r["world_id"],{})
        vs.setdefault(r["variant"],[]).append(r["rank"])
    family={}
    for f,worlds in by_world.items():
        mrr,hits=[],[]
        for variants in worlds.values():
            assert len(variants)==2 and all(len(ranks)==6 for ranks in variants.values())
            mrr.append(sum(sum(1/r if r is not None else 0 for r in ranks)/6 for ranks in variants.values())/2)
            hits.append(sum(any(r is not None and r<=10 for r in ranks) for ranks in variants.values())/2)
        family[f]=dict(mrr=sum(mrr)/len(mrr),any_top10=sum(hits)/len(hits),worlds=len(worlds))
    return dict(families=family,mean_rr=sum(v["mrr"] for v in family.values())/len(family),
                any_top10=sum(v["any_top10"] for v in family.values())/len(family))


def write_rankings(path,records):
    with ZipFile(path,"w") as z:
        member=ZipInfo("rankings.jsonl",(2026,12,4,0,0,0))
        member.compress_type=ZIP_DEFLATED
        z.writestr(member,b"".join(canonical_bytes(r) for r in records))


def pilot_seed(args,model,tok,reg,seed,states):
    root=args.work/f"seed-{seed}"
    selected=json.loads((root/"selection.json").read_bytes())
    assert selected["registration"]==file_hash(args.work/"registration.json")
    rendered=stage_rows(args.work,reg,"pilot")
    prompt=bag(tok,rendered)
    all_records=[]
    measures={}
    primary={}
    for arm in ARMS:
        dest=root/(arm+".safetensors")
        assert file_hash(dest)==selected["arms"][arm]["sha256"]
        fit=load_file(str(dest))
        sites=[(17,1)] if arm in DIAGNOSTIC else [(l,j) for l in LAYERS for j in range(3)]
        records=[]
        for l,j in sites:
            rr=predict(model,tok,fit,states,rendered,reg,arm,l,j,prompt)
            records.extend(dict(arm=arm,seed=seed,**r) for r in rr)
        fixed=[r for r in records if r["visit"]==29]
        measures[arm]=dict(**stats(fixed),family={f:sum(r["correct"] for r in fixed if r["family"]==f) for f in FAMILIES},
                           bridge_error=bridge_error(fit,states),six_visit=legacy(records) if len(sites)==6 else None)
        if arm in CORE:
            for r in fixed:
                primary.setdefault((r["world_id"],r["variant"]),{})[arm]=dict(token_id=r["token_ids"][0],value=r["value"])
        all_records.extend(records)
    rows=[]
    for r in read_jsonl(args.work/"pilot.jsonl"):
        row={k:r[k] for k in ("stage","family","world","world_id")}
        row.update(visit=29,position="last_prompt",variants=[])
        for v in r["variants"]:
            aliases=reg["numerical_tokens"][str(v["target"])]
            row["variants"].append(dict(id=v["id"],target=v["target"],target_token_id=aliases[0] if aliases else None,
                                        predictions=primary[r["world_id"],v["id"]]))
        rows.append(row)
    report=reference.score(rows,96)
    assert all(abs(report["accuracy"][a]-measures[a]["accuracy"])<1e-12 for a in CORE)
    outcome=dict(seed=seed,registration=file_hash(args.work/"registration.json"),selection=file_hash(root/"selection.json"),
                 reference=report,secondary=measures,design_sensitivity=reference.power_plan(report))
    (root/"pilot.jsonl").write_bytes(b"".join(canonical_bytes(r) for r in rows))
    write_rankings(root/"rankings.zip",all_records)
    (root/"pilot-report.json").write_bytes(canonical_bytes(outcome))
    print("Pilot",seed,report["status"],report["accuracy"],report["gain"],flush=True)


def run(args):
    args.work=args.work.resolve()
    reg=json.loads((args.work/"registration.json").read_bytes())
    assert reg["source"]==code_hashes(),"Sources changed after registration"
    assert tuple(reg["seeds"])==SEEDS
    requested=(args.seed,) if args.seed is not None else SEEDS
    if args.part in ("all","pilot") and requested!=SEEDS:
        raise ValueError("Scoring the pilot requires the three-seed gate")
    configure(151)
    with load(args) as (model,tok):
        if args.part in ("all","fit","train","tune"):
            fit=capture(args,model,tok,reg,"fit")
            if args.part in ("all","fit","tune"):
                tuning=capture(args,model,tok,reg,"tune")
        if args.part in ("all","train"):
            for seed in requested:
                train_seed(args,model,tok,reg,seed,fit)
                gc.collect(); torch.cuda.empty_cache()
        if args.part in ("all","tune"):
            for seed in requested:
                tune(args,model,tok,reg,seed,fit,tuning)
        if args.part in ("all","pilot"):
            seals={}
            for seed in SEEDS:
                selection=args.work/f"seed-{seed}"/"selection.json"
                obj=json.loads(selection.read_bytes())
                assert obj["registration"]==file_hash(args.work/"registration.json")
                for arm,chosen in obj["arms"].items():
                    assert file_hash(selection.parent/(arm+".safetensors"))==chosen["sha256"]
                seals[str(seed)]=file_hash(selection)
            lock=args.work/"pilot-lock.json"
            payload=canonical_bytes(dict(registration=file_hash(args.work/"registration.json"),selections=seals))
            if lock.exists(): assert lock.read_bytes()==payload
            else: lock.write_bytes(payload)
            states=capture(args,model,tok,reg,"pilot")
            for seed in SEEDS: pilot_seed(args,model,tok,reg,seed,states)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    common_args(parser)
    parser.add_argument("--part",choices=("all","fit","train","tune","pilot"),default="all")
    parser.add_argument("--seed",type=int,choices=SEEDS)
    run(parser.parse_args())
