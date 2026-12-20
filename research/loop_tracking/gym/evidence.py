"""Collect the editable report's data from the two local research trees."""
import argparse
import json
from pathlib import Path

from bpd_gym import HERE, HEAD, canonical_hash, require

NATIVE_HEAD = "e111ec26ea76a1c82f767af22b8e7216e8c0b51c"


def collect(pknt):
    ids = {}
    def read(base, name):
        directory = pknt if base=="pknt" else HERE.parent
        doc = json.loads((directory/(name+".json")).read_bytes())
        fingerprint = doc.pop("receipt_sha256")
        require(fingerprint==canonical_hash(doc),"invalid receipt "+name)
        ids[base+"/"+name+".json"] = fingerprint
        return doc

    native = read("pknt","baseline")
    effects = read("pknt","local-results")
    arms = effects["arms"]
    tracking = read("bpd","results")["tracking"]
    blind = read("bpd","blind/summary")["detection"]
    single = read("bpd","transfer/result")
    multi = read("bpd","multi/result")
    horizon = read("bpd","horizon/result")
    diagnostic = read("bpd","horizon/diagnostic")
    proof = read("bpd","horizon/proof-check")
    paths = read("bpd","horizon/paths")
    lock = read("bpd","horizon/lock")
    replay = read("bpd","gym/replay")
    comparison = read("bpd","gym/comparison")
    require(proof["paths"]==ids["bpd/horizon/paths.json"],"proof sample mismatch")
    require(horizon["scores"]==paths["scores"]==replay["score_receipt"],"panel mismatch")
    require(replay["rates"]==comparison["rates"]["replay"],"different baselines")
    require(all(x["mean"]==replay["rates"][k] for k,x in horizon["budgets"].items()),
            "wrong cohort means")

    return dict(
        date="2026-12-20",archive=HEAD,native_head=NATIVE_HEAD,receipts=ids,
        behavior=native["summary"]["all"],
        localization={name:dict(raw=arms[name+"-localtest"]["by_arm"][name],
                                net=arms[name+"-localtest"]["adjusted"],
                                test=effects["tests"][name]) for name in ("value","axis")},
        components={k:arms[k+"-localcal"]["adjusted"]["mean"] for k in ("factor","component")},
        tracking=dict(rank8_accuracy=tracking["sender-3"]["accuracy"][3],
                      rank8_energy=tracking["sender-3"]["energy"][3],
                      rank_forecast_hits=sum(r.get("within_tolerance",0) for r in tracking.values())),
        single_view={k:d["balanced"] for k,d in blind.items()},
        single_meter=dict(familiar=single["familiar"]["means"]["innovation"],new=single["primary"]),
        multi_meter={k:v["primary"] for k,v in multi["budgets"].items()},
        output_change=multi["heads"]["pairs"],
        gate={k:lock["report"][k]*32 for k in ("mean_pilot_effect","mechanistic_variation_floor",
                                              "upper_sham_quantile","approx_resolvable_effect")},
        horizon=dict(means=replay["rates"],contrasts=horizon["contrasts"],
                     receiver=horizon["receiver"],diagnostics=diagnostic),
        sample=dict(counts=paths["counts"],fits=paths["n"],fixed_signs=paths["signs_checked"],
                    batches=proof["verified_batches"],size=proof["trajectories_per_batch"]),
        development=dict(plan=replay["plan"],control=comparison))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pknt",type=Path,default=HERE.parent/"native_evidence",
                     help="path to PianoKeyNeckTie/research/nanbeige43_bitagent")
    cli.add_argument("--out",type=Path,help="write a new snapshot instead of checking the included one")
    args = cli.parse_args()
    bundle = collect(args.pknt)
    bundle["receipt_sha256"] = canonical_hash(bundle)
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(bundle,f,indent=2,sort_keys=True)
            f.write("\n")
    else:
        require(bundle==json.loads((HERE/"evidence.json").read_bytes()),"snapshot mismatch")
    print("Checked",len(bundle["receipts"]),"receipts.",bundle["receipt_sha256"])
