"""Freeze local dependencies, split membership, controls and token vocabulary."""
import argparse
import json
from importlib import metadata
from pathlib import Path
import re
import subprocess
import sys

from tokenizers import Tokenizer

from .. import reference
from .worlds import COUNTS, FAMILIES, SEEDS, canonical_bytes, cohort, curriculum, file_hash, hash_bytes

HERE = Path(__file__).resolve().parent
CHECKPOINT_SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
SNAPSHOT_SHA = "efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5"
CHECKPOINT_REV = "b85c3cfa615fc413cc9af3379f491b963f3b586a"
LOOPED_REV = "9ad3a84d0c79537f20ded305d87d7af36f25428a"
BASE = "a8a80e75a8eebf6f444ecf99a00a9225260cbbce"


def integer(token):
    word = token.strip()
    return int(word) if re.fullmatch(r"-?[0-9]+",word) else None


def audit_vocab(tok):
    result = {i:[] for i in range(8)}
    count = tok.get_vocab_size()
    assert sorted(tok.get_vocab().values()) == list(range(count))
    for start in range(0,count,4096):
        ids = list(range(start,min(start+4096,count)))
        for i,t in zip(ids,tok.decode_batch([[j] for j in ids],skip_special_tokens=False),strict=True):
            v=integer(t)
            if v in result: result[v].append(i)
    return result


def write_once(path, data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Existing registration differs: {path}")
    else:
        path.write_bytes(data)


def local_paths(ws):
    return dict(looped=ws/"outputs/LoopedTransformers", snapshot=ws/"work/bpd-site17/snapshot",
                historical=ws/"outputs/BPD/mechinterp/bpd/experiments/inkling_loop_lens/lens_ladder/evidence/development-ranks.jsonl",
                planner=ws/"work/fuse-evalmath/skills/evalmath-mechinterp-power/scripts/preflight.py")


def resolution(files, work):
    dev = {}
    for line in files["historical"].read_bytes().splitlines():
        row=json.loads(line)
        if row["visit"]==29 and row["arm"] in ("bpd.L5","svd.L5","random.L5"):
            dev.setdefault(row["root"],{})[row["arm"]]=int(row["rank"]==1)
    assert len(dev)==92 and all(len(v)==3 for v in dev.values())
    spec=dict(schema_version=1,experiment_id="bpd-cl-01-native-readout",independent_unit="canonical generator world; four related finite families",
              alpha=".05",scientific_min_effect=".05",target_effect=".10",measurement_resolution="1/96",sham_quantile=".95",sham_confidence=".95",
              planned_comparisons=2,confirm_units_planned=96,pilot_from_development_only=True,heldout_sealed=True,units_independent=False,
              pilot=[dict(unit_id=k,paired_effect=v["bpd.L5"]-v["svd.L5"],sham_effects=[v["random.L5"]-v["svd.L5"]]) for k,v in sorted(dev.items())])
    source=work/"resolution-input.json"
    write_once(source,canonical_bytes(spec))
    res=subprocess.run([sys.executable,str(files["planner"]),"--pilot",str(source),"--strict"],capture_output=True,text=True)
    assert res.returncode in (0,2),res.stderr
    answer=json.loads(res.stdout)
    write_once(work/"resolution.json",canonical_bytes(answer))
    return answer["decision"]


def code_hashes():
    bpd=HERE.parents[2]
    paths=[*sorted(HERE.glob("*.py")),HERE/"PROTOCOL.md",HERE.parent/"reference.py",HERE.parent/"PROTOCOL.md",
           *sorted(bpd.glob("*.py"))]
    return {p.relative_to(bpd).as_posix():file_hash(p) for p in paths}


def model_files(args):
    files=local_paths(args.workspace.resolve())
    assert file_hash(args.weights)==CHECKPOINT_SHA and file_hash(args.tokenizer)==TOKENIZER_SHA
    assert file_hash(files["snapshot"]/"model.safetensors")==SNAPSHOT_SHA
    blob=subprocess.check_output(["git","-C",str(files["looped"]),"show",LOOPED_REV+":research_gym/inkling_routing_01/checkpoint.py"])
    reader=files["looped"]/"research_gym/inkling_routing_01/checkpoint.py"
    assert blob.replace(b"\r\n",b"\n")==reader.read_bytes().replace(b"\r\n",b"\n")
    return files


def register(args):
    files=model_files(args)
    work=args.work.resolve()
    work.mkdir(exist_ok=True,parents=True)
    splits={s:cohort(s) for s in COUNTS}
    assert reference.check_splits({s:[r["world"] for r in rs] for s,rs in splits.items()})==288
    curriculum_rows=curriculum(splits["fit"])
    tok=Tokenizer.from_file(str(args.tokenizer))
    distribution=metadata.distribution("transformers")
    assert distribution.version=="5.24.0"
    architecture={f:file_hash(distribution.locate_file("transformers/models/inkling2_loop/"+f))
                  for f in ("modeling_inkling2_loop.py","configuration_inkling2_loop.py")}
    numeric=audit_vocab(tok)
    roster_hash={}
    for stage,rows in splits.items():
        content=b"".join(canonical_bytes(r) for r in rows)
        write_once(work/(stage+".jsonl"),content)
        roster_hash[stage]=hash_bytes(content)
        for r in rows:
            assert r["stage"]==stage and r["world_id"]==reference.root_id(r["world"])
            for v in r["variants"]:
                ids=tok.encode(v["prompt"],add_special_tokens=False).ids
                assert tok.decode([ids[-1]],skip_special_tokens=False)==":"
    rule=dict(primary_seed=151,seeds=SEEDS,updates=[0,8,32],families=FAMILIES,target_values=list(range(8)),
              cohorts=roster_hash,native_update_roots=[r["world_id"] for r in curriculum_rows],
              checkpoint=CHECKPOINT_REV,weights_sha256=CHECKPOINT_SHA,snapshot_sha256=SNAPSHOT_SHA,
              snapshot_config_sha256=file_hash(files["snapshot"]/"config.json"),tokenizer_sha256=TOKENIZER_SHA,
              loader_commit=LOOPED_REV,loader_sha256=file_hash(files["looped"]/"research_gym/inkling_routing_01/checkpoint.py"),
              pr_source=BASE,numerical_tokens=numeric,vocabulary_size=tok.get_vocab_size(),
              source=code_hashes(),transformers=distribution.version,architecture=architecture,torch=metadata.version("torch"),
              resolution_decision=resolution(files,work),resolution_source=file_hash(files["historical"]),
              layer=17,visit=29,position="last_prompt",expected_dtype="bfloat16",rank=8,tie_rule="smallest native token ID",
              options={"bpd":[0,8,32],"reconstruction":[0,8,32],"shuffled":[0,8,32],
                       "svd":[.001,.01,.1],"random":[.001,.01,.1],"affine":[.001,.01,.1],
                       "prompt":[.001,.01,.1],"initial":[.001,.01,.1],"frequency":["empirical-smoothed"]},
              legacy_visits=[11,23,35,17,29,41],reserved_bucket=3)
    write_once(work/"registration.json",canonical_bytes(rule))
    print("Frozen",file_hash(work/"registration.json"),roster_hash,rule["resolution_decision"],flush=True)


def common_args(parser):
    for k in ("workspace","work","weights","tokenizer"):
        parser.add_argument("--"+k,type=Path,required=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); common_args(parser); register(parser.parse_args())
