"""Measure the frozen query factors in host RAM on exact last-token SQUID captures."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

base=Path(__file__).resolve().parents[1]
old=Path(sys.argv[1]).resolve()
sq=base/"work/squid-nvfp4"
pilot=base/"work/native-pilot"
out=base/"outputs/native"
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(old/"outputs/SQUID/tools"))
import lens_trace as trace

def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]
def dump(p,data):
    p.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in data),encoding="utf-8")

roots=read(sq/"run.json")["roots"]
weights=Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors")
native_hash=sha(weights)
assert native_hash==read(sq/"run.json")["model_sha256_prior"]
assert read(sq/"runtime.json")["exit_code"]==0 and sha(sq/"activations.lens")==read(sq/"runtime.json")["trace_sha256"]
torch.set_num_threads(4)
seeds=(215,216,217,218)
params={}
fit_hashes={}
with safe_open(weights,framework="pt",device="cpu") as sf:
    for layer in (11,12,17):
        ff=old/"work"/("native-gpu-layer12" if layer==12 else "native-gpu-fit")/"fit.safetensors"
        meta=read(ff.with_suffix(".json"))
        assert meta["identity"]["checkpoint_sha256"]==native_hash and sha(ff)==meta["fit_sha256"]
        fit_hashes[str(layer)]=sha(ff)
        ffvalues=load_file(ff,device="cpu")
        stem=f"model.layers.{layer}.self_attn.q_proj.linear."
        v,u=(ffvalues[stem+k].float() for k in ("V","U"))
        w=sf.get_tensor(f"model.llm.layers.{layer}.attn.wq_du.weight").float()
        assert tuple(w.shape)==(3072,2304) and tuple(v.shape)==(2304,8) and tuple(u.shape)==(8,3072)
        basis,upper=torch.linalg.qr(v)
        random_planes=[]
        for seed in seeds:
            gen=torch.Generator(device="cpu").manual_seed(seed+100*layer)
            q,_=torch.linalg.qr(torch.randn((2304,8),generator=gen))
            random_planes.append(q)
        params[layer]=w,v,u,basis,upper,random_planes

data=[]
with (sq/"activations.lens").open("rb") as stream:
    assert stream.read(8)==trace.MAGIC
    for i,root in enumerate(roots):
        with np.load(pilot/f"vectors_{root}.npz") as source:
            ids=source["input_ids"].tolist()
        receipt=trace.read_record(stream,ids)
        assert receipt["sequence"]==i+1
        end=stream.tell()
        stream.seek(receipt["payload_offset"])
        for visit in trace.VISITS:
            layer=6+(visit-6)%12
            pass_n=1+(visit-6)//12
            residual=np.frombuffer(stream.read(2304*4),"<f4")
            x=torch.from_numpy(np.frombuffer(stream.read(2304*2),"<f2").astype("float32"))
            w,v,u,learned,upper,random_planes=params[layer]
            native=x@w.T
            arms={}
            for name,plane in [("learned",learned)]+[(f"random_{s}",q) for s,q in zip(seeds,random_planes)]:
                projected=(x@plane)@plane.T
                norm=projected.norm()
                assert norm>0
                edit=-projected/norm
                predicted=((x@plane)@upper)@u
                q_delta=(x+edit)@w.T-native
                arms[name]=dict(source_l2=float(edit.norm()),relative_query_error=float((predicted-native).norm()/native.norm()),
                    input_energy_fraction=float((norm/x.norm())**2),native_query_delta_l2=float(q_delta.norm()))
            data.append(dict(root=root,visit=visit,physical_layer=layer,core_pass=pass_n,
                final_native_token_id=receipt["token"],native_final_logprob=receipt["logprob"],
                native_query_l2=float(native.norm()),query_input_l2=float(x.norm()),residual_l2=float(np.linalg.norm(residual)),
                payload_sha256=receipt["payload_sha256"],arms=arms))
        stream.seek(end)
    assert stream.read(1)==b""
assert len(data)==8*9
dump(out/"ram-mirror.jsonl",data)
raw=rows(pilot/"records.jsonl")
assert len(raw)==96 and not read(pilot/"failures.json")
keyed={(r["root_id"],r["reader_pass"],r["arm"]):r for r in raw}
paired=[]
for root in roots:
    with np.load(pilot/f"vectors_{root}.npz") as bank:
        for p in (2,3):
            def get(arm):
                return keyed[root,p,arm]
            zero,sham,rescue=get("zero_2027"),get("l2_sham"),get("reader_rescue")
            def downstream(lane):
                msg=bank["pass3_message"]
                return np.linalg.norm(msg[lane]-msg[0],axis=-1).tolist()
            paired.append(dict(root=root,reader_pass=p,source_target_l2=zero["raw_l2_delta"],source_sham_l2=sham["raw_l2_delta"],
                q_beta_delta_target=zero["beta3_delta_qkvm"][0],q_beta_delta_sham=sham["beta3_delta_qkvm"][0],
                final_logprob_target=zero["reference_logprob_delta"],final_logprob_sham=sham["reference_logprob_delta"],
                final_top1_flip_target=zero["top1_flip"],final_top1_flip_sham=sham["top1_flip"],
                final_rescue_logprob_delta=rescue["reference_logprob_delta"],
                later_pass3_message_l2_qkvm_target=downstream(zero["lane"]) if p==2 else None,
                later_pass3_message_l2_qkvm_sham=downstream(sham["lane"]) if p==2 else None))
dump(out/"paired-edges.jsonl",paired)
stats={}
for p in (2,3):
    group=[r for r in paired if r["reader_pass"]==p]
    stats[p]={k:float(np.mean([abs(r[k]) for r in group])) for k in ("q_beta_delta_target","q_beta_delta_sham",
        "source_target_l2","source_sham_l2","final_logprob_target","final_logprob_sham","final_rescue_logprob_delta")}
    stats[p]["target_top1_flips"]=sum(r["final_top1_flip_target"] for r in group)
    stats[p]["sham_top1_flips"]=sum(r["final_top1_flip_sham"] for r in group)
    if p==2:
        for a in ("target","sham"):
            stats[p]["mean_later_pass3_message_l2_qkvm_"+a]=np.mean([r["later_pass3_message_l2_qkvm_"+a] for r in group],axis=0).tolist()
mirror={}
for pp in (1,2,3):
    group=[r for r in data if r["core_pass"]==pp]
    mirror[pp]={}
    for k in ("input_energy_fraction","native_query_delta_l2","relative_query_error"):
        mirror[pp][k]={arm:float(np.mean([r["arms"][arm][k] for r in group])) for arm in group[0]["arms"]}
with (sq/"device.csv").open() as f:
    telemetry=list(csv.DictReader(f))
peak=max(int(line["memory_used_MiB"]) for line in telemetry)
assert all(abs(value["source_l2"]-1)<2e-6 for row in data for value in row["arms"].values())
summary=dict(scope="eight development prompts, repeated visits and arms within prompt",device=read(pilot/"runtime.json"),
    physical_peak_device_memory_MiB=peak,physical_device_capacity_MiB=int(telemetry[0]["memory_total_MiB"]),
    native_packed_shard_sha256=native_hash,fit_sha256=fit_hashes,squid=read(sq/"runtime.json"),
    mirrored_visits=list(trace.VISITS),mirror_backend="CPU RAM, float32 reference projection of the checkpoint's BF16 query matrix; SQUID inputs are float16",
    rank=8,random_seeds=list(seeds),unit_source_dose=1,reader_means_absolute=stats,mirror_means=mirror,
    calibrated_claim="descriptive development result; no independent confirmatory population or causal accuracy endpoint")
write(out/"summary.json",summary)
for src,dest in ((pilot/"records.jsonl","reader-all-arms.jsonl"),(pilot/"plan.json","reader-plan.json"),
    (pilot/"failures.json","reader-failures.json"),(sq/"device.csv","device.csv"),(sq/"run.json","squid-run.json"),
    (sq/"process.log","squid.log"),(sq/"activations.lens","activations.lens"),(base/"work/squid-resident/process.log","embedding-preflight.log")):
    shutil.copyfile(src,out/dest)
for f in pilot.glob("vectors_*.npz"):
    shutil.copyfile(f,out/f.name)
print(json.dumps({"peak_MiB":peak,"reader":stats,"mirror_pass3":mirror[3]},indent=2))
