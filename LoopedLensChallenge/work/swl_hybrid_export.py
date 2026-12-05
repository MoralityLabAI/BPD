"""Freeze an unsupervised SWL query-coordinate bridge and replay the cached coda."""
import hashlib
import json
from pathlib import Path
import struct
import time
import numpy as np
import torch
from safetensors.torch import load_file

root=Path(__file__).resolve().parents[1]
old=root.parents[1]/"2026-12-04/deadline-saturday-dec-5-7-59"
out=root/"outputs/swl-hybrid"
out.mkdir(parents=True,exist_ok=True)
train=root/"outputs/swl01/local/capture-train-calibration.npz"
capture=root/"work/bpd-hybrid/captures.npz"
shard=Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors")
factor=old/"work/native-optimizer-fit/fit.safetensors"
visits=(17,29,41)
component=3

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def write(name,data):
    path=out/name
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)

def native(key):
    with shard.open("rb") as stream:
        length=struct.unpack("<Q",stream.read(8))[0]
        tensor=json.loads(stream.read(length))[key]
    assert tensor["dtype"]=="BF16"
    data=np.memmap(shard,dtype="<u2",mode="c",offset=8+length+tensor["data_offsets"][0],
                   shape=tuple(tensor["shape"]))
    return torch.from_numpy(data).view(torch.bfloat16)

@torch.inference_mode()
def main():
    started=time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    pre=json.loads((root/"work/bpd-readout/preflight.json").read_bytes())
    assert (shard.stat().st_size,shard.stat().st_mtime_ns)==(pre["native_bytes"],pre["native_mtime_ns"])
    factor_hash=sha(factor)
    assert factor_hash=="c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3"
    tensors=load_file(factor)
    stem="model.layers.17.self_attn.q_proj.linear."
    v=tensors[stem+"V"][:,component].double()
    u=tensors[stem+"U"][component].double()
    anchor=native("model.llm.layers.17.attn.wq_du.weight").double().T@u
    unit=anchor/anchor.norm()
    bridges=[]
    with np.load(train,allow_pickle=False) as bank:
        keep=bank["split"]=="train"
        assert keep.sum()==48 and tuple(bank["query_visits"])==visits
        train_ids=bank["ids"][keep].tolist()
        assert len(set(train_ids))==48 and all("/train/" in i for i in train_ids)
        for j,visit in enumerate(visits):
            x=torch.from_numpy(bank["activations"][keep,list(bank["visits"]).index(visit)]).double()
            y=torch.from_numpy(bank["query_input"][keep,j]).double()@v
            mean=x.mean(0)
            xc=x-mean
            gram=xc@xc.T
            ridge=gram.diag().mean()*0.01
            beta=xc.T@torch.linalg.solve(gram+ridge*torch.eye(48,dtype=torch.float64),y-y.mean())
            predicted=xc@beta
            natural=(xc@unit).square().mean().sqrt()
            gain=natural/predicted.square().mean().sqrt()
            assert torch.isfinite(beta).all() and torch.isfinite(gain)
            bridges.append((mean.float(),beta.float(),gain.float()))
    packed=torch.stack([torch.cat((m,b,g[None])) for m,b,g in bridges]).numpy().tobytes()
    freeze=dict(component_index_zero_based=component,visits=visits,training_rows=48,training_root_count=12,
      formula="Per-visit centered dual ridge predicts centered q_input @ V[:,3]. Ridge=0.01*mean(diagonal Gram). The alternative is x + ((x-mean)@beta)*gain*unit(Wq.T@U[3]); gain makes training edit RMS equal to training RMS centered x along the unit adjoint. Float32 alternative, BF16 native norm input and head. Float32 softmax over 200058 then 50:50 probabilities with cached coda.",
      training_capture_sha256=sha(train),train_ids=train_ids,bridge_float32_sha256=hashlib.sha256(packed).hexdigest(),
      adjoint_float32_sha256=hashlib.sha256(unit.float().numpy().tobytes()).hexdigest(),
      factor_sha256=factor_hash,model_sha256=pre["native_sha256"],source_sha256=sha(Path(__file__)),
      label_use=False,prompt_use=False,cross_visit=False)
    write("freeze.json",freeze)
    print("Frozen; scoring",flush=True)
    with np.load(capture,allow_pickle=False) as data:
        ids,full,reference=data["ids"],data["visits"],data["reference_ids"]
        states=torch.from_numpy(data["states"]).cuda()
        coda=torch.from_numpy(data["coda_logits"])
        if coda.dtype==torch.uint16:
            coda=coda.view(torch.bfloat16)
        coda=coda.cuda()
        assert tuple(data["blend_visits"])==visits and states.shape==(72,3,2304)
    head=native("model.llm.unembed.weight").cuda()
    norm=native("model.llm.norm.weight").float().cuda()
    unit=unit.float().cuda()
    modified=[int(np.flatnonzero(full==visit)[0]) for visit in visits]
    hybrid=reference.copy()
    norms=[]
    for j,slot in enumerate(modified):
        x=states[:,j]
        m,b,g=[a.cuda() for a in bridges[j]]
        d=((x-m)@b)*g
        alt=(x+d[:,None]*unit).bfloat16().float()
        normalized=(norm*alt*torch.rsqrt(alt.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
        bpd=torch.nn.functional.linear(normalized,head).float()[:,:200058]
        original=coda[:,j].float()
        assert torch.isfinite(bpd).all() and torch.isfinite(original).all()
        p=(bpd.softmax(-1)+original.softmax(-1))*0.5
        hybrid[:,slot]=p.topk(10).indices.cpu().numpy()
        norms.append({"visit":visits[j],"mean_edit_l2":float(d.abs().mean()),"changed_rows":int(np.any(hybrid[:,slot]!=reference[:,slot],axis=1).sum())})
    unmodified=[i for i in range(len(full)) if i not in modified]
    assert np.array_equal(hybrid[:,unmodified],reference[:,unmodified])
    assert np.all(np.diff(np.sort(hybrid,axis=-1),axis=-1)>0) and hybrid.shape==(72,10,10)
    target=out/"hybrid-ids.npz"
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,ids=ids,visits=full,reference=reference,hybrid=hybrid)
    target.with_suffix(".tmp").replace(target)
    write("receipt.json",dict(freeze,freeze_sha256=sha(out/"freeze.json"),cached_coda_sha256=sha(capture),
          result_sha256=sha(target),finite_score_pairs=216,edit_receipts=norms,
          unchanged_readouts=72*len(unmodified),device=torch.cuda.get_device_name(),
          gpu_peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-started))
    print("Exported",target,norms,flush=True)

if __name__=="__main__":
    main()
