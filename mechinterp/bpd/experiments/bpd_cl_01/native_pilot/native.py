"""Pinned native capture and seed-specific closed-loop masked optimization."""
from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint

from mechinterp.bpd.components import BPDModel
from mechinterp.bpd.config import BPDConfig, CIConfig, NullCalibrationConfig
from mechinterp.bpd.trainer import BPDTrainer
from .adapter import InklingAdapter
from .registration import model_files
from .worlds import canonical_bytes, file_hash, flatten, read_jsonl


class FrozenExperts(torch.nn.Module):
    """Rematerialize the unchanged packed experts when backward needs their output."""
    def __init__(self, experts):
        super().__init__()
        self.experts=experts

    def forward(self, hidden, indices, weights):
        if torch.is_grad_enabled() and (hidden.requires_grad or weights.requires_grad):
            return checkpoint(self.experts,hidden,indices,weights,use_reentrant=False,preserve_rng_state=False)
        return self.experts(hidden,indices,weights)


def configure(seed):
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False


@contextmanager
def load(args):
    from importlib.metadata import version
    assert version("transformers")=="5.24.0"
    files=model_files(args)
    sys.path.insert(0,str(files["looped"]))
    from research_gym.inkling_routing_01 import checkpoint as ck
    with safe_open(args.weights,framework="pt",device="cpu") as weights:
        model, verified_packed=ck.load_model(files["snapshot"],weights,"cuda")
        assert verified_packed>0
        model.eval().requires_grad_(False)
        for layer in model.model.layers:
            layer.mlp.experts=FrozenExperts(layer.mlp.experts)
        yield model,Tokenizer.from_file(str(args.tokenizer))


def query_path(layer):
    return f"model.layers.{layer}.self_attn.q_proj.linear"


@torch.inference_mode()
def capture(args, model, tok, reg, split):
    folder=args.work
    raw=folder/(split+".jsonl")
    assert file_hash(raw)==reg["cohorts"][split]
    data_path=folder/(split+"-states.safetensors")
    stamp=folder/(split+"-capture.json")
    seal=file_hash(folder/"registration.json")
    if stamp.exists():
        receipt=json.loads(stamp.read_bytes())
        assert receipt["registration"]==seal and receipt["sha256"]==file_hash(data_path)
        return load_file(str(data_path))
    rows=flatten(read_jsonl(raw))
    ids=[tok.encode(r["prompt"],add_special_tokens=False).ids for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(ids[i]))
    chunks={k:[] for k in ("initial","h11","q11","h17","q17")}
    full_query={}
    started=time.monotonic()
    for offset in range(0,len(order),8):
        batch=order[offset:offset+8]
        lengths=torch.tensor([len(ids[i]) for i in batch],device="cuda")
        tokens=torch.zeros((len(batch),int(lengths.max())),device="cuda",dtype=torch.long)
        for j,i in enumerate(batch):
            tokens[j,:lengths[j]]=torch.tensor(ids[i],device="cuda")
        mask=torch.arange(tokens.shape[1],device="cuda")[None,:]<lengths[:,None]
        states={k:[] for k in chunks}
        def recorder(key):
            def observe(_module, inputs):
                states[key].append(inputs[0])
            return observe
        hooks=[model.model.layers[6].register_forward_pre_hook(recorder("initial"))]
        for layer in (11,17):
            hooks.append(model.model.layers[layer].register_forward_pre_hook(recorder(f"h{layer}")))
            hooks.append(model.get_submodule(query_path(layer)).register_forward_pre_hook(recorder(f"q{layer}")))
        try:
            model.model(tokens,attention_mask=mask.long(),use_cache=False)
        finally:
            for hook in hooks: hook.remove()
        assert all(len(entries)==3 for entries in states.values())
        idx=torch.arange(len(batch),device="cuda")
        for k,entries in states.items():
            if k=="initial":
                chunks[k].append(entries[0][idx,lengths-1].cpu())
            else:
                chunks[k].append(torch.stack([s[idx,lengths-1].cpu() for s in entries],dim=1))
        if split=="fit":
            for j,i in enumerate(batch):
                if rows[i]["id"]=="0" and rows[i]["world_id"] in reg["native_update_roots"]:
                    full_query["update."+rows[i]["world_id"]]=torch.stack([s[j,:len(ids[i])].cpu() for s in states["q17"]])
    reverse=torch.tensor(order).argsort()
    result={k:torch.cat(rows)[reverse].contiguous() for k,rows in chunks.items()}
    result.update(full_query)
    assert all(torch.isfinite(t).all() for t in result.values())
    if split=="fit": assert len(full_query)==32
    save_file(result,str(data_path))
    stamp.write_bytes(canonical_bytes(dict(stage=split,registration=seal,sha256=file_hash(data_path),dtype=str(result["h17"].dtype),
                         n=len(rows),seconds=time.monotonic()-started,peak_bytes=torch.cuda.max_memory_allocated(),
                         positions="last original token",visits=[11,23,35,17,29,41],initial="entrance to block 6 on the first pass")))
    return result


def slopes(start, now):
    a=torch.linalg.qr(start.double()).Q
    b=torch.linalg.qr(now.double()).Q
    return torch.rad2deg(torch.linalg.svdvals(a.T@b).clamp(0,1).acos()).tolist()


def resume_fields(trainer, site):
    return {"ci":trainer.ci_net.state_dict(),"wrapping":{k:v for k,v in site.state_dict().items() if k not in ("W_target","bias")},
            "optimizer":trainer.optimizer.state_dict(),"pgd":{k:getattr(trainer.pgd,k) for k in ("sources","exp_avg","exp_avg_sq","step_count")},
            "rng":trainer.rng.get_state(),"cuda_rng":torch.cuda.get_rng_state(),"cpu_rng":torch.get_rng_state()}


def restore_fields(trainer, site, saved):
    trainer.ci_net.load_state_dict(saved["ci"])
    outcome=site.load_state_dict(saved["wrapping"],strict=False)
    assert set(outcome.missing_keys)<= {"W_target","bias"} and not outcome.unexpected_keys
    trainer.optimizer.load_state_dict(saved["optimizer"])
    for k,v in saved["pgd"].items(): setattr(trainer.pgd,k,v)
    trainer.rng.set_state(saved["rng"].cpu())
    torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    torch.set_rng_state(saved["cpu_rng"].cpu())


def train_seed(args, model, tok, reg, seed, data):
    configure(seed)
    path=query_path(17)
    original=model.get_submodule(path)
    assert original.weight.dtype==torch.bfloat16
    dest=args.work/f"seed-{seed}"
    dest.mkdir(exist_ok=True)
    stamp=dest/"receipt.json"
    seal=file_hash(args.work/"registration.json")
    if stamp.exists():
        done=json.loads(stamp.read_bytes())
        assert done["registration"]==seal and all(file_hash(dest/f"ck-{s}.safetensors")==d["sha256"] for s,d in done["snapshots"].items())
        return
    fit={r["world_id"]:r for r in read_jsonl(args.work/"fit.jsonl")}
    roots=reg["native_update_roots"]
    ids=[torch.tensor([tok.encode(fit[k]["variants"][0]["prompt"],add_special_tokens=False).ids],device="cuda") for k in roots]
    with torch.no_grad():
        dense=model(ids[0],logits_to_keep=1,use_cache=False).logits.float()
    config=BPDConfig(c_per_module={path:8},n_passes=3,n_steps=32,batch_size=1,seq_len=max(x.size(1) for x in ids),seed=seed,
                     faithfulness_warmup_steps=0,rollout_mode="closed_loop",ci=CIConfig(d_model=32,n_heads=4,n_blocks=1,mlp_hidden=64),
                     null_calibration=NullCalibrationConfig(use_tolerance_weights=False))
    config=replace(config,adversary=replace(config.adversary,inner_steps=1))
    wrapped=BPDModel(model,config.c_per_module,max_passes=3,ablation=config.ablation)
    trainer=BPDTrainer(wrapped,config,InklingAdapter(model).rollout,is_causal_ci=True,device="cuda")
    site=wrapped.wrappers[path]
    start_v=site.V.detach().cpu().clone()
    rec_v=torch.nn.Parameter(site.V.detach().clone())
    rec_u=torch.nn.Parameter(site.U.detach().clone())
    opt=torch.optim.AdamW([rec_v,rec_u],lr=config.main_lr,betas=(.9,.999),weight_decay=0.)
    snapshots={}
    history=[]
    def snapshot(step):
        with torch.no_grad():
            clean=trainer.run_clean_rollout(ids[0],n_passes=3)
            parity=(dense-clean.readouts[2]).abs().max().item()
            assert parity==0
            gates=trainer.ci_net.forward_trajectory(clean,pass_offset=0).lower_leaky[path]
            tensors={k:v.detach().cpu().contiguous() for k,v in dict(V=site.V,U=site.U,recV=rec_v,recU=rec_u).items()}
        ref=dest/f"ck-{step}.safetensors"
        save_file(tensors,str(ref))
        snapshots[str(step)]=dict(sha256=file_hash(ref),parity=parity,gates_by_pass=gates.mean(dim=(0,2,3)).tolist(),
                                  angles_degrees=slopes(start_v,tensors["V"]),reconstruction_angles_degrees=slopes(start_v,tensors["recV"]))
    cache=dest/"resume.pt"
    try:
        if cache.exists():
            state=torch.load(cache,weights_only=True)
            assert state["registration"]==seal and state["seed"]==seed
            restore_fields(trainer,site,state["training"])
            with torch.no_grad(): rec_v.copy_(state["rec_v"]); rec_u.copy_(state["rec_u"])
            opt.load_state_dict(state["rec_optimizer"])
            history,snapshots=state["history"],state["snapshots"]
        else:
            snapshot(0)
        for index in range(len(history),32):
            started=time.monotonic()
            metrics=asdict(trainer.train_step(ids[index],index))
            assert all(math.isfinite(v) for v in metrics.values() if isinstance(v,(float,int)))
            q=data["update."+roots[index]].flatten(0,1).to(device="cuda",dtype=torch.float32)
            with torch.no_grad(): target=q @ original.weight.detach().float().T
            opt.param_groups[0]["lr"]=trainer.optimizer.param_groups[0]["lr"]
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss((q@rec_v)@rec_u,target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([rec_v,rec_u],config.grad_clip_components)
            opt.step()
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            torch.cuda.synchronize()
            history.append(dict(update=index+1,root=roots[index],metrics=metrics,reconstruction_mse=loss.item(),seconds=time.monotonic()-started))
            if index+1 in (8,32): snapshot(index+1)
            updated=dict(registration=seal,seed=seed,training=resume_fields(trainer,site),rec_v=rec_v.detach(),rec_u=rec_u.detach(),
                         rec_optimizer=opt.state_dict(),history=history,snapshots=snapshots)
            tmp=cache.with_suffix(".tmp")
            torch.save(updated,tmp); tmp.replace(cache)
            print(f"seed {seed} native step {index+1}/32, {history[-1]['seconds']:.1f}s",flush=True)
        stamp.write_bytes(canonical_bytes(dict(registration=seal,seed=seed,snapshots=snapshots,history=history,
                           first_block_seconds=sum(h["seconds"] for h in history[:8]),peak_bytes=torch.cuda.max_memory_allocated(),
                           version=str(torch.__version__),gpu=torch.cuda.get_device_name(),cfg=asdict(config))))
    finally:
        model.set_submodule(path,original)
