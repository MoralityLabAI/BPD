"""DG-SASS-01-I: pass-conditional learned FFN group routing, development only.

Local, hash-locked tokenized choice tasks. Calibration targets are local
residual contributions, not task labels or learned BPD factor decompositions.
No confirmation cohort is read. All measured decoding includes selection.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VISITS, VOCAB, open_checkpoint, validate, verified_path
from .conditional import (ConditionalDecoder, GROUP, build_policies, exact_gate,
                          logit_metrics, select_top, weight_work)
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .graph_decode import make_packed_only
from .native_decode import timed
from .q4_decode import storage_bytes

ARMS = ("dense", "dense_sham", "all", "certified", "random", "static", "sketch",
        "learned_visit", "learned_physical", "learned_intercept", "shuffled_visit")
LEARNED = ARMS[7:]


@dataclass(frozen=True)
class Task:
    root_id: str
    family_id: str
    prompt: tuple
    choices: tuple
    answer: int
    verification_ref: str


def load_tasks(path, sha, tokenizer_sha, split, limit=512, min_families=8, vocab=VOCAB):
    """Strict one-row-per-root contract. Never opens a confirmation split."""
    if split not in ("calibration", "development"):
        raise ValueError("only exposed calibration/development allowed")
    import re
    if re.fullmatch(r"[0-9a-fA-F]{64}", tokenizer_sha) is None:
        raise ValueError("trusted tokenizer digest required")
    path = verified_path(path, sha)
    rows, roots, prompts, families = [], set(), set(), set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                raise ValueError("blank row")
            x = json.loads(line)
            if x["split"] != split or x["tokenizer_sha256"].lower() != tokenizer_sha.lower():
                raise ValueError("split/tokenizer mismatch")
            root, family, vr = (x[k] for k in ("root_id", "family_id", "verification_ref"))
            if not all(isinstance(v, str) and v.strip() for v in (root, family, vr)):
                raise ValueError("missing task identity/provenance")
            prompt, choices = tuple(x["prompt_ids"]), tuple(x["choice_ids"])
            answer = x["answer_id"]
            if (not 3 <= len(prompt) <= 2048 or not 2 <= len(choices) <= 16
                    or any(type(t) is not int or not 0 <= t < vocab for t in prompt+choices)
                    or len(set(choices)) != len(choices)
                    or type(answer) is not int or answer not in choices):
                raise ValueError("invalid tokenized choice task")
            if root in roots or prompt in prompts:
                raise ValueError("duplicate root or tokenized prompt")
            roots.add(root)
            prompts.add(prompt)
            families.add(family)
            rows.append(Task(root, family, prompt, choices, answer, vr))
            if len(rows) > limit:
                raise ValueError("task limit exceeded; prepare a new frozen manifest")
    if len(families) < min_families:
        raise ValueError("insufficient distinct families for development pilot")
    return rows


def disjoint(calibration, development):
    for key in ("root_id", "family_id", "prompt"):
        if {getattr(x,key) for x in calibration} & {getattr(x,key) for x in development}:
            raise ValueError(f"cross-split overlap: {key}")


def feature(z, coords):
    v = z.float().reshape(-1).index_select(0, coords)
    return torch.cat((v, v.abs()))


def group_gram(down, chunk=128):
    """G_g = W_g^T W_g in FP32, computed once from represented Q4."""
    m, n = down.shape
    if n % GROUP:
        raise ValueError("unaligned FFN")
    gram = torch.zeros((n//GROUP, GROUP, GROUP), device=down.device)
    from .q4_decode import PackedMatrix
    for start in range(0,m,chunk):
        piece = PackedMatrix(down.codes[start:start+chunk], down.scales[start:start+chunk])
        d = piece.dense().reshape(-1,n//GROUP,GROUP).transpose(0,1).contiguous()
        gram += d.transpose(1,2) @ d
    return gram


def contribution_energy(activations, gram):
    a = activations.float().reshape(-1,GROUP,1)
    if a.shape[0] != gram.shape[0]:
        raise ValueError("group energy geometry")
    return (a.transpose(1,2) @ gram @ a).reshape(-1).clamp_min(0.)


def targets(energy):
    """Log relative local contribution norm, centered within each visit."""
    if not torch.isfinite(energy).all():
        raise ValueError("nonfinite contribution")
    norm = energy.sqrt()
    normalized = norm/norm.mean().clamp_min(1e-20)
    y = torch.log1p(normalized)
    return y-y.mean()


@dataclass
class Ridge:
    mean: torch.Tensor
    scale: torch.Tensor
    coef: torch.Tensor
    bias: torch.Tensor

    def scores(self, x, intercept_only=False):
        if intercept_only:
            return self.bias
        return ((x-self.mean)/self.scale) @ self.coef + self.bias


def fit_ridge(x, y, lam, weights=None):
    """Closed-form centered ridge, FP64 solve on CPU, frozen FP32 policy."""
    if (x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]
            or x.shape[0] < 2 or not math.isfinite(lam) or lam <= 0
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError("invalid ridge inputs")
    x, y = x.cpu().double(), y.cpu().double()
    weights = (torch.ones(len(x), dtype=x.dtype) if weights is None else weights.cpu().double())
    if weights.shape != (len(x),) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("invalid calibration weights")
    w = weights/weights.sum()
    mean = (x*w[:,None]).sum(0)
    scale = ((x-mean).square()*w[:,None]).sum(0).sqrt().clamp_min(1e-6)
    z = (x-mean)/scale
    bias = (y*w[:,None]).sum(0)
    # Each family has equal total fitting weight, regardless of root count.
    wz = z*w[:,None]
    coef = torch.linalg.solve(z.T@wz + lam*torch.eye(z.shape[1], dtype=z.dtype),
                              wz.T@(y-bias))
    return Ridge(mean.float(), scale.float(), coef.float(), bias.float())


def to_device(ridge, device):
    return Ridge(*(v.to(device) for v in vars(ridge).values()))


def fit_policies(samples, visits, lam, seed, families=None):
    """samples[visit] = aligned (features, targets), calibration roots only."""
    if len(samples) != len(visits):
        raise ValueError("visit sample mismatch")
    n = samples[0][0].shape[0]
    if any(x.shape[0] != n or y.shape[0] != n for x,y in samples):
        raise ValueError("unaligned root samples")
    # One cross-family permutation shared across all visits. To preserve
    # equal-family weighting exactly, shuffled control matches family means
    # under a bijection of equally weighted families; each root receives the
    # donor family's mean target. No donor comes from the same family.
    if n < 2:
        raise ValueError("need >=2 roots")
    families = list(range(n)) if families is None else list(families)
    if len(families) != n:
        raise ValueError("unaligned families")
    members = {}
    for i,family in enumerate(families):
        members.setdefault(family,[]).append(i)
    if len(members) < 2:
        raise ValueError("need >=2 families")
    names = list(members)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(names), generator=g).tolist()
    donors = {names[i]: names[j] for i,j in zip(order,order[1:]+order[:1])}
    weights = torch.tensor([1./len(members[f]) for f in families],dtype=torch.float64)
    visit_fit = {i:fit_ridge(x,y,lam,weights) for i,(x,y) in enumerate(samples)}
    shuffled = {}
    for i,(x,y) in enumerate(samples):
        means = {f:y[ix].mean(0) for f,ix in members.items()}
        donor_y = torch.stack([means[donors[f]] for f in families])
        shuffled[i] = fit_ridge(x,donor_y,lam,weights)
    physical = {}
    for b in sorted(set(visits)):
        rows = [samples[i] for i,p in enumerate(visits) if p == b]
        physical[b] = fit_ridge(torch.cat([x for x,_ in rows]),torch.cat([y for _,y in rows]),lam,
                                weights.repeat(len(rows)))
    return {"learned_visit":visit_fit,"learned_physical":physical,"shuffled_visit":shuffled}, donors


class CalibrationDecoder(FusedDecoder):
    def __init__(self, weights, groups, structural, grams, **kwargs):
        super().__init__(weights, groups, **kwargs)
        self.structural, self.grams, self.samples = structural, grams, None

    def project_ffn(self,z,physical):
        if self.samples is None:
            return super().project_ffn(z,physical)
        idx = len(self.samples)
        if z.numel() != self.width or idx >= len(self.visits) or self.visits[idx] != physical:
            raise ValueError("calibration visit order mismatch")
        act = self.project_swiglu(z,physical)
        x = feature(z,self.structural[physical].coords)
        y = targets(contribution_energy(act,self.grams[physical]))
        self.samples.append((x.cpu(),y.cpu()))
        return self.lin(act,self.w[f"blocks.{physical}.down.weight"])


class LearnedDecoder(ConditionalDecoder):
    def __init__(self, weights, groups, structural, fitted, *, selector, **kwargs):
        super().__init__(weights,groups,structural,policy="sketch",**kwargs)
        self.fitted,self.selector = fitted,selector

    def choose_ids(self,z,physical,count):
        visit = self.cursor % len(self.visits)
        if self.visits[visit] != physical:
            raise ValueError("learned selector visit order mismatch")
        if self.selector == "learned_intercept":
            return select_top(self.fitted["learned_visit"][visit].bias,count)
        x = feature(z,self.policies[physical].coords)
        if self.selector == "learned_physical":
            scores = self.fitted[self.selector][physical].scores(x)
        else:
            scores = self.fitted[self.selector][visit].scores(x)
        return select_top(scores,count)


@dataclass
class PreparedPrefix:
    prompt: tuple
    visits: tuple
    n: int
    last_token: torch.Tensor
    cache: list


def prepare_prefix(model,task,device):
    tokens = torch.tensor([task.prompt],device=device,dtype=torch.long)
    n = tokens.shape[1]-1
    cache = model.cache(1,n+1)
    model.forward(tokens[:,:n],cache=cache)
    return PreparedPrefix(task.prompt,tuple(model.visits),n,tokens[:,n:],cache)


def decision(model,task,device,*,measure=False,capture=False,replay=None,prepared=None):
    # Every arm leaves positions < n unchanged and overwrites its own logical
    # visit's slot n before reading it. Reuse exactly the same dense prefix.
    # This is a one-token choice benchmark, not multi-token sparse generation.
    prefix = prepare_prefix(model,task,device) if prepared is None else prepared
    if prefix.prompt != task.prompt or prefix.visits != tuple(model.visits):
        raise ValueError("prepared prefix identity mismatch")
    n,cache = prefix.n,prefix.cache
    if isinstance(model,ConditionalDecoder):
        model.trace = [] if capture else None
        model.replay,model.cursor = replay,0
    if isinstance(model,CalibrationDecoder):
        model.samples = []
    try:
        call = lambda:model.forward(prefix.last_token,start=n,cache=cache)
        if measure:
            logits,gu,hu = timed(call)
        else:
            logits,gu,hu = call(),None,None
        trace = getattr(model,"trace",None)
        samples = getattr(model,"samples",None)
        if replay is not None and model.cursor != len(replay):
            raise ValueError("incomplete replay")
        if isinstance(model,ConditionalDecoder) and model.cursor != len(model.visits):
            raise ValueError("incomplete logical visits")
        return logits.cpu(),trace,samples,gu,hu
    finally:
        if isinstance(model,ConditionalDecoder):
            model.trace,model.replay,model.cursor = None,None,0
        if isinstance(model,CalibrationDecoder):
            model.samples = None


def score(logits,task):
    v = logits.float().reshape(-1)
    if not torch.isfinite(v).all():
        raise ValueError("nonfinite task logits")
    choices = v[list(task.choices)]
    index = task.choices.index(task.answer)
    predicted = task.choices[int(choices.argmax())]
    return {"correct":predicted==task.answer,"predicted_id":predicted,
            "choice_nll":float(-F.log_softmax(choices,dim=0)[index]),
            "full_vocab_nll":float(-F.log_softmax(v,dim=0)[task.answer])}


def family_summary(rows):
    """All roots retained; family means are the independent reporting units."""
    by = {}
    for row in rows:
        by.setdefault(row["family_id"],[]).append(row)
    if not by:
        return None
    result = []
    for family,group in sorted(by.items()):
        row = {"family_id":family,"n_roots":len(group)}
        for key in ("correct","choice_nll","full_vocab_nll","accuracy_delta","choice_nll_delta",
                    "gpu_us","host_us"):
            row[key] = sum(float(x[key]) for x in group)/len(group)
        result.append(row)
    return {"n_families":len(result),"n_roots":len(rows),"families":result,
            **{key:sum(x[key] for x in result)/len(result) for key in (
                "correct","choice_nll","full_vocab_nll","accuracy_delta","choice_nll_delta","gpu_us","host_us")}}


def paired_summary(candidate, baseline):
    """Descriptive family-weighted paired contrasts, complete common roots."""
    c = {r["root_id"]:r for r in candidate}
    b = {r["root_id"]:r for r in baseline}
    if not c or set(c)!=set(b) or len(c)!=len(candidate) or len(b)!=len(baseline):
        return None
    by = {}
    for root in sorted(c):
        a,z = c[root],b[root]
        if a["family_id"]!=z["family_id"]:
            raise ValueError("root family identity mismatch")
        row = {"accuracy_delta":float(a["correct"])-float(z["correct"]),
               "choice_nll_delta":a["choice_nll"]-z["choice_nll"],
               "host_latency_reduction":(z["host_us"]-a["host_us"])/max(z["host_us"],a["host_us"]),
               "gpu_latency_reduction":(z["gpu_us"]-a["gpu_us"])/max(z["gpu_us"],a["gpu_us"])}
        by.setdefault(a["family_id"],[]).append(row)
    family = [{"family_id":f,"n_roots":len(g),
               **{k:sum(x[k] for x in g)/len(g) for k in g[0]}}
              for f,g in sorted(by.items())]
    keys = ("accuracy_delta","choice_nll_delta","host_latency_reduction","gpu_latency_reduction")
    return {"n_families":len(family),"n_roots":len(c),"families":family,
            **{k:sum(x[k] for x in family)/len(family) for k in keys}}


def descriptive_frontier(summary):
    """Pareto set over accuracy, choice NLL and synchronized host latency."""
    valid = {k:v for k,v in summary.items() if v is not None and k!="dense_sham/1"}
    def obj(v):
        return (-v["correct"],v["choice_nll"],v["host_us"])
    out = []
    for name,v in valid.items():
        a = obj(v)
        if not any(other!=name and all(x<=y for x,y in zip(obj(w),a))
                   and any(x<y for x,y in zip(obj(w),a)) for other,w in valid.items()):
            out.append(name)
    return sorted(out)


def save_policy(path, fitted, structural, visits, meta):
    from safetensors.torch import save
    data = {}
    for name,fits in fitted.items():
        for index,ridge in fits.items():
            for field,value in vars(ridge).items():
                data[f"{name}.{index}.{field}"] = value.cpu().contiguous()
    for block,p in structural.items():
        data[f"coords.{block}"] = p.coords.cpu().contiguous()
    blob = save(data,metadata={**meta,"visits":json.dumps(list(visits))})
    with path.open("xb") as f:
        f.write(blob)
    return hashlib.sha256(blob).hexdigest(),len(blob)


@torch.inference_mode()
def run(args):
    import triton
    from .q4_kernel import launch,launch_swiglu
    from .q4_prefill_kernel import launch as gemm
    from .sparse_ffn_kernel import launch as active
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(12,0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    calibration=load_tasks(args.calibration,args.calibration_sha,args.tokenizer_sha,
                           "calibration",args.max_roots)
    start=time.monotonic()
    with open_checkpoint(args.checkpoint,args.sha256) as reader:
        validate(reader)
        weights=make_packed_only(reader,"cuda")
    before=storage_bytes(weights)
    groups=regroup(weights,VISITS)
    if unique_storage_bytes(weights,groups)!=before:
        raise ValueError("changed packed storage")
    structural=build_policies(weights,VISITS,args.seed,args.sketch_width,args.representatives)
    kwargs=dict(arm="swiglu",kernel=launch,swiglu_kernel=launch_swiglu,
                rows=args.rows,tile=args.tile,warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm,prefill_tile=(32,64,32,4),prefill_precision="tf32x3")
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in sorted(set(VISITS))}
    teacher=CalibrationDecoder(weights,groups,structural,grams,**kwargs)
    xrows=[[] for _ in VISITS]
    yrows=[[] for _ in VISITS]
    for task in calibration:
        _,_,samples,_,_=decision(teacher,task,"cuda")
        if len(samples)!=len(VISITS):
            raise ValueError("missing calibration trace")
        for i,(x,y) in enumerate(samples):
            xrows[i].append(x)
            yrows[i].append(y)
    samples=[(torch.stack(x),torch.stack(y)) for x,y in zip(xrows,yrows)]
    del teacher,grams,xrows,yrows
    fitted,donors=fit_policies(samples,VISITS,args.ridge,args.seed,
                            [t.family_id for t in calibration])
    del samples
    policy_sha,policy_file_bytes=save_policy(args.policy_out,fitted,structural,VISITS,{
        "checkpoint_sha256":args.sha256.lower(),"calibration_sha256":args.calibration_sha.lower(),
        "tokenizer_sha256":args.tokenizer_sha.lower(),"source_sha256":digest(__file__),
        "ridge":str(args.ridge),"seed":str(args.seed),"sketch_width":str(args.sketch_width),
        "representatives":str(args.representatives),"evidence":"calibration_only_development"})
    fitted={kind:{i:to_device(r,"cuda") for i,r in fits.items()} for kind,fits in fitted.items()}
    torch.cuda.synchronize()
    setup_seconds=time.monotonic()-start
    # Open development only AFTER the fit and serialized policy are frozen.
    development=load_tasks(args.development,args.development_sha,args.tokenizer_sha,
                           "development",args.max_roots)
    disjoint(calibration,development)
    base=FusedDecoder(weights,groups,**kwargs)
    def make(arm,fraction,mode):
        if arm in ("dense","dense_sham"):
            return base
        shared=dict(fraction=fraction,mode=mode,active_kernel=active,**kwargs)
        if arm in LEARNED:
            return LearnedDecoder(weights,groups,structural,fitted,selector=arm,**shared)
        return ConditionalDecoder(weights,groups,structural,policy=arm,**shared)
    jobs=[("dense",1.),("dense_sham",1.),("all",1.),("certified",1.)]
    jobs += [(a,f) for a in ARMS[4:] for f in args.fractions]
    rows,failed=[],[]
    for task in development:
        prepared=prepare_prefix(base,task,"cuda")
        dense,_,_,_,_=decision(base,task,"cuda",prepared=prepared)
        dense_score=score(dense,task)
        order=jobs.copy()
        # Seed from stable root identity, never from its answer.
        seed=int.from_bytes(hashlib.sha256(task.root_id.encode()).digest()[:8],"little")^args.seed
        random.Random(seed).shuffle(order)
        for arm,fraction in order:
            try:
                model=make(arm,fraction,"compact")
                live,masks,_,_,_=decision(model,task,"cuda",capture=True,prepared=prepared)
                same_mask=None
                if arm not in ("dense","dense_sham"):
                    shadow=make(arm,fraction,"masked_dense")
                    ref,_,_,_,_=decision(shadow,task,"cuda",replay=masks,prepared=prepared)
                    same_mask=exact_gate(live,ref)
                if arm in ("dense","dense_sham","all","certified"):
                    exact_gate(live,dense)
                quality=score(live,task)
                drift=logit_metrics(live,dense)
                times=[]
                # Includes selector work, excluding prefill and scoring.
                for _ in range(args.repeats):
                    out,_,_,gu,hu=decision(model,task,"cuda",measure=True,prepared=prepared)
                    exact_gate(out,live)
                    times.append((gu,hu))
                work=weight_work(VISITS,weights,structural,
                                 arm if arm in ("all","certified") else "all" if arm.startswith("dense") else "sketch",
                                 fraction)
                rows.append({"root_id":task.root_id,"family_id":task.family_id,
                    "arm":arm,"fraction":fraction,"prompt_tokens":len(task.prompt),
                    "answer_id":task.answer,"verification_ref":task.verification_ref,
                    **quality,"dense_correct":dense_score["correct"],
                    "accuracy_delta":int(quality["correct"])-int(dense_score["correct"]),
                    "choice_nll_delta":quality["choice_nll"]-dense_score["choice_nll"],
                    "same_mask":same_mask,"dense_drift":drift,"work":work,
                    "active_masks":None if masks is None else [{"physical":b,"groups":ids.cpu().tolist()} for b,ids in masks],
                    "gpu_us":summarize([x[0] for x in times])["median_us"],
                    "host_us":summarize([x[1] for x in times])["median_us"],
                    "raw_timing_us":times})
            except Exception as exc:
                failed.append({"root_id":task.root_id,"family_id":task.family_id,
                               "arm":arm,"fraction":fraction,"error":repr(exc)})
        del prepared
    summary,complete={},{}
    for arm,frac in jobs:
        key=f"{arm}/{frac:g}"
        group=[r for r in rows if r["arm"]==arm and r["fraction"]==frac]
        # Never score a survivor-only aggregate after missing/failing roots.
        summary[key]=family_summary(group) if len(group)==len(development) else None
        if summary[key] is not None:
            complete[key]=group
    contrasts={}
    for key,group in complete.items():
        if key!="dense/1" and "dense/1" in complete:
            contrasts[f"{key} vs dense/1"]=paired_summary(group,complete["dense/1"])
        if key.startswith("learned_visit/"):
            fraction=key.split("/",1)[1]
            for arm in ("random","static","sketch","learned_physical","learned_intercept","shuffled_visit"):
                control=f"{arm}/{fraction}"
                if control in complete:
                    contrasts[f"{key} vs {control}"]=paired_summary(group,complete[control])
    controls_complete=all(key in complete for key in ("dense/1","dense_sham/1","all/1","certified/1"))
    return {"experiment":"DG-SASS-01-I","evidence":"exposed_development_only" if controls_complete else "failed_or_blocked",
            "controls_complete":controls_complete,
            "checkpoint_sha256":args.sha256.lower(),"tokenizer_sha256":args.tokenizer_sha.lower(),
            "calibration_sha256":args.calibration_sha.lower(),"development_sha256":args.development_sha.lower(),
            "policy_sha256":policy_sha,"policy_file_bytes":policy_file_bytes,
            "source_sha256":digest(__file__),
            "dependency_sha256":{name:digest(Path(__file__).with_name(name)) for name in
                ("conditional.py","sparse_ffn_kernel.py","q4_kernel.py","q4_prefill_kernel.py",
                 "fusion.py","native_decode.py","q4_decode.py","graph_decode.py","checkpoint.py","q4_projection.py")},
            "gpu":torch.cuda.get_device_name(0),
            "torch":torch.__version__,"triton":triton.__version__,"cuda":torch.version.cuda,
            "visits":list(VISITS),"packed_weight_bytes":before,"setup_seconds":setup_seconds,
            "calibration_roots":len(calibration),"calibration_families":len({t.family_id for t in calibration}),
            "development_roots":len(development),"development_families":len({t.family_id for t in development}),
            "calibration_root_order":[t.root_id for t in calibration],"shuffled_family_donors":donors,
            "task_labels_externally_supplied":True,"learned_bpd_factorization":False,
            "jobs":[{"arm":a,"fraction":f} for a,f in jobs],"rows":rows,"failures":failed,"summary":summary,
            "paired_family_contrasts":contrasts,"descriptive_frontier":descriptive_frontier(summary) if controls_complete else [],
            "confirmation_authorized":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--calibration-sha",required=True)
    p.add_argument("--development",type=Path,required=True)
    p.add_argument("--development-sha",required=True)
    p.add_argument("--tokenizer-sha",required=True)
    p.add_argument("--policy-out",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fractions",nargs="+",type=float,default=[.5,.75,.875])
    p.add_argument("--ridge",type=float,default=.1)
    p.add_argument("--seed",type=int,default=1701)
    p.add_argument("--sketch-width",type=int,default=32)
    p.add_argument("--representatives",type=int,default=2)
    p.add_argument("--max-roots",type=int,default=512)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--rows",type=int,choices=[1,2,4,8],default=4)
    p.add_argument("--tile",type=int,choices=[128,256,512],default=256)
    p.add_argument("--warps",type=int,choices=[4,8],default=4)
    p.add_argument("--tiled-prefill",action="store_true")
    a=p.parse_args()
    if (a.out.exists() or a.policy_out.exists() or a.out.resolve()==a.policy_out.resolve()
            or a.calibration.resolve()==a.development.resolve()
            or not 8<=a.max_roots<=2048 or a.repeats<3 or not 1<=a.sketch_width<=2048
            or not 1<=a.representatives<=GROUP or not math.isfinite(a.ridge) or a.ridge<=0
            or any(not 0<f<1 for f in a.fractions) or len(set(a.fractions))!=len(a.fractions)):
        p.error("invalid bounded workload or existing output")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-I","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["failures"] or result["evidence"]=="failed_or_blocked":
        raise SystemExit(2)


if __name__=="__main__":
    main()
