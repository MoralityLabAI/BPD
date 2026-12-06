"""Run the actual TRN08 Inkling backward gate on the owner's local CUDA.

Explicit local files only. No hosted training, NDIF, or model download.
Invoke under trn08_supervisor with a fresh output path and pinned sibling
LoopedTransformers checkout. A failure receipt is a valid outcome.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,importlib.metadata,json,os,subprocess,sys,time,traceback,types
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
import torch
from .native_backward import qualify,CappedReferenceTape
from .trn08_direct_weights import DirectWeights

LT_PIN="4b9c9fb2d794bab095363721c57690a23fab3d10"
SHARD="65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
DENSE="efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5"
TOKENIZER="7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
SITE="model.layers.17.self_attn.q_proj.linear"
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p,o):
    p=Path(p);tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    for n in range(100):
        try:tmp.replace(p);return
        except PermissionError:
            if n==99:raise
            time.sleep(.05)
def resolve(root,path):
    p=(root/path).resolve()
    if not p.is_relative_to(root):raise ValueError("path escaped pinned checkout")
    return p
def bind_sources(root):
    root=Path(root).resolve()
    def git(*a):return subprocess.check_output(["git","-C",str(root),*a]).strip()
    if git("rev-parse","HEAD").decode()!=LT_PIN:raise ValueError("pinned LoopedTransformers checkout required")
    names=("research_gym/inkling_routing_01/checkpoint.py","experiments/slt_bpd04/native_utility.py","experiments/slt_bpd04/objective.py")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--",*names],check=True)
    for name in names:
        # Canonical git blob compare with Windows CRLF explicitly allowed.
        raw=resolve(root,name).read_bytes();committed=subprocess.check_output(["git","-C",str(root),"show",f"{LT_PIN}:{name}"])
        if raw!=committed and raw.replace(b"\r\n",b"\n")!=committed:raise ValueError("source bytes changed: "+name)
    # BPD has its own regular experiments package. An LT namespace package
    # can lose import resolution even if its path precedes BPD on sys.path.
    # Load only the pinned modules under an isolated package name.
    ns="_lenscat_pinned_slt04"
    pkg=types.ModuleType(ns);pkg.__path__=[str(resolve(root,"experiments/slt_bpd04"))]
    sys.modules[ns]=pkg
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,resolve(root,path))
        if spec is None or spec.loader is None:raise ValueError("unable to load pinned module")
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
        try:spec.loader.exec_module(mod)
        except BaseException:sys.modules.pop(name,None);raise
        return mod
    ck=load("_lenscat_pinned_checkpoint",names[0])
    obj=load(ns+".objective",names[2])
    util=load(ns+".native_utility",names[1])
    return ck,util,{name:sha(resolve(root,name)) for name in names}

def main(a):
    import psutil
    from tokenizers import Tokenizer
    if not torch.cuda.is_available():raise RuntimeError("actual CUDA runtime unavailable")
    if a.package_dir:sys.path.insert(0,str(Path(a.package_dir).resolve()))
    ck,util,locks=bind_sources(a.lt)
    if importlib.metadata.version("transformers")!=ck.TRANSFORMERS_VERSION:raise ValueError("pinned Transformers version required")
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    if torch.cuda.mem_get_info()[0]<a.min_free_gib*1024**3 or psutil.virtual_memory().available<8*1024**3:raise RuntimeError("insufficient starting resources")
    out=a.out;start=time.monotonic();calls=0
    def beat(stage,**kw):
        dump(out/"heartbeat.json",{"stage":stage,"time":time.time(),"cuda_allocated":torch.cuda.memory_allocated(),
            "cuda_reserved":torch.cuda.memory_reserved(),**kw})
    if a.reference_cpu_tape_mib<0 or a.reference_cpu_tape_mib>4096:raise ValueError("reference CPU tape cap must be 0..4096 MiB")
    if a.reference_cpu_tape_mib and psutil.virtual_memory().available<(a.reference_cpu_tape_mib/1024+8)*1024**3:raise ValueError("insufficient host RAM for capped tape plus reserve")
    beat("hashing_native_files")
    for path,want in ((a.shard,SHARD),(a.snapshot/"model.safetensors",DENSE),(a.tokenizer,TOKENIZER)):
        if sha(path)!=want:raise ValueError("native file digest differs: "+path.name)
    # The dense staging snapshot is not the original quantized snapshot.
    # Bind its complete load-relevant metadata to the preflight receipt.
    dense_files={p.name:sha(p) for p in sorted(a.snapshot.glob("*.json")) if p.is_file()}
    tok=Tokenizer.from_file(str(a.tokenizer))
    # A tiny engineering prefix: no use of previously scored task labels,
    # and no assertion that next-token competence follows from the smoke.
    # The pinned tokenizer emits the space before 2 as its own token.
    prefix="1 + ";answer="2"
    ids=tok.encode(prefix,add_special_tokens=False).ids
    joined=tok.encode(prefix+answer,add_special_tokens=False).ids
    if joined[:-1]!=ids or not 1<=len(ids)<=4:raise ValueError("tiny engineering prefix/token boundary invalid")
    row=util.Prefix("native-stage0-engineering",tuple(ids),joined[-1])
    dump(out/"registration.json",{"schema":"lens-cat/native-stage0/v1","source_pin":LT_PIN,"source_hashes":locks,
        "checkpoint_sha256":SHARD,"dense_sha256":DENSE,"tokenizer_sha256":TOKENIZER,"dense_metadata":dense_files,
        "reference_cpu_tape_mib":a.reference_cpu_tape_mib,"site":SITE,"expected_invocations":3,"rank":4,"seed":111,"row":{"ids":ids,"target":row.target},
        "gradient_relative_l2_max":.025,"logit_max_abs":1e-4,"radii":[.005,.02,.08,.32],
        "minimum_secant_signal":.0001,"secant_relative_error_max":.35,
        "scope":"native engineering smoke; no training or scientific claim","torch":torch.__version__,
        "transformers":importlib.metadata.version("transformers")})
    beat("loading_model")
    with DirectWeights(a.shard) as weights:
        model,n=ck.load_model(a.snapshot,weights,"cuda")
        if n!=176:raise ValueError("packed native tensor roster")
        parent=model.model.layers[17].self_attn.q_proj
        adapter=util.bind_dense(model,parent,"linear",rank=4,seed=111)
        experts=[layer.mlp.experts for layer in model.model.layers]
        if len(experts)!=24:raise ValueError("physical expert layer roster")
        def forward(r):
            nonlocal calls
            calls+=1
            beat("native_forward",calls=calls,grad=torch.is_grad_enabled())
            # Bound resident head output to last position, as in TRN08.
            x=torch.tensor([r.token_ids],device="cuda",dtype=torch.long)
            h=model.model(x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
            z=model.logit_softcap(model.lm_head(h[:,-1]).float())[0,:200058]
            beat("native_forward_complete",calls=calls)
            return z
        tape=CappedReferenceTape(a.reference_cpu_tape_mib*1024**2) if a.reference_cpu_tape_mib else None
        result=qualify(forward,adapter,experts,row,reference_tape=tape,on_event=beat)
        result.update(calls=calls,seconds=time.monotonic()-start,source_module=SITE,
            packed_tensors=n,physical_expert_layers=len(experts),
            status="stage0_prompt_qualified" if result["qualified"] else "blocked_stage0",
            scope="one engineering prefix; does not qualify semantic lens, retention, training, or all routing branches")
        dump(out/"stage0.json",result);beat("gate_complete",qualified=result["qualified"])
        if not result["qualified"]:return 2
    beat("cleanup_complete");return 0
def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("lt","shard","snapshot","tokenizer","out"):p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("--package-dir",type=Path);p.add_argument("--min-free-gib",type=float,default=14.)
    p.add_argument("--reference-cpu-tape-mib",type=int,default=0,help="optional exact CPU offload of reference saved tensors; separate new run, max 4096 MiB")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise FileExistsError("fresh output directory required")
    try:return main(a)
    except BaseException as e:
        dump(a.out/"failure.json",{"type":type(e).__name__,"message":str(e),"traceback":traceback.format_exc(),
            "status":"blocked_stage0","native_training_executed":False})
        raise
if __name__=="__main__":raise SystemExit(cli())
