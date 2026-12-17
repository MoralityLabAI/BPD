"""Bounded, source-locked local Inkling lens fit/evaluation handoff.

Caller supplies the actual already-loaded native norm/unembedding module and
checkpoint identity. No weight downloads, model substitution or remote calls.
The caller must independently attest full checkpoint and capture provenance.
"""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .transport import ident,require_sha,sha,dump
from .response_controls import audited_bank
from .loop_lens import ARMS,SharedLens,fit_maps,fit_arm

SCHEMA="bpd-sae/native-loop-lens-clean/v1"
def source_lock():
    p=Path(__file__).parent
    return {name:sha(p/name) for name in ("loop_lens_native.py","loop_lens.py","transport.py","transport_native.py","response_controls.py","readout.py")}

def head_digest(head):
    """Hash native head tensor bytes in bounded CPU chunks."""
    h=hashlib.sha256()
    for name,tensor in sorted(head.state_dict().items()):
        if not torch.is_tensor(tensor) or tensor.layout!=torch.strided:raise ValueError("unsupported native head tensor")
        h.update(json.dumps([name,str(tensor.dtype),list(tensor.shape)],separators=(",",":")).encode())
        x=tensor.detach().reshape(-1)
        for j in range(0,x.numel(),262144):
            h.update(x[j:j+262144].contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def validate_rows(rows,split):
    if not rows or len({r["case_id"] for r in rows})!=len(rows) or {r["split"] for r in rows}!={split}:raise ValueError("invalid complete case roster")
    for r in rows:
        if not r["root_id"] or type(r["read_position"])is not int or r["read_position"]<0:raise ValueError("missing root/read position")
        for k in ("prompt_sha256","token_ids_sha256"):require_sha(r[k])

def check_arrays(a,m):
    h,ref=a["states"],a["head_reference"]
    if h.ndim!=3 or h.shape[0]!=len(m["rows"]) or h.shape[1]!=len(m["identity"]["target_calls"]) or min(h.shape)<1 or ref.ndim!=3 or not 1<=ref.shape[0]<=min(2,len(h)) or ref.shape[1]!=h.shape[1] or ref.shape[-1]<2:
        raise ValueError("native capture/reference shape mismatch")
    if any(x.dtype.kind!="f" or not np.isfinite(x).all() for x in (h,ref)) or sum(x.nbytes for x in (h,ref))>256*1024**2:raise ValueError("invalid bounded capture")

def save_clean(out,identity,rows,states,head_reference,head_sha256,*,split):
    """Reference logits come from the actual native same-site readout path.

    Store full vocabulary reference logits only for the first one or two
    declared cases at all visits. No targets in this capture bundle.
    """
    validate_rows(rows,split);require_sha(head_sha256)
    m={"schema":SCHEMA,"identity":identity,"split":split,"rows":rows,"head_sha256":head_sha256,
       "reference_scope":"first declared case(s), actual native same-site full head"}
    a={"states":np.asarray(states,dtype=np.float32),"head_reference":np.asarray(head_reference,dtype=np.float32)}
    check_arrays(a,m);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"clean.npz",**a);m["arrays_sha256"]=sha(out/"clean.npz");dump(out/"manifest.json",m);return m

def load_clean(path,split):
    path=Path(path);m=json.loads(path.read_text())
    if m.get("schema")!=SCHEMA or m.get("split")!=split:raise ValueError("native bank split/schema")
    require_sha(m["head_sha256"]);validate_rows(m["rows"],split)
    ap=path.parent/"clean.npz"
    if sha(ap)!=m["arrays_sha256"]:raise ValueError("capture digest changed")
    with zipfile.ZipFile(ap) as z:
        if sum(i.file_size for i in z.infolist())>256*1024**2:raise ValueError("capture allocation cap")
    with np.load(ap,allow_pickle=False) as z:
        if set(z.files)!={"states","head_reference"}:raise ValueError("unexpected clean capture fields")
        a={k:z[k] for k in z.files}
    check_arrays(a,m);return m,a

def verify_head(head,m,a,*,device,head_dtype,atol=1e-4):
    if head_digest(head)!=m["head_sha256"]:raise ValueError("loaded head digest differs")
    head.eval();r=a["head_reference"];n,t,v=r.shape
    with torch.no_grad():
        h=torch.tensor(a["states"][:n].reshape(n*t,-1),device=device,dtype=head_dtype)
        actual=head(h).float().cpu().numpy().reshape(n,t,-1)
    if actual.shape!=r.shape or not np.isfinite(actual).all():raise ValueError("full vocabulary geometry differs")
    err=float(np.max(abs(actual-r)))
    if err>atol:raise ValueError("native full-head parity failed")
    return err

def labels(path,rows,vocab):
    y=json.loads(Path(path).read_text())
    if set(y)!={r["case_id"] for r in rows} or any(type(i)is not int or not 0<=i<vocab for i in y.values()):raise ValueError("invalid exact single-token label roster")
    return y,np.array([y[r["case_id"]] for r in rows],dtype=np.int64)

def exposure(rows):
    return {k:sorted({r[k] for r in rows}) for k in ("root_id","prompt_sha256","token_ids_sha256")}
def guard(rows,seen):
    for k,v in seen.items():
        if {r[k] for r in rows}&set(v):raise ValueError("exposed "+k)

def fit_native(head,actual_identity,map_manifest,map_labels,train_manifest,train_labels,out,*,
               label_ids,monitor_ids,rank=4,steps=240,batch=8,seed=91,device="cpu",head_dtype=torch.float32,
               head_atol=1e-4):
    """Run all ten matched arms in the current process, with the loaded head.

    The actual model is not copied or loaded here. Fit uses only signed
    TRAIN map panels and a distinct lens_train bank. A future evaluation
    must present fresh root, prompt, token and exact head identities.
    """
    m,a,audit=audited_bank(map_manifest);tm,b=load_clean(train_manifest,"lens_train")
    if ident(m)!=actual_identity or tm["identity"]!=actual_identity or actual_identity["evidence_class"]!="local_native_source_attested":raise ValueError("qualified local checkpoint/site required")
    guard(tm["rows"],exposure(m["rows"]))
    if a["clean"].shape[1:]!=b["states"].shape[1:] or a["head_delta"].shape[-1]!=b["head_reference"].shape[-1]:raise ValueError("map/read site or native vocabulary differs")
    parity=verify_head(head,tm,b,device=device,head_dtype=head_dtype,atol=head_atol)
    vocab=b["head_reference"].shape[-1];ml,_=labels(map_labels,m["rows"],vocab);_,y=labels(train_labels,tm["rows"],vocab)
    if not set(y).issubset(label_ids):raise ValueError("lens labels must use frozen map label roster")
    specs,md=fit_maps(m,a,ml,label_ids=list(label_ids),monitor_ids=list(monitor_ids),rank=rank)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/"maps").mkdir();(out/"lenses").mkdir()
    for arm,sp in specs.items():np.savez_compressed(out/"maps"/(arm+".npz"),**sp)
    registration={"schema":"bpd-sae/native-loop-lens-fit/v1","identity":actual_identity,"head_sha256":tm["head_sha256"],
         "head_atol":head_atol,"head_parity_max_abs":parity,"source_lock":source_lock(),"arms":list(ARMS),"rank":rank,
         "steps":steps,"batch":batch,"seed":seed,"label_ids":list(label_ids),"monitor_ids":list(monitor_ids),
         "map_manifest_sha256":sha(map_manifest),"map_labels_sha256":sha(map_labels),"train_manifest_sha256":sha(train_manifest),
         "train_labels_sha256":sha(train_labels),"exposure":exposure(m["rows"]+tm["rows"]),"map_audit":audit,"map_fit":md,
         "maps":{p.name:sha(p) for p in (out/"maps").glob("*.npz")},"fits":{},"complete":False,
         "scope":"local native source-attested development; no competition qualification"}
    dump(out/"fit.json",registration)
    for arm in ARMS:
        lens,receipt=fit_arm(specs[arm],head,b["states"],y,a["clean"],a["response"],a["head_delta"][:,monitor_ids],
            monitor_count=len(monitor_ids),steps=steps,seed=seed,batch=batch,device=device,head_dtype=head_dtype)
        path=out/"lenses"/(arm+".pt");torch.save(lens.state_dict(),path)
        registration["fits"][arm]=dict(receipt,checkpoint_sha256=sha(path));dump(out/"fit.json",registration)
        del lens
    if head_digest(head)!=tm["head_sha256"]:raise ValueError("native head changed during fit")
    registration["complete"]=True;dump(out/"fit.json",registration);return registration

def score_stream(lens,head,states,gold,rows,*,device="cpu",head_dtype=torch.float32,batch=8):
    """Full-vocabulary CE and top-10, retaining no full-logit evaluation bank."""
    n,t,d=states.shape;pred=[];nll=[];radius=[]
    with torch.no_grad():
        for v in range(t):
            pp=[];nn=[];rr=[]
            for i in range(0,n,batch):
                h=torch.tensor(states[i:i+batch,v],device=device,dtype=torch.float32)
                visit=torch.full((len(h),),v,device=device,dtype=torch.long)
                y=torch.tensor(gold[i:i+batch],device=device,dtype=torch.long)
                logits,_,delta=lens.logits(h,visit,head,head_dtype)
                if logits.ndim!=2 or not torch.isfinite(logits).all():raise ValueError("invalid native logits")
                pp.append(logits.topk(min(10,logits.shape[-1]),dim=-1).indices.cpu().numpy())
                nn.append(F.cross_entropy(logits,y,reduction="none").cpu().numpy())
                rr.append((delta.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
            pred.append(np.concatenate(pp));nll.append(np.concatenate(nn));radius.append(np.concatenate(rr))
    ids=np.stack(pred,1);loss=np.stack(nll,1);rad=np.stack(radius,1);ok=ids[:,:,0]==gold[:,None];hit=(ids==gold[:,None,None]).any(-1)
    roots=sorted({r["root_id"] for r in rows})
    scores={r:float(ok[[i for i,x in enumerate(rows) if x["root_id"]==r]].mean()) for r in roots}
    return {"n_roots":len(roots),"n_cases":n,"root_accuracy":scores,"accuracy":float(np.mean(list(scores.values()))),
            "by_visit":ok.mean(0).tolist(),"top10_fraction":float(hit.mean()),"full_vocab_nll":float(loss.mean()),
            "max_relative_translation":float(rad.max())},{"top_ids":ids,"nll":loss,"radius":rad}

def evaluate_native(head,actual_identity,frozen,eval_manifest,eval_labels,out,*,device="cpu",head_dtype=torch.float32,batch=8):
    frozen=Path(frozen);f=json.loads((frozen/"fit.json").read_text());m,a=load_clean(eval_manifest,"evaluation")
    if f.get("schema")!="bpd-sae/native-loop-lens-fit/v1" or not f["complete"] or f["source_lock"]!=source_lock() or f["identity"]!=actual_identity or m["identity"]!=actual_identity or f["head_sha256"]!=m["head_sha256"] or set(f["fits"])!=set(ARMS):raise ValueError("frozen identity or complete roster differs")
    guard(m["rows"],f["exposure"]);parity=verify_head(head,m,a,device=device,head_dtype=head_dtype,atol=f["head_atol"])
    _,y=labels(eval_labels,m["rows"],a["head_reference"].shape[-1])
    out=Path(out);out.mkdir(parents=True,exist_ok=False);scores={}
    for arm in ARMS:
        p=frozen/"maps"/(arm+".npz");q=frozen/"lenses"/(arm+".pt")
        if sha(p)!=f["maps"][p.name] or sha(q)!=f["fits"][arm]["checkpoint_sha256"]:raise ValueError("frozen bytes changed")
        with np.load(p,allow_pickle=False) as z:sp={k:z[k] for k in z.files}
        lens=SharedLens(sp).to(device);lens.load_state_dict(torch.load(q,map_location=device,weights_only=True));lens.eval()
        s,b=score_stream(lens,head,a["states"],y,m["rows"],device=device,head_dtype=head_dtype,batch=batch)
        np.savez_compressed(out/(arm+".npz"),**b);s["arrays_sha256"]=sha(out/(arm+".npz"));scores[arm]=s
    report={"schema":"bpd-sae/native-loop-lens-evaluation/v1","fit_sha256":sha(frozen/"fit.json"),"evaluation_manifest_sha256":sha(eval_manifest),
            "evaluation_labels_sha256":sha(eval_labels),"head_parity_max_abs":parity,"scores":scores,"scientific_winner":None,
            "scope":"native local development; direct intermediate-token metric, not organizer judged score"}
    dump(out/"results.json",report);return report
