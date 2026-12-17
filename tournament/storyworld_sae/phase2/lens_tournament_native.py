"""Bounded native Inkling tournament entry points for an already-loaded head.

Use the existing source-attested clean banks and TRN06 full-logit transport
archives. This module does not load/download a checkpoint or submit a lens.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from .transport import ident,sha,dump,root_average
from .constrained_lens import centered_effect_bank
from .loop_lens_native import load_clean,verify_head,labels,exposure,guard,score_stream
from .lens_tournament import NATIVE_PILOT,make_maps,train_suite,load_suite,reload_lens,effects

def fit_native(head,identity,map_manifest,map_labels,train_manifest,train_labels,out,*,
               label_ids,monitor_ids,budgets,target_parameters,arms=NATIVE_PILOT,rank=4,seeds=(111,),
               steps=120,batch=4,device="cpu",head_dtype=torch.float32,head_atol=1e-4):
    m,a,E,audit=centered_effect_bank(map_manifest,list(monitor_ids))
    tm,b=load_clean(train_manifest,"lens_train")
    if identity.get("evidence_class")!="local_native_source_attested" or ident(m)!=identity or tm["identity"]!=identity:raise ValueError("actual source-attested native identity required")
    guard(tm["rows"],exposure(m["rows"]))
    if b["states"].shape[1:]!=a["clean"].shape[1:] or b["head_reference"].shape[-1]!=a["head_delta"].shape[-1]:raise ValueError("capture site/vocabulary mismatch")
    parity=verify_head(head,tm,b,device=device,head_dtype=head_dtype,atol=head_atol)
    vocab=b["head_reference"].shape[-1]
    ml,_=labels(map_labels,m["rows"],vocab);_,y=labels(train_labels,tm["rows"],vocab)
    specs,report=make_maps(head,m,a,E,ml,label_ids=list(label_ids),monitor_ids=list(monitor_ids),
        rank=rank,arms=arms,device=device,head_dtype=head_dtype,batch=batch)
    report.update(native_head_parity_max_abs=parity,source_audit=audit)
    return train_suite(head,identity,specs,report,b["states"],y,tm["rows"],m["rows"],a,E,out,
        monitor_ids=monitor_ids,label_ids=label_ids,budgets=budgets,seeds=seeds,target_params=target_parameters,
        steps=steps,batch=batch,device=device,head_dtype=head_dtype,
        provenance={"map_manifest_sha256":sha(map_manifest),"map_labels_sha256":sha(map_labels),
                    "train_manifest_sha256":sha(train_manifest),"train_labels_sha256":sha(train_labels),"head_atol":head_atol})

def evaluate_native(head,identity,frozen,eval_manifest,eval_labels,out,*,effect_manifest=None,
                    device="cpu",head_dtype=torch.float32,batch=4):
    f=load_suite(frozen,head,identity);m,a=load_clean(eval_manifest,"evaluation")
    if m["identity"]!=identity or m["head_sha256"]!=f["head_sha256"]:raise ValueError("native eval identity mismatch")
    guard(m["rows"],f["exposure"])
    parity=verify_head(head,m,a,device=device,head_dtype=head_dtype,atol=f["provenance"]["head_atol"])
    _,y=labels(eval_labels,m["rows"],a["head_reference"].shape[-1])
    em=ea=E=None
    if effect_manifest is not None:
        em,ea,E,eaudit=centered_effect_bank(effect_manifest,f["monitor_ids"])
        if ident(em)!=identity or {r["split"] for r in em["rows"]}!={"evaluation"}:raise ValueError("native effect identity mismatch")
        guard(em["rows"],f["exposure"]);guard(em["rows"],exposure(m["rows"]))
        den=float(root_average(np.mean(E*E,axis=-1),em["rows"]))
        if den<=1e-16:raise ValueError("unresolved effect bank")
    out=Path(out);out.mkdir(parents=True,exist_ok=False);scores={}
    for key,r in f["fits"].items():
        l=reload_lens(frozen,f,key,device=device)
        # Streaming full-vocabulary scoring retains only top IDs, CE and radius.
        s,b=score_stream(l,head,a["states"],y,m["rows"],device=device,head_dtype=head_dtype,batch=batch)
        if s["max_relative_translation"]>r["radius"]+2e-5:raise ValueError("native translation radius exceeded")
        p=out/(key+".npz");np.savez_compressed(p,**b);s["arrays_sha256"]=sha(p)
        if E is not None:
            pred=effects(l,ea["clean"],ea["response"],r["causal_scale"],device=device,batch=batch)
            q=out/(key+"-effects.npz");np.savez_compressed(q,predicted=pred)
            s["effect_relative_mse_by_visit"]=(root_average(np.mean((pred-E[:,None,:])**2,axis=-1),em["rows"])/den).tolist()
            s["effect_sha256"]=sha(q)
        scores[key]=s
        del l
    report={"schema":"bpd-sae/TRN07-native-eval/v1","scope":"native local development, exact token scores not official judged score",
        "frozen_sha256":sha(Path(frozen)/"fit.json"),"eval_manifest_sha256":sha(eval_manifest),
        "eval_labels_sha256":sha(eval_labels),"head_parity_max_abs":parity,"scores":scores,"scientific_winner":None}
    if E is not None:report.update(effect_manifest_sha256=sha(effect_manifest),effect_audit=eaudit,zero_effect_mse=den)
    dump(out/"results.json",report);return report
