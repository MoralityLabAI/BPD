"""Zero-component control with identical full-sequence coda probability ensembling."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/swl-hybrid"
OUT = SOURCE / "ablation"
CAPTURE = ROOT / "work/bpd-hybrid/captures.npz"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def generate():
    import torch
    import swl_hybrid_export as fitted

    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    original = json.loads((SOURCE/"receipt.json").read_bytes())
    original_bank = SOURCE/"hybrid-ids.npz"
    assert sha(CAPTURE) == original["cached_coda_sha256"]
    assert sha(SOURCE/"freeze.json") == original["freeze_sha256"]
    assert sha(original_bank) == original["result_sha256"]
    assert sha(ROOT/"work/swl_hybrid_export.py") == original["source_sha256"]
    model = json.loads((ROOT/"work/bpd-readout/preflight.json").read_bytes())
    stat = fitted.shard.stat()
    assert (stat.st_size, stat.st_mtime_ns) == (model["native_bytes"], model["native_mtime_ns"])
    assert model["native_sha256"] == original["model_sha256"]
    head = fitted.native("model.llm.unembed.weight").cuda()
    norm = fitted.native("model.llm.norm.weight").float().cuda()
    with np.load(CAPTURE, allow_pickle=False) as source, np.load(original_bank, allow_pickle=False) as orig:
        ids,visits,reference = source["ids"],source["visits"],source["reference_ids"]
        assert np.array_equal(ids,orig["ids"]) and np.array_equal(visits,orig["visits"])
        assert np.array_equal(reference,orig["reference"])
        assert tuple(source["blend_visits"]) == fitted.visits
        previous = orig["hybrid"]
        states = torch.from_numpy(source["states"]).cuda()
        coda = torch.from_numpy(source["coda_logits"])
        if coda.dtype == torch.uint16:
            coda = coda.view(torch.bfloat16)
        coda = coda.cuda()
    slots = [int(np.flatnonzero(visits==v)[0]) for v in fitted.visits]
    ablation=reference.copy()
    counts={}
    with torch.inference_mode():
        for j,slot in enumerate(slots):
            x=states[:,j]
            # The original alternative is x + d*unit. Set only d to zero.
            alt=(x+torch.zeros_like(x)).bfloat16().float()
            normalized=(norm*alt*torch.rsqrt(alt.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
            native=torch.nn.functional.linear(normalized,head).float()[:,:200058]
            original_coda=coda[:,j].float()
            assert torch.isfinite(native).all() and torch.isfinite(original_coda).all()
            scores=(native.softmax(-1)+original_coda.softmax(-1))*0.5
            ablation[:,slot]=scores.topk(10).indices.cpu().numpy()
            counts[str(visits[slot])] = dict(
                differs_from_hybrid=int(np.any(ablation[:,slot]!=previous[:,slot],axis=1).sum()),
                differs_from_coda=int(np.any(ablation[:,slot]!=reference[:,slot],axis=1).sum()))
    unaffected = [i for i in range(10) if i not in slots]
    assert np.array_equal(ablation[:,unaffected],reference[:,unaffected])
    assert np.array_equal(ablation[:,unaffected],previous[:,unaffected])
    assert ((ablation>=0)&(ablation<200058)).all()
    assert (np.diff(np.sort(ablation,axis=-1),axis=-1)>0).all()
    dest=OUT/"token-ids.npz"
    temp=dest.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle,ids=ids,visits=visits,reference=reference,hybrid=previous,ablation=ablation)
    temp.replace(dest)
    write(OUT/"receipt.json",dict(ablation="Additive component coefficient set to zero; no refit",
        source_sha256=sha(Path(__file__)), original_freeze_sha256=original["freeze_sha256"],
        original_token_ids_sha256=sha(original_bank), capture_sha256=original["cached_coda_sha256"],
        output_sha256=sha(dest),model_sha256=original["model_sha256"],finite_score_pairs=216,
        unchanged_readouts=504,ordered_readout_differences=counts,
        seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name()))
    print("Zero-component IDs ready",counts,flush=True)


def score():
    from hybrid_score import MODEL, MODIFIED, VISITS, evaluate, input_controls, row_format
    from bpd_dev_score import AutoTokenizer, pairs, write_lines

    questions_path, questions, _ = input_controls()
    ids = list(questions)
    dest=OUT/"token-ids.npz"
    receipt=json.loads((OUT/"receipt.json").read_bytes())
    assert sha(dest)==receipt["output_sha256"]
    with np.load(dest,allow_pickle=False) as src:
        assert src["ids"].tolist()==ids and tuple(src["visits"])==VISITS
        matrices={name:src[name] for name in ("reference","hybrid","ablation")}
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    token_ids={int(k) for m in matrices.values() for k in np.unique(m)}
    decoded={i:tokenizer.decode([i]) or tokenizer.convert_ids_to_tokens(i) for i in token_ids}
    outcomes={}
    stats={}
    for name,array in matrices.items():
        records=[{"id":rid,"readouts":[{"layer":visit,"tokens":[decoded[int(k)] for k in ranked]}
                  for visit,ranked in zip(VISITS, row,strict=True)]}
                 for rid,row in zip(ids,array,strict=True)]
        path=OUT/(name+"-readouts.jsonl")
        write_lines(path,records)
        statuses=evaluate(records,questions)
        outcomes[name]=statuses
        stats[name]=dict(pass_count=statuses.count("pass"),status_counts=Counter(statuses),
                         format_defects=row_format(records),readout_sha256=sha(path))
    matchups=(("hybrid","ablation"),("ablation","reference"),("hybrid","reference"))
    scored_rows=[]
    comparisons={}
    for left,right in matchups:
        lhs=[int(v=="pass") for v in outcomes[left]]
        rhs=[int(v=="pass") for v in outcomes[right]]
        comparisons[left+"_vs_"+right]=dict(table=pairs(lhs,rhs),
            wins_ids=[i for i,a,b in zip(ids,lhs,rhs,strict=True) if a>b],
            losses_ids=[i for i,a,b in zip(ids,lhs,rhs,strict=True) if a<b])
    for i,rid in enumerate(ids):
        sta={name:v[i] for name,v in outcomes.items()}
        scored_rows.append(dict(id=rid,family=questions[rid]["family"],statuses=sta,
            differences={a+"_vs_"+b:int(sta[a]=="pass")-int(sta[b]=="pass") for a,b in matchups}))
    write_lines(OUT/"paired.jsonl",scored_rows)
    results=dict(scoring="Official local exact-string option matching and strict visit plurality",
        roots=72,question_bank_sha256=sha(questions_path),output_ids_sha256=sha(dest),
        paired_sha256=sha(OUT/"paired.jsonl"),source_sha256=sha(Path(__file__)),arms=stats,comparisons=comparisons)
    write(OUT/"scores.json",results)
    print(json.dumps(dict(arms={name:a["pass_count"] for name,a in stats.items()}, comparisons=comparisons)),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--generate"]:
        generate()
    elif sys.argv[1:]==["--score"]:
        score()
    else:
        raise SystemExit("Use --generate or --score.")
