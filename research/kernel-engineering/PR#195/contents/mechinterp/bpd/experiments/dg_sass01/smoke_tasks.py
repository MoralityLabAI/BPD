"""Build exposed, hand-checked procedural smoke manifests with a local tokenizer.

No external models or data; these sixteen templates are engineering fixtures.
Their distinct family IDs do NOT establish statistically independent science
families. Never use them for confirmation, meaningful noninferiority, or
held-out reasoning claims. The tokenizer must be local and SHA-locked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

from .checkpoint import VOCAB, verified_path


def fixtures():
    # Values are separately written expected answers; expressions are a
    # second mechanical check. Distinct template IDs and prompts across splits.
    return {
        "calibration": [
            ("add", "What is 17 + 26?", ("43","42","33","53"), "43", 17+26),
            ("multiply", "What is 7 times 8?", ("54","56","64","48"), "56", 7*8),
            ("modulus", "What is the remainder when 47 is divided by 6?", ("1","2","5","4"), "5", 47%6),
            ("maximum", "Which is the largest of 9, 14, 3, and 12?", ("9","14","3","12"), "14", max(9,14,3,12)),
            ("parity", "Is 23 odd or even?", ("odd","even"), "odd", "odd" if 23%2 else "even"),
            ("membership", "Is 8 in the set {2, 4, 6, 8}?", ("yes","no"), "yes", "yes" if 8 in {2,4,6,8} else "no"),
            ("count", "How many times does 3 appear in [3, 1, 3, 2, 3]?", ("2","3","4","5"), "3", [3,1,3,2,3].count(3)),
            ("length", "How many letters are in the word stone?", ("3","4","5","6"), "5", len("stone")),
        ],
        "development": [
            ("subtract", "What is 61 minus 24?", ("37","47","35","85"), "37", 61-24),
            ("quotient", "What is the integer quotient of 29 divided by 4?", ("6","7","8","9"), "7", 29//4),
            ("xor", "For bits 1 and 1, what is their exclusive OR?", ("0","1"), "0", 1^1),
            ("median", "What is the median of [8, 1, 5]?", ("1","5","8"), "5", sorted([8,1,5])[1]),
            ("gcd", "What is the greatest common divisor of 18 and 24?", ("2","3","6","9"), "6", math.gcd(18,24)),
            ("implication", "If P is true and Q is false, is P implies Q true or false?", ("true","false"), "false", str((not True) or False).lower()),
            ("reverse", "Which string is the reverse of abc?", ("abc","bac","cba","acb"), "cba", "abc"[::-1]),
            ("state_update", "Start with x = 4. Add 3 to x, then double x. What is x?", ("11","14","10","8"), "14", (4+3)*2),
        ],
    }


def encode_rows(tokenizer,tokenizer_sha,source_sha):
    outputs={}
    for split,cases in fixtures().items():
        rows=[]
        for i,(family,question,choices,answer,oracle) in enumerate(cases):
            if str(oracle)!=answer or answer not in choices or len(set(choices))!=len(choices):
                raise ValueError("fixture oracle disagreement")
            # Deterministically vary correct label. Preserve every choice.
            order=list(choices)
            random.Random(2718+i+(1000 if split=="development" else 0)).shuffle(order)
            labels=[chr(65+j) for j in range(len(order))]
            prompt=question+"\n"+"\n".join(f"{label}. {value}" for label,value in zip(labels,order))
            prompt+="\nChoose the correct letter.\nAnswer:"
            ids=tokenizer.encode(prompt,add_special_tokens=False).ids
            choice_ids=[]
            for label in labels:
                complete=tokenizer.encode(prompt+" "+label,add_special_tokens=False).ids
                if complete[:len(ids)]!=ids or len(complete)!=len(ids)+1:
                    raise ValueError(f"choice continuation not exactly one token: {family}/{label}")
                choice_ids.append(complete[-1])
            if (not 3<=len(ids)<=2048 or len(set(choice_ids))!=len(choice_ids)
                    or any(not 0<=v<VOCAB for v in ids+choice_ids)):
                raise ValueError("fixture token geometry mismatch")
            rows.append({"split":split,"root_id":f"dg-sass01-smoke-v1/{split}/{family}",
                         "family_id":f"dg-sass01-smoke-v1/{family}","prompt_ids":ids,
                         "choice_ids":choice_ids,"answer_id":choice_ids[order.index(answer)],
                         "verification_ref":f"local-procedural-smoke:{source_sha}:{family}",
                         "tokenizer_sha256":tokenizer_sha,
                         "evidence":"exposed_procedural_smoke_only",
                         "prompt_text":prompt,"answer_text":answer})
        outputs[split]=rows
    if {tuple(r["prompt_ids"]) for r in outputs["calibration"]} & {tuple(r["prompt_ids"]) for r in outputs["development"]}:
        raise ValueError("tokenized split overlap")
    return outputs


def write_jsonl(path,rows):
    blob="".join(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n" for row in rows).encode("utf-8")
    with path.open("xb") as f:
        f.write(blob)
    return hashlib.sha256(blob).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--tokenizer-sha",required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args()
    path=verified_path(a.tokenizer,a.tokenizer_sha)
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size(with_added_tokens=True)!=VOCAB:
        raise ValueError("local tokenizer vocabulary differs from Aleph")
    source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifests=encode_rows(tokenizer,a.tokenizer_sha.lower(),source_sha)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    receipt={"experiment":"DG-SASS-01-SMOKE-TASKS","evidence":"exposed_procedural_smoke_only",
             "source_sha256":source_sha,"tokenizer_sha256":a.tokenizer_sha.lower(),
             "independence_certified":False,"confirmation_authorized":False}
    for split,rows in manifests.items():
        filename=split+".jsonl"
        receipt[split]={"file":filename,"sha256":write_jsonl(a.out_dir/filename,rows),
                        "roots":len(rows),"template_families":len({r["family_id"] for r in rows})}
    with (a.out_dir/"manifest_receipt.json").open("x",encoding="utf-8") as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
