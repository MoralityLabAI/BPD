"""Read held-out early and late activations after the independent NDIF feature freeze."""
import json
import os
from pathlib import Path
import re
import sys
import time

from swl_ndif_fit import BANK, OUT, ROOT, analyze, capture_batch, capture_ndif, np, sha


def main():
    markers = (OUT/"feature-selection.json",ROOT/"outputs/swl01/local/feature-selection.json")
    end = time.monotonic()+160
    while not all(p.exists() for p in markers):
        if time.monotonic()>end:
            raise TimeoutError("matching feature freeze not available")
        time.sleep(1)
    for file in markers:
        assert json.loads(file.read_bytes())["feature_ids"]
    credential = Path(sys.argv[1])
    setting = next(line for line in credential.read_text().splitlines() if "set_default_api_key(" in line)
    os.environ["NDIF_API_KEY"] = re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b",setting).group()
    os.environ.update(NDIF_HOST="https://api.ndif.us", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    import nnsight
    import lenses
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    nnsight.register(lenses)
    train = json.loads((OUT/"manifest.json").read_bytes())
    bank_file = BANK/"public/evaluation.jsonl"
    assert sha(bank_file)==json.loads((BANK/"manifest.json").read_bytes())["files"]["public\\evaluation.jsonl"]
    assert train["source_sha256"] == sha(ROOT/"work/swl_ndif_fit.py")
    rows = capture_ndif.read_public_rows(bank_file)
    assert len(rows)==24 and all(r["split"]=="evaluation" for r in rows)
    name = train["model_id"]
    tok = AutoTokenizer.from_pretrained(name,local_files_only=True)
    assert capture_ndif.tokenizer_fingerprint(tok)==train["tokenizer_sha256"]
    ids,metadata = capture_ndif.tokenize_rows(rows,tok)
    model = TransformersModel(name)
    records=capture_ndif.visit_records(model.config.text_config,[12,42,47])
    assert records==train["visits"]
    addresses = [(r["physical_layer"],r["pass"]) for r in records]
    batches,seconds=[],[]
    for start in (0,12):
        t0=time.monotonic()
        vectors=capture_batch(model,ids[start:start+12],addresses)
        seconds.append(time.monotonic()-t0)
        assert vectors.shape==(12,3,2304) and np.isfinite(vectors).all()
        batches.append(vectors)
    meta={field:train[field] for field in ("model_id","requested_revision","checkpoint_sha256",
          "observed_config_revision","read_policy","hook_path","tokenizer_sha256","source_sha256","execution","visits")}
    meta.update(complete=True,expected_cases=24,rows=metadata,batch_seconds=seconds,public_bank_sha256=sha(bank_file),
                evaluation_driver_sha256=sha(Path(__file__)),feature_selection_sha256=sha(markers[0]))
    dest=OUT/"evaluation-capture"
    capture_ndif.write_capture(dest,np.concatenate(batches),meta)
    analyze.evaluate(dest/"capture.npz",dest/"manifest.json",BANK/"evaluator/evaluation_targets.npz",OUT/"frozen",OUT/"evaluation")
    print("NDIF held-out early/late evaluation complete",flush=True)


if __name__=="__main__":
    main()
