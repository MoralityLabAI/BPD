"""Send the owner-approved coda once, then verify its public submission identity."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/swl01/contest"
INCUMBENT = "20261204T034750-fd39d045"
TEAM = "Red Team Gladiatorics"


def save(name,obj):
    path = DEST/name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("upload","check"))
    p.add_argument("credential",type=Path)
    p.add_argument("starter",type=Path)
    args=p.parse_args()
    setting=next(line for line in args.credential.read_text().splitlines() if "set_default_api_key(" in line)
    os.environ["NDIF_API_KEY"]=re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b",setting).group()
    os.environ.pop("HF_TOKEN",None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN",None)
    os.environ.update(HF_TOKEN_PATH=str(ROOT/"work/no-hf-token"),HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    sys.path.insert(0,str(args.starter.resolve()))
    import submit
    comp=submit.comp.load()
    assert not comp.submission.fields and comp.space.repo=="NDIF/looped-lens-challenge"
    client=submit.Client(comp.space.url,os.environ["NDIF_API_KEY"],None)
    source=DEST/"coda-candidate"
    actual={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir() if f.is_file()}
    expected=json.loads((ROOT/"outputs/original-local-freeze.json").read_bytes())["arms"]["B"]["False"]
    expected["LICENSE"]="09b0a4a7161b93899d9dd6c62e35e5ac6676fa5cf2b826c4514745d72131b5f8"
    assert actual==expected
    package=submit.package(source,comp.submission.max_size_mb)
    digest=hashlib.sha256(package).hexdigest()
    receipt=DEST/"coda-upload.json"
    if args.mode=="upload":
        assert not receipt.exists() and not (DEST/"coda-upload-attempt.json").exists(), "duplicate upload guard"
        me=client.call("GET","/api/me")
        assert me["team"]==TEAM and me["rate_limit"]["remaining"]==1
        assert [s["id"] for s in me["submissions"]]==[INCUMBENT]
        assert submit.hf_token(None) is None
        metadata=dict(utc=datetime.now(timezone.utc).isoformat(),team=TEAM,prior_id=INCUMBENT,
            candidate="frozen B full-sequence coda",directory="coda-candidate",sha256=digest,
            files_sha256=actual,owner_approval="Approve full-sequence coda under MIT")
        (DEST/"coda-submitted.zip").write_bytes(package)
        save("coda-upload-attempt.json",metadata)
        # Official submission code packages this exact directory. Its unchanged file times keep the ZIP byte-identical.
        with redirect_stdout(io.StringIO()) as log:
            status=submit.submit(comp,source,SimpleNamespace(ndif_api_key=None,space_url=None,hf_token=None,team=TEAM,wait=False))
        assert status==0
        response=log.getvalue()
        match=re.search(r"submitted as "+re.escape(TEAM)+r": ([\w-]+)",response)
        assert match, "GET /api/me before any further action"
        result={**metadata,"submission_id":match[1],"official_client_output":response.strip()}
        save("coda-upload.json",result)
        print("Official submission ID",match[1],flush=True)
    ident=json.loads(receipt.read_bytes())["submission_id"]
    record=client.call("GET","/api/submissions/"+ident)
    me=client.call("GET","/api/me")
    assert record["id"]==ident and ident!=INCUMBENT and any(s["id"]==ident for s in me["submissions"])
    # Keep public identity, state and aggregate metrics. Hidden evaluation material is outside scope.
    verified=dict(verified_utc=datetime.now(timezone.utc).isoformat(),submission_id=ident,
        team=me["team"],status=record["status"],flagged=record.get("flagged"),submitted_at=record.get("submitted_at"),
        metrics=(record.get("results") or {}).get("metrics"),remaining=me["rate_limit"]["remaining"],
        retry_at=me["rate_limit"].get("retry_at"),prior_submission_id=INCUMBENT,zip_sha256=digest)
    if isinstance(record.get("progress"),dict):
        verified["progress"]={k:record["progress"].get(k) for k in ("state","index","total")}
    save("coda-server-acceptance.json",verified)
    if verified["status"]=="scored":
        previous=client.call("GET","/api/submissions/"+INCUMBENT)
        public={}
        for entry in (previous,record):
            results=entry["results"]
            public[entry["id"]]=dict(metrics=results["metrics"],breakdown=[
                {"name":row["name"],"pass_rate":row["metrics"].get("pass_rate")}
                for row in results.get("breakdown",[])])
        save("public-score-breakdown.json",public)
    print(json.dumps(verified),flush=True)


if __name__=="__main__":
    main()
