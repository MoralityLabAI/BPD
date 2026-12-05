"""Assemble and verify the release, public competition receipts and native research records."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import zipfile

root=Path(__file__).resolve().parents[1]
out=root/"outputs"
work=root/"work"
old=Path(sys.argv[1]).resolve()
phase=old/"outputs/LoopedTransformers/research_gym/looped_lens_phase1"
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]
def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()
def write(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def file_hashes(directory):
    return {f.relative_to(directory).as_posix():sha(f) for f in sorted(directory.rglob("*")) if f.is_file()}

status=read(out/"server-status.json")
assert status["submissions"][0]["id"]=="20261204T034750-fd39d045" and len(status["submissions"])==1
assert status["submissions"][0]["status"]=="scored" and status["submissions"][0]["flagged"] is False
release=read(out/"submission-hashes.json")
assert file_hashes(out/"submission")==release["files_sha256"]
archive=phase/"release/LLC-P1-baseline.zip"
assert sha(archive)==release["sha256"]
with zipfile.ZipFile(archive) as z:
    entries={Path(n).name:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if not n.endswith("/")}
    assert entries==release["files_sha256"]
shutil.copyfile(archive,out/archive.name)
reg=read(out/"original-local-freeze.json")
assert file_hashes(out/"coda-source")==reg["arms"]["B"]["False"]
map_file=work/"deployment/evidence/deployment-map.json"
assert read(map_file)==read(out/"ndif-visit-map.json")
shutil.copyfile(map_file,out/"ndif-visit-map.json")
visits=read(map_file)["visits"]
addr=[(l,0) for l in range(6)]+[(l,p) for p in range(3) for l in range(6,18)]+[(l,0) for l in range(18,24)]
assert [r["visit"] for r in visits]==list(range(48))
assert [(r["physical_layer"],r["invocation"]) for r in visits]==addr
assert all(r["shape"]==[1,3,2304] and r["dtype"]=="torch.bfloat16" for r in visits)
assert read(work/"deployment/runtime.json")["exit_code"]==0
live=read(out/"live-comparison.json")
qualified={}
for split,dirname in (("practice","ndif-practice"),("development","ndif-dev"),
                      ("finite_practice_one_prompt","finite"),("finite_development","finite-dev")):
    qualified[split]={}
    n=1 if split=="finite_practice_one_prompt" else 10 if split=="practice" else 72
    for a in "ABC":
        path=work/dirname/a
        rt=read(path/"runtime.json")
        assert rt["exit_code"]==0
        record=rows(path/"readouts.jsonl")
        assert len(record)==n and len({r["id"] for r in record})==n
        assert all([v["layer"] for v in r["readouts"]]==reg["baseline" if a=="A" else "challenger"] for r in record)
        assert all(len(v["tokens"])==10 and all(isinstance(t,str) and 0<len(t)<=64 for t in v["tokens"]) for r in record for v in r["readouts"])
        source=path/"audit-source" if split.startswith("finite") else old/"work/measured/arms"/f"{a}-False"
        checks=[(source/k).read_bytes() for k in ("main.py","lenses.py","questions.py")]
        if split.startswith("finite"):
            assert b"scores.ndim == 1 and scores.numel() >= 200058 and torch.isfinite(scores).all().item()" in checks[0]
        qualified[split][a]=dict(**rt,complete_questions=n,readouts=n*10,ranked_tokens=n*100,
            entire_vocab_finiteness_asserted=split.startswith("finite"),readouts_sha256=sha(path/"readouts.jsonl"),
            run_log_sha256=sha(path/"run.log"),main_sha256=hashlib.sha256(checks[0]).hexdigest())
source_refs=[
    {"name":"BPD-T03","ref":"5cf6e599e321166e84e2aaf7375bf1defb0d2255","url":"https://github.com/MoralityLabAI/BPD/pull/249","use":"paired finite interventions and delayed observability; tournament was not run"},
    {"name":"FC05 recount","ref":"9a1acb6325dc7fd857cddc153a1daaa7c8213be5","url":"https://github.com/MoralityLabAI/BPD/commit/9a1acb6325dc7fd857cddc153a1daaa7c8213be5","use":"source-dose-matched orientation controls"},
    {"name":"CATLOOP","ref":"2b7c1d6cf1e9c7cf20e54760d30a9eddefc1b381","url":"https://github.com/MoralityLabAI/LoopedTransformers/pull/456","use":"explicit per-visit identity and retained-state replay"},
    {"name":"SLT-BPD-03","ref":"d19d247b8d5da3501512d4ac1be633d1ef10911e","url":"https://github.com/MoralityLabAI/LoopedTransformers/pull/457","use":"separate immediate measurements from later outcomes; no adapter training"},
    {"name":"LoopScope03","ref":"68eb6f1c2cca99809e83142f6802c429decb6d3a","path":"mechinterp/loopscope03/scripts/conditional_refill.py","use":"projector/control precedent; no foreign-model weights used"},
    {"name":"Inkling routing gym","path":"research_gym/inkling_routing_01","use":"native cross-pass reader, matched coordinate and rescue probes"}]
mirror=read(out/"native/summary.json")
native={r["root_id"]:r["clean_top1_token_id"] for r in rows(out/"native/reader-all-arms.jsonl")}
squid={r["root"]:r["final_native_token_id"] for r in rows(out/"native/ram-mirror.jsonl")}
assert set(native)==set(squid) and len(native)==8
# This is the recorded public aggregate. No held-back question or per-root outcome is read here.
held=dict(source="research_gym/looped_lens_phase1/RESULTS.md",source_commit="e8b7a28cf7664146d7505d0c6b161f3d29604416",
    source_sha256=sha(phase/"RESULTS.md"),status="previously compared once after source freeze; aggregate transcribed",
    roots=72,incumbent=25,schedule_control=24,coda=28,paired_coda_vs_incumbent=dict(wins=7,losses=4,ties=61),
    paired_coda_vs_control=dict(wins=7,losses=3,ties=62),gain_vs_incumbent_pp=100*3/72,
    families_improved_vs_incumbent=3,multilingual_net=-2,holm_adjusted_p=0.6875,
    descriptive_95pct_bootstrap_pp=[-4.17,12.50],required_gain_pp=5,required_families=4,
    remaining_family_max_net_loss=1,rerun_this_sprint=False,
    local_freeze_commit="a06557e64f5a2826abed1cdd62e4bc7e521db403",
    historical_public_paired_receipt_git_blob="8a126631b037a749dc69a6fe37fa303bffb03e56")
assert held["gain_vs_incumbent_pp"]<held["required_gain_pp"] and held["families_improved_vs_incumbent"]<held["required_families"]
results=dict(decision="retain accepted incumbent",recorded_utc=datetime.now(timezone.utc).isoformat(),
    submission=status,submission_directory=str((out/"submission").resolve()),new_upload=False,public_release_approval_requested=False,
    rule_source="https://ndif.us/looped-lens-challenge/",rules=dict(last_submission_counts=True,
        official_final_weights=dict(public=0.2,organizer_held_out=0.8),official_runtime_minutes=60,sprint_limit_minutes=45,
        position="last",maximum_actual_visits=10,decision_only_visits=0,owner_approval_required_for_new_public_MIT_entry=True),
    arms=dict(A="official starter, byte-identical to the accepted incumbent entry's three Python scripts",
              B="registered local pass-aware coda",C="logit lens at B's visits"),
    live_public_comparison=live,held_back_public_local_record=held,official_final_heldout_score=None,
    handoff=dict(source_chat="https://chatgpt.com/c/6b121c4f-8528-83ec-b3dd-871540d1cbf5",
        original_file_links_located=["Looped_Lens_Phase1_Astra_Handoff.zip","ASTRA_LOOPED_LENS_PROMPT.md","LOOPED_LENS_RUNBOOK.md"],
        recovered_original_bytes=False,reason="Original links point into the preparation chat's remote workspace. Local and mounted Drive filename searches returned no match. Browser control was stopped.",
        used="hash-registered December 4 local reconstruction with the same published visit schedule",
        original_bank_byte_equivalence="unverified",protected_historical_cohorts_opened=False),
    qualification=dict(map_runtime=read(work/"deployment/runtime.json"),map="ndif-visit-map.json",tokenizers="tokenizer-parity.json",
        tokenizer_rows=82,ndif_immutable_server_revision="undisclosed",runs=qualified,
        reduced_width_forward_parity="one unittest passed; full 48-visit forward exactly unchanged by coda readouts",
        checks="distinct fixed visit labels, one designated final token, ordered complete IDs and ten ranked strings per readout"),
    source_sha256="source-hashes.json",native_diagnostics=dict(summary="native/summary.json",prompt_roots=8,
        pytorch_intervention_rows=96,squid_visit_pairs=72,final_vocabulary_width=200058,
        squid_peak_device_memory_MiB=mirror["physical_peak_device_memory_MiB"],
        clean_top1_cross_backend_agreement=sum(native[k]==squid[k] for k in native),cross_backend_by_root={k:dict(torch=native[k],squid=squid[k]) for k in native}),
    operational_failures=[
        "Initial status command in new workspace had no submit.py. Recovered official starter, then used configured local credential.",
        "Sandbox DNS initially blocked official status. Authenticated status succeeded with network permission.",
        "Full-device embedding preflight found 15.34 GiB free versus about 15.52 GiB required during loading. Native SQUID then succeeded with pinned host embeddings and resident experts.",
        "Sandbox blocked the exact matcher's Windows local asyncio socket. Replayed the same saved readouts with the official scorer outside that sandbox.",
        "The map probe's outer console hit a Windows encoding error after the NDIF process exited zero and wrote all 48 verified visits."
    ],source_inputs=source_refs)
write(out/"results.json",results)
source_hashes={"starter_commit":release["starter_commit"],"incumbent_release_commit":"086011ff6d274d49fb75850d08e7892c4d688ad0",
    "registration_sha256":sha(phase/"evidence/registration.json"),"local_arms":reg["arms"],
    "local_bank_sha256_from_registration":reg["data"],"native_gym":mirror["device"]["source_sha256"],
    "squid_binary":read(out/"native/squid-run.json")["binary_sha256"],"checkpoint_sha256":mirror["native_packed_shard_sha256"],
    "frozen_factor_sha256":mirror["fit_sha256"],"local_runner_scripts":{f.name:sha(f) for f in sorted(work.glob("*.py"))},
    "deliverables":{path:digest for path,digest in file_hashes(out).items() if path!="source-hashes.json" and not path.startswith("tournament/")}}
write(out/"source-hashes.json",source_hashes)
for path,digest in read(out/"source-hashes.json")["deliverables"].items():
    assert sha(out/path)==digest
print("Verified four release files, 48 actual visits, all live readouts, source hashes and native receipts.")
