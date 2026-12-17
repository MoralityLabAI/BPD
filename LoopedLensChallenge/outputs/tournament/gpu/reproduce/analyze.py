"""Pair native SQUID outcomes by prompt and mirror the query operators on the clean capture."""
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer

from run import base, config, old, overlays, sha, sprint, tokenizer_path, tokenizer_sha256, work

sys.path.insert(0, str(old / "outputs/SQUID/tools"))
import lens_trace

name = "model.llm.layers.17.attn.wq_du.weight"
out = sprint / "outputs/tournament/gpu"
out.mkdir(parents=True, exist_ok=True)

def read_trace(path, ids):
    with path.open("rb") as stream:
        assert stream.read(8) == lens_trace.MAGIC
        captures = []
        for i, row in enumerate(ids, 1):
            record = lens_trace.read_record(stream, row)
            assert record["sequence"] == i
            end = stream.tell()
            stream.seek(record["payload_offset"])
            states = {}
            for visit in lens_trace.VISITS:
                residual = np.frombuffer(stream.read(2304 * 4), "<f4")
                query = np.frombuffer(stream.read(2304 * 2), "<f2").astype(np.float32)
                states[visit] = (residual, query)
            logits = np.frombuffer(stream.read(lens_trace.VOCAB * 4), "<f4").astype(np.float64)
            assert stream.tell() == end
            scale = np.logaddexp.reduce(logits)
            assert math.isclose(record["logprob"], logits[record["token"]]-scale, abs_tol=1e-9)
            captures.append((record, logits-scale, states))
        assert stream.read() == b""
    return captures

def csv_peak(path):
    with path.open() as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        peaks = []
        for row in reader:
            field = "memory_used_MiB" if "memory_used_MiB" in row else "memory.used [MiB]"
            if row.get(field) and row[field].strip().split()[0].isdigit():
                peaks.append(int(row[field].strip().split()[0]))
        assert peaks
        return max(peaks)

def read_native():
    model = Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors")
    with model.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        m = json.loads(stream.read(n))[name]
        assert m["dtype"] == "BF16" and m["shape"] == [3072, 2304]
        a, b = m["data_offsets"]
        stream.seek(8+n+a)
        dense_u16 = np.frombuffer(stream.read(b-a), "<u2")
    return (dense_u16.astype(np.uint32) << 16).view(np.float32).reshape(m["shape"])

def write_report(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)

assert sha(base / "tokens") == config["tokens_sha256"]
root_names = config["roots"]
prompts = json.loads((sprint / "work/native-pilot/plan.json").read_bytes())["root_prompts"]
ids = [list(map(int, row.split(","))) for row in (base / "tokens").read_text().splitlines()]
assert len(ids) == len(root_names) == 8
assert sha(tokenizer_path) == tokenizer_sha256
tokenizer = Tokenizer.from_file(str(tokenizer_path))
assert ids == [tokenizer.encode(prompts[root], add_special_tokens=False).ids for root in root_names]
token_text = {}
native = read_native()
clean = read_trace(base / "activations.lens", ids)
arms = ["dense", *overlays]
rows = []
arm_stats = {}
previous = json.loads((base / "runtime.json").read_bytes())
assert sha(base / "activations.lens") == previous["trace_sha256"]
assert sha(base / "process.log") == previous["log_sha256"]
for arm in arms:
    if arm == "dense":
        arm_path = base / "activations.lens"
        logs = base / "process.log"
        device = base / "device.csv"
        receipt = dict(previous, command=config["command"], overlay_sha256=None)
        capture = clean
    else:
        arm_path = work / f"{arm}.lens"
        logs = work / f"{arm}.log"
        device = work / f"{arm}.csv"
        if not logs.exists():
            continue
        if arm == "learned":
            if len(re.findall(r"^TOKENS:", logs.read_text(), re.M)) != 8:
                continue
            device = work / "learned-device.csv"
            cmd = config["command"].copy()
            i = next(i for i, value in enumerate(cmd) if value.startswith("SQUID_LENS_TRACE="))
            cmd[i] = cmd[i].replace("squid-nvfp4/activations.lens", "gpu-contenders/learned.lens")
            from run import wsl
            cmd.insert(i+1, "SQUID_OVERLAY=" + wsl(overlays[arm]))
            receipt = dict(command=cmd, overlay_sha256=sha(overlays[arm]), exit_code=0,
                           note="Initial standalone invocation; GPU telemetry covers the latter part of this run. Loader and per-root times are in the log.")
        else:
            run_log = work / f"{arm}.json"
            if not run_log.exists():
                continue
            receipt = json.loads(run_log.read_bytes())
            assert receipt["exit_code"] == 0 and receipt["trace_sha256"] == sha(arm_path)
            assert receipt["log_sha256"] == sha(logs) and receipt["telemetry_sha256"] == sha(device)
        capture = read_trace(arm_path, ids)
    overlay = overlays.get(arm)
    process_log = logs.read_text()
    assert re.findall(r"overlay tensors used: (\d+)", process_log) == [str(int(overlay is not None))]
    assert [int(token) for token in re.findall(r"^TOKENS:\s+(\d+)", process_log, re.M)] == [
        record["token"] for record, _, _ in capture
    ]
    timing = re.findall(r"^\[batch\] row=(\d+) prompt=(\d+) gen=1 prefill=([.\d]+)ms", process_log, re.M)
    assert [int(i) for i, _, _ in timing] == list(range(8))
    assert [int(length) for _, length, _ in timing] == list(map(len, ids))
    load_seconds = float(re.search(r"Loaded mode=nvfp4 in ([.\d]+)s", process_log)[1])
    prefill_ms = [float(value) for _, _, value in timing]
    weight = native if overlay is None else load_file(overlay)[name].float().numpy()
    query_delta = weight - native
    rows_here = []
    for root, token_ids, elapsed, (rec, scores, states), (ref, ref_scores, ref_states) in zip(
            root_names, ids, prefill_ms, capture, clean, strict=True):
        assert rec["prompt_ids_sha256"] == ref["prompt_ids_sha256"]
        reference = ref["token"]
        for token_id in (reference, rec["token"]):
            if token_id not in token_text:
                token_text[token_id] = tokenizer.decode([token_id], skip_special_tokens=False)
        mirror = {}
        for visit in (17, 29, 41):
            dense_resid, dense_input = ref_states[visit]
            arm_resid, arm_input = states[visit]
            mirror[str(visit)] = dict(
                clean_clamped_query_delta_l2=float(np.linalg.norm(query_delta @ dense_input)),
                dense_query_l2=float(np.linalg.norm(native @ dense_input)),
                actual_input_delta_l2=float(np.linalg.norm(arm_input-dense_input)),
                actual_residual_delta_l2=float(np.linalg.norm(arm_resid-dense_resid)),
            )
        rows_here.append(dict(root=root, prompt=prompts[root], arm=arm, input_ids=token_ids,
            input_ids_sha256=rec["prompt_ids_sha256"], native_payload_sha256=rec["payload_sha256"],
            prefill_ms=elapsed,
            token=rec["token"], token_text=token_text[rec["token"]], top_token_logprob=rec["logprob"],
            clean_reference_token=reference, clean_reference_token_text=token_text[reference],
            clean_reference_logprob=float(scores[reference]), clean_baseline_logprob=float(ref_scores[reference]),
            clean_reference_logprob_delta=float(scores[reference]-ref_scores[reference]),
            top1_flip=rec["token"]!=reference, query_mirror=mirror))
    rows.extend(rows_here)
    shutil.copyfile(logs, out / f"{arm}.log")
    shutil.copyfile(device, out / f"{arm}-device.csv")
    arm_stats[arm] = dict(
        independent_roots=len(rows_here),
        top1_flips=sum(row["top1_flip"] for row in rows_here),
        mean_clean_reference_logprob_delta=float(np.mean([r["clean_reference_logprob_delta"] for r in rows_here])),
        median_clean_reference_logprob_delta=float(np.median([r["clean_reference_logprob_delta"] for r in rows_here])),
        mean_clean_clamped_query_delta_l2={
            str(visit): float(np.mean([r["query_mirror"][str(visit)]["clean_clamped_query_delta_l2"]
                                      for r in rows_here]))
            for visit in (17, 29, 41)
        },
        model_load_seconds=load_seconds,
        mean_prefill_ms=float(np.mean(prefill_ms)),
        peak_gpu_MiB=csv_peak(device), delta_frobenius=float(np.linalg.norm(query_delta)),
        trace_sha256=sha(arm_path), log_sha256=sha(logs), telemetry_sha256=sha(device),
        overlay_tensors_loaded=int(overlay is not None), **{
            k:v for k,v in receipt.items()
            if k not in ("trace_sha256","log_sha256","telemetry_sha256")
        })

shams = {}
for edited, sham in (("learned", "sham"), ("bpd-static", "bpd-static-sham"),
                     ("calendar-32", "calendar-32-sham"), ("cl01-32", "cl01-32-sham")):
    if sham not in arm_stats:
        continue
    active = {(r["arm"], r["root"]): r for r in rows}
    doses = []
    for root in root_names:
        target = active[edited, root]["query_mirror"]
        control = active[sham, root]["query_mirror"]
        for visit in target:
            a = target[visit]["clean_clamped_query_delta_l2"]
            b = control[visit]["clean_clamped_query_delta_l2"]
            doses.append(abs(a-b)/a)
    contrasts = [
        active[edited, root]["clean_reference_logprob"]-active[sham, root]["clean_reference_logprob"]
        for root in root_names
    ]
    shams[edited] = dict(
        maximum_relative_query_dose_mismatch=max(doses),
        mean_relative_query_dose_mismatch=float(np.mean(doses)),
        mean_paired_logprob_edit_minus_sham=float(np.mean(contrasts)),
        roots_higher_than_sham=sum(delta > 0 for delta in contrasts),
        roots_lower_than_sham=sum(delta < 0 for delta in contrasts),
    )

write_report(out / "paired.jsonl", "".join(json.dumps(row, allow_nan=False)+"\n" for row in rows))
if "dense-repeat" in arm_stats:
    assert arm_stats["dense-repeat"]["top1_flips"] == 0
    comparison = [row for row in rows if row["arm"] == "dense-repeat"]
    dense_payloads = {row["root"]: row["native_payload_sha256"] for row in rows if row["arm"] == "dense"}
    parity = dict(
        bitwise_payload_match_roots=sum(row["native_payload_sha256"] == dense_payloads[row["root"]]
                                        for row in comparison),
        maximum_absolute_clean_reference_logprob_delta=max(
            abs(row["clean_reference_logprob_delta"]) for row in comparison
        ),
    )
else:
    parity = None
summary = dict(paid_compute_usd=0, scope="Eight paired public development prompts; descriptive behavior relative to the dense model",
               query_mirror="CPU RAM FP32 multiplication of BF16 checkpoint and overlay tensors, clamped to FP16 clean native inputs",
               physical_site=17, loop_visits=[17, 29, 41], tokens_sha256=config["tokens_sha256"],
               tokenizer_sha256=tokenizer_sha256,
               lens_trace_parser_sha256=sha(Path(lens_trace.__file__)),
               analysis_source_sha256=sha(Path(__file__)),
               preparation_source_sha256=sha(Path(__file__).with_name("prepare.py")),
               executable_sha256=config["binary_sha256"], checkpoint_sha256=config["model_sha256_prior"],
               checkpoint_resolved_wsl_path="/mnt/d/models/inkling-2-mini/model-00001-of-00001.safetensors",
               arm_stats=arm_stats, matched_sham_checks=shams, dense_repeat_parity=parity,
               source=json.loads((work / "preparation.json").read_bytes()))
write_report(out / "summary.json", json.dumps(summary, indent=2, allow_nan=False)+"\n")
print(json.dumps({k:[v["top1_flips"],v["mean_clean_reference_logprob_delta"]] for k,v in arm_stats.items()}))

