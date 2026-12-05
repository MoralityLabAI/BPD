import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sprint = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "work/squid-nvfp4/run.json").is_file()
)
work = sprint / "work/gpu-contenders"
base = sprint / "work/squid-nvfp4"
old = sprint.parent.parent / "2026-12-04/deadline-saturday-dec-5-7-59"
config = json.loads((base / "run.json").read_bytes())
tokenizer_path = Path("C:/models/inkling-2-mini/tokenizer.json")
tokenizer_sha256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def wsl(path):
    native = Path(path).resolve()
    return "/mnt/" + native.drive[0].lower() + "/" + "/".join(native.parts[1:])

overlays = {
    "learned": old / "outputs/squid-site17/site17-learned.safetensors",
    "svd": old / "work/squid-live/svd.safetensors",
    "sham": work / "sham.safetensors",
    "bpd-static": work / "bpd-static.safetensors",
    "bpd-static-sham": work / "bpd-static-sham.safetensors",
    "dense-repeat": None,
    "calendar-32": work / "calendar-32.safetensors",
    "calendar-32-sham": work / "calendar-32-sham.safetensors",
    "cl01-32": work / "cl01-32.safetensors",
    "cl01-32-sham": work / "cl01-32-sham.safetensors",
}

def main(arms):
    binary = old / "work/squid-batch-build/bin/squid5090"
    assert sha(binary) == config["binary_sha256"]
    assert sha(base / "tokens") == config["tokens_sha256"]
    for arm in arms:
        overlay = overlays[arm]
        raw = work / f"{arm}.lens"
        cmd = config["command"].copy()
        env_end = next(i for i,v in enumerate(cmd) if v.startswith("SQUID_LENS_TRACE="))
        cmd[env_end] = "SQUID_LENS_TRACE=" + wsl(raw)
        if overlay is not None:
            cmd.insert(env_end + 1, "SQUID_OVERLAY=" + wsl(overlay))
        receipt = dict(arm=arm, command=cmd, input_sha256=sha(base / "tokens"),
                       executable_sha256=config["binary_sha256"], model_sha256=config["model_sha256_prior"],
                       overlay_sha256=sha(overlay) if overlay else None)
        log_path = work / f"{arm}.log"
        stats_path = work / f"{arm}.csv"
        begin = time.monotonic()
        print("starting", arm, flush=True)
        with log_path.open("xb") as log, stats_path.open("x", encoding="ascii") as stats:
            stats.write("seconds,index,name,memory_used_MiB,memory_total_MiB,utilization_pct\n")
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as worker:
                while worker.poll() is None:
                    query = subprocess.run(
                        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True)
                    if query.returncode == 0:
                        stats.write(f"{time.monotonic()-begin:.3f}," + query.stdout.strip() + "\n")
                        stats.flush()
                    time.sleep(0.5)
                code = worker.returncode
        receipt.update(exit_code=code, seconds=time.monotonic()-begin, log_sha256=sha(log_path),
                       telemetry_sha256=sha(stats_path), trace_sha256=sha(raw) if raw.exists() else None)
        (work / f"{arm}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt), flush=True)
        if code:
            raise SystemExit(code)



if __name__ == "__main__":
    main(sys.argv[1:])
