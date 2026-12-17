"""Run resident NVFP4 inference and sample physical GPU memory for the same eight gym prompts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np

def wsl(path):
    native = Path(path).resolve()
    return "/mnt/" + native.drive[0].lower() + "/" + "/".join(native.parts[1:])

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

parser = argparse.ArgumentParser()
parser.add_argument("previous",type=Path)
parser.add_argument("out",type=Path)
parser.add_argument("--host-embedding",action="store_true")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True,exist_ok=False)
pilot = Path(__file__).parent/"native-pilot"
roots = list(json.loads((pilot/"plan.json").read_bytes())["root_prompts"])
prompts = [np.load(pilot/f"vectors_{root}.npz")["input_ids"].tolist() for root in roots]
(out/"tokens").write_text("".join(",".join(map(str,ids))+"\n" for ids in prompts),encoding="ascii")
binary = args.previous/"work/squid-batch-build/bin/squid5090"
identity = json.loads((args.previous/"work/squid-behavior/identity.json").read_bytes())
assert sha(binary)==identity["binary_sha256"]
command = ["wsl.exe","-d","Ubuntu-24.04","-u","root","--","env",
           "-u","SQUID_OVERLAY","-u","SQUID_EXPERT_TRACE","LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib",
           "SQUID_LENS_TRACE="+wsl(out/"activations.lens"),wsl(binary),"batch-generate","/opt/squid5080/model",
           "--tokens-file",wsl(out/"tokens"),"--mode","nvfp4","--embed-host" if args.host_embedding else "--embed-device","--ctx","1024",
           "--kv","fp8","--mtp","0","--temp","0","--seed","7124","--max-tokens","1"]
(out/"run.json").write_text(json.dumps(dict(command=command,roots=roots,binary_sha256=sha(binary),
    model_sha256_prior=identity["model_sha256"],tokens_sha256=sha(out/"tokens")),indent=2))
start=time.monotonic()
with (out/"process.log").open("wb") as log, (out/"device.csv").open("w",encoding="ascii") as telemetry:
    telemetry.write("seconds,index,name,memory_used_MiB,memory_total_MiB,utilization_pct\n")
    with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT) as run:
        while run.poll() is None:
            query = subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits"],capture_output=True,text=True)
            if query.returncode==0:
                telemetry.write(f"{time.monotonic()-start:.3f},"+query.stdout.strip()+"\n")
                telemetry.flush()
            time.sleep(.5)
        code = run.returncode
receipt = dict(exit_code=code,seconds=time.monotonic()-start,log_sha256=sha(out/"process.log"))
if (out/"activations.lens").is_file():
    receipt["trace_sha256"]=sha(out/"activations.lens")
(out/"runtime.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
raise SystemExit(code)
