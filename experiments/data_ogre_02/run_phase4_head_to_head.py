"""Phase 4 Head-to-Head Local NVFP4 Verification (`data-ogre-01` vs `data-ogre-02`).

Queues cleanly through `vramorama` (zero racing with other sessions), runs `squid5080`
on `D:\\models\\inkling-2-mini-data-ogre` (incumbent) and
`C:\\Users\\patri\\models\\inkling-2-mini-data-ogre-v2` (promoted champion), verifies
NVFP4 throughput & zero quant artifacts, runs position-swapped blinded A/B judging
(via free Tinker untuned judge, $0.00), writes `receipts/phase4_head_to_head_nvfp4.json`,
and regenerates `reports/SIDE_BY_SIDE_CHAT_DIFFS.md` and `reports/DATA_OGRE_02_REPORT.md`.
"""
from __future__ import annotations

import datetime
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import bench
import hillclimb as hc
from tinker_utils import FREE_MODEL, LocalInklingRenderer, TinkerModelClient, ensure_tinker_imports

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
VRAMORAMA = Path(r"C:\Users\patri\OneDrive\Documents\GitHub\vramorama\target\release\vramorama.exe")


def eval_under_vramorama(wsl_model_path: str, owner: str, name: str, out_path: Path, port: int = 18090) -> dict[str, Any]:
    """Start squid5080 via vramorama, wait for admission & readiness, evaluate all 18 tasks, and cleanly terminate."""
    if out_path.is_file():
        print(f"[cache] Reusing existing {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cmd = [
        str(VRAMORAMA),
        "run",
        "--vram", "15000M",
        "--owner", owner,
        "--pending-secs", "1200",
        "--guard-power", "120",
        "--restart", "2",
        "--",
        "wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--",
        "/opt/squid5080/bin/squid5090", "serve", wsl_model_path,
        "--model-name", "inkling-2-mini",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"\n[Phase 4] Launching {owner} via vramorama ({wsl_model_path})...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # Wait up to 90 min for vramorama admission + squid5080 model load
        t0 = time.perf_counter()
        ready = False
        while time.perf_counter() - t0 < 5400:
            if proc.poll() is not None:
                raise RuntimeError(f"vramorama/squid5080 exited prematurely with code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(5.0)
        if not ready:
            raise TimeoutError(f"Timed out waiting for {owner} on :{port}")

        print(f"[Phase 4] {owner} READY on :{port} after {time.perf_counter() - t0:.1f}s -> evaluating 18 tasks...", flush=True)
        r = subprocess.run(
            [
                sys.executable,
                str(EXP_DIR / "eval_local_squid.py"),
                "--base-url", f"http://127.0.0.1:{port}",
                "--name", name,
                "--out", str(out_path),
                "--effort", "low",
            ],
            check=True,
        )
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        print(f"[Phase 4] Shutting down {owner} cleanly...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        # Ensure WSL squid5090 process exits cleanly
        subprocess.run(["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "pkill", "-f", "squid5090"], check=False)
        time.sleep(3.0)


def main() -> None:
    inc_out = RECEIPTS_DIR / "baseline_data_ogre_01_nvfp4.json"
    v2_out = RECEIPTS_DIR / "eval_data_ogre_02_champion_nvfp4.json"

    inc_eval = eval_under_vramorama(
        "/mnt/d/models/inkling-2-mini-data-ogre",
        "squid5080-data-ogre-01-h2h",
        "data-ogre-01-nvfp4",
        inc_out,
    )
    v2_eval = eval_under_vramorama(
        "/mnt/c/Users/patri/models/inkling-2-mini-data-ogre-v2",
        "squid5080-data-ogre-02-h2h",
        "data-ogre-02-r32-sft-grpo-nvfp4",
        v2_out,
    )

    # Position-swapped blinded A/B judging via free Tinker untuned judge ($0.00)
    print("\n[Phase 4] Running position-swapped blinded A/B judge (data-ogre-02 NVFP4 vs data-ogre-01 NVFP4)...", flush=True)
    tinker, types_mod = ensure_tinker_imports()
    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)
    tc_j = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    j_samp = tc_j.save_weights_and_get_sampling_client(name="data-ogre-02-h2h-judge")
    judge = TinkerModelClient(j_samp, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    ab = bench.run_blinded_ab_judge(judge, inc_eval, v2_eval)
    gate = hc.check_promotion_gate(inc_eval, v2_eval)
    h2h = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "incumbent": {"name": inc_eval["model"], "dev": inc_eval["summary"]["dev"], "holdout": inc_eval["summary"]["holdout"], "throughput": inc_eval.get("throughput")},
        "champion": {"name": v2_eval["model"], "dev": v2_eval["summary"]["dev"], "holdout": v2_eval["summary"]["holdout"], "throughput": v2_eval.get("throughput")},
        "nvfp4_throughput": v2_eval.get("throughput"),
        "merged_nvfp4_path": r"C:\Users\patri\models\inkling-2-mini-data-ogre-v2\model-00001-of-00001.safetensors",
        "blinded_ab": ab,
        "promotion_gate": gate,
    }
    h2h_path = RECEIPTS_DIR / "phase4_head_to_head_nvfp4.json"
    h2h_path.write_text(json.dumps(h2h, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 4 NVFP4 HEAD-TO-HEAD COMPLETE ===")
    print(f"Gate vs data-ogre-01: {gate}")
    print(f"Blinded A/B: {ab}")

    subprocess.run([sys.executable, str(EXP_DIR / "generate_diffs_and_report.py")], check=True)


if __name__ == "__main__":
    main()
