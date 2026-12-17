"""Upload DATA-OGRE-03 champion PEFT (`data-ogre-03-budgeted-grpo-r32`) to public Hugging Face.

Reads token from C:\\Users\\patri\\OneDrive\\Desktop\\hug.txt without ever printing or committing it.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

EXP03_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP03_DIR / "receipts"
ADAPTER_DIR = Path(r"C:\Users\patri\tools\data_ogre_03_exports\data-ogre-03-budgeted-grpo-r32")
HUG_TOKEN_FILE = Path(r"C:\Users\patri\OneDrive\Desktop\hug.txt")
REPO_ID = "AlephFunk/inkling-2-mini-data-ogre-03"
CHAMPION = "data-ogre-03-budgeted-grpo-r32"


def main() -> None:
    token = HUG_TOKEN_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if "=" in token:
        token = token.split("=", 1)[1].strip()
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)

    st_path = ADAPTER_DIR / "adapter_model.safetensors"
    cfg_path = ADAPTER_DIR / "adapter_config.json"
    st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    readme = (
        "---\n"
        "base_model: thinkingmachines/Inkling-2-Mini\n"
        "library_name: peft\n"
        "tags:\n"
        "  - lora\n"
        "  - grpo\n"
        "  - data-ogre\n"
        "---\n\n"
        f"# {REPO_ID}\n\n"
        f"**DATA-OGRE-03** champion LoRA adapter (`{CHAMPION}`) for `thinkingmachines/Inkling-2-Mini`, "
        "trained with **thinking-preserving budgeted multi-domain GRPO** (zero SFT, `$0.00` paid API spend) "
        "on `thinkingmachines/Inkling-2-Mini:peft:65536:free`.\n\n"
        "## Headline Verified Dual-Suite Results\n"
        "- **ResearchBench (`data-ogre-bench-v1`):** Sealed Holdout `1.0000` (6/6, `+0.3750` vs untuned), "
        "Dev `0.7500` @ 1024 tok (`0.8750` / 17/18 @ 2048 tok Track A), Track B `1.000/1.000`, Track C `1.000/1.000`, "
        "Blinded position-swapped A/B `0.583` (0 losses) vs both untuned & `data-ogre-01-response`.\n"
        "- **6 Non-Homebrew Public Benchmarks (`n=40` each, `240` items, 0% train/eval overlap verified):**\n"
        "  - **6-Bench Macro:** `81.67%` (`+3.75%` vs untuned `77.92%`, `+2.92%` vs `data-ogre-01` `78.75%`, `+14.59%` vs `data-ogre-02` `67.08%`)\n"
        "  - **4-Core Macro:** `85.00%` (`+4.37%` vs untuned `80.63%`, `+9.38%` vs `data-ogre-02` `75.62%`)\n"
        "  - `HumanEval`: `82.5%` | `MBPP-Sanitized`: `77.5%` | `MATH-500`: `87.5%` (`+30.0%` vs `data-ogre-02`) | "
        "`TheoremQA`: `72.5%` (`+37.5%` vs `data-ogre-02`) | `MMLU-Pro STEM`: `77.5%` | `ARC-Challenge`: `92.5%`\n\n"
        f"- **Rank:** `{cfg.get('r')}` | **Alpha:** `{cfg.get('lora_alpha')}`\n"
        f"- **`adapter_model.safetensors` bytes:** `{st_path.stat().st_size}`\n"
        f"- **`adapter_model.safetensors` SHA-256:** `{st_sha}`\n"
        "- **Source & Receipts:** `MoralityLabAI/BPD` branch `research/data-ogre-03-hillclimb` (`experiments/data_ogre_03/`)\n"
    )
    (ADAPTER_DIR / "README.md").write_text(readme, encoding="utf-8")

    commit_info = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(ADAPTER_DIR),
        commit_message=f"Upload DATA-OGRE-03 champion adapter ({CHAMPION})",
    )
    commit_oid = getattr(commit_info, "oid", None) or "main"
    manifest = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_id": REPO_ID,
        "visibility": "public",
        "champion_name": CHAMPION,
        "commit_oid": commit_oid,
        "repo_url": f"https://huggingface.co/{REPO_ID}",
        "tree_url": f"https://huggingface.co/{REPO_ID}/tree/{commit_oid}",
        "adapter_safetensors_url": f"https://huggingface.co/{REPO_ID}/blob/{commit_oid}/adapter_model.safetensors",
        "adapter_config_url": f"https://huggingface.co/{REPO_ID}/blob/{commit_oid}/adapter_config.json",
        "adapter_bytes": st_path.stat().st_size,
        "adapter_sha256": st_sha,
    }
    out_path = RECEIPTS_DIR / "hf_upload_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Uploaded public HF model: {manifest['tree_url']}")


if __name__ == "__main__":
    main()
