"""Upload promoted DATA-OGRE-02 PEFT adapter to public Hugging Face repo.

Reads token from C:\\Users\\patri\\OneDrive\\Desktop\\hug.txt without ever printing or
committing it. Writes receipts/hf_upload_manifest.json with canonical copyable URIs.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
HUG_TOKEN_FILE = Path(r"C:\Users\patri\OneDrive\Desktop\hug.txt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--repo-id", default="AlephFunk/inkling-2-mini-data-ogre-02")
    ap.add_argument("--champion-name", required=True)
    args = ap.parse_args()

    token = HUG_TOKEN_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if "=" in token:
        token = token.split("=", 1)[1].strip()
    if not token:
        raise RuntimeError("Empty HF token in hug.txt")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)

    # Write a concise README.md inside adapter_dir before uploading
    st_path = args.adapter_dir / "adapter_model.safetensors"
    cfg_path = args.adapter_dir / "adapter_config.json"
    st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    readme = (
        f"# {args.repo_id}\n\n"
        f"Promoted **DATA-OGRE-02** LoRA adapter (`{args.champion_name}`) for `thinkingmachines/Inkling-2-Mini`, "
        f"trained at `$0.00` paid API spend on `thinkingmachines/Inkling-2-Mini:peft:65536:free`.\n\n"
        f"- **Rank:** `{cfg.get('r')}` | **Alpha:** `{cfg.get('lora_alpha')}`\n"
        f"- **`adapter_model.safetensors` bytes:** `{st_path.stat().st_size}`\n"
        f"- **`adapter_model.safetensors` SHA-256:** `{st_sha}`\n"
        f"- **Source & Benchmark:** `MoralityLabAI/BPD` branch `research/data-ogre-02-hillclimb` (`experiments/data_ogre_02/`)\n"
    )
    (args.adapter_dir / "README.md").write_text(readme, encoding="utf-8")

    commit_info = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(args.adapter_dir),
        commit_message=f"Upload DATA-OGRE-02 champion adapter ({args.champion_name})",
    )
    commit_oid = getattr(commit_info, "oid", None) or "main"
    manifest = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_id": args.repo_id,
        "visibility": "public",
        "champion_name": args.champion_name,
        "commit_oid": commit_oid,
        "repo_url": f"https://huggingface.co/{args.repo_id}",
        "tree_url": f"https://huggingface.co/{args.repo_id}/tree/{commit_oid}",
        "adapter_safetensors_url": f"https://huggingface.co/{args.repo_id}/blob/{commit_oid}/adapter_model.safetensors",
        "adapter_config_url": f"https://huggingface.co/{args.repo_id}/blob/{commit_oid}/adapter_config.json",
        "adapter_bytes": st_path.stat().st_size,
        "adapter_sha256": st_sha,
    }
    out_path = RECEIPTS_DIR / "hf_upload_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Uploaded public HF model: {manifest['tree_url']}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
