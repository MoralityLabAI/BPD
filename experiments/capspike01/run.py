"""Opt-in free-only Tinker RL and local handoff. SDK calls need a live smoke."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

import gym


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample_group(tinker, sampler, renderer, record, count, effort, max_tokens):
    inp = renderer.build_generation_prompt([{"role": "user", "content": gym.prompt(record)}], effort=effort)
    ids = inp.to_ints()
    if len(ids) + max_tokens > 65536:
        raise ValueError("context window exceeded")
    seqs = sampler.sample(prompt=inp, num_samples=count, sampling_params=tinker.SamplingParams(
        max_tokens=max_tokens, temperature=0.7, stop=renderer.get_stop_sequences())).result().sequences
    if len(seqs) != count:
        raise RuntimeError("missing rollout")
    rows = []
    for seq in seqs:
        try:
            message, _ = renderer.parse_response(seq.tokens)
            answer = message.get("content", "")
            if not isinstance(answer, str):
                answer = ""
        except (ValueError, TypeError, AttributeError):
            answer = ""
        completed = seq.stop_reason == "stop"
        rows.append({"answer": answer, "reward": gym.grade(record, answer, completed),
                     "stop_reason": seq.stop_reason, "input_tokens": len(ids), "output_tokens": len(seq.tokens)})
    return ids, seqs, rows


def evaluate(tinker, sampler, renderer, args, stage, out):
    for split in ("dev", "transfer"):
        for i in range(args.eval_roots):
            record = gym.make_task(split, i)
            _, _, rows = sample_group(tinker, sampler, renderer, record, 1, args.effort, args.max_tokens)
            append(out / "eval.jsonl", {"stage": stage, "root": record["root"], "task_sha256": record["task_sha256"], **rows[0]})


def execute(args):
    gym.require_free(args.model)
    if not args.execute_free or not args.free_storage_checked:
        raise SystemExit("requires --execute-free and --free-storage-checked; verify free storage in console")
    if not os.getenv("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY missing")
    if not (1 <= args.rounds <= 30 and 1 <= args.batch <= 32 and 2 <= args.samples <= 4
            and 1 <= args.eval_roots <= 96 and 0 <= args.effort < 1 and 64 <= args.max_tokens <= 8192):
        raise SystemExit("outside registered development budget")
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k not in ("out", "execute_free", "free_storage_checked")}
    config.update(python=platform.python_version(), tinker=importlib.metadata.version("tinker"),
                  cookbook=importlib.metadata.version("tinker-cookbook"),
                  source_sha256={name: file_hash(Path(__file__).with_name(name)) for name in ("gym.py", "run.py")})
    write_json(out / "config.json", config)
    svc = tinker.ServiceClient(display_name="CAPSPIKE-01")
    client = svc.create_lora_training_client(base_model=gym.FREE_MODEL, rank=32).result()
    renderer = get_renderer(model_info.get_recommended_renderer_name(gym.FREE_MODEL), client.get_tokenizer())
    base = svc.create_sampling_client(base_model=gym.FREE_MODEL).result()
    evaluate(tinker, base, renderer, args, "base_api", out)
    updates = 0
    for step in range(args.rounds):
        sampler = client.save_weights_and_get_sampling_client().result()
        batch = []
        mixed = 0
        for j in range(args.batch):
            record = gym.make_task("train", step*args.batch + j)
            ids, seqs, rows = sample_group(tinker, sampler, renderer, record, args.samples, args.effort, args.max_tokens)
            adv = gym.advantages([r["reward"] for r in rows])
            for seq, row, a in zip(seqs, rows, adv, strict=True):
                append(out / "train.jsonl", {"step": step, "root": record["root"], "task_sha256": record["task_sha256"], **row, "advantage": a})
                example = gym.distill_record(record, row["answer"], f"api-step-{step}", row["stop_reason"] == "stop")
                if example is not None:
                    append(out / "verified_sft.jsonl", example)
                if a:
                    x, arrays = gym.rl_arrays(ids, seq.tokens, seq.logprobs, a)
                    batch.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(x), loss_fn_inputs=arrays))
            mixed += int(any(adv))
        if batch:
            client.forward_backward(batch, "importance_sampling").result()
            client.optim_step(tinker.AdamParams(learning_rate=5e-5)).result()
            updates += 1
        append(out / "steps.jsonl", {"step": step, "mixed_groups": mixed, "training_rows": len(batch), "updates": updates})
        if (step + 1) % 5 == 0 or step + 1 == args.rounds:
            ck = client.save_state(f"capspike-step-{step+1}", ttl_seconds=7*86400).result()
            append(out / "checkpoints.jsonl", {"step": step+1, "path": ck.path})
    tuned = client.save_weights_and_get_sampling_client().result()
    evaluate(tinker, tuned, renderer, args, "tuned_api", out)
    if updates:
        export = client.save_weights_external("capspike-final").result()
        write_json(out / "export.json", {"model": gym.FREE_MODEL, "path": export.path, "updates": updates})
    write_json(out / "done.json", {"updates": updates, "exported": bool(updates)})


def local_tasks(split, count):
    if not 1 <= count <= gym.SPLITS[split]:
        raise ValueError("count outside registered split")
    for i in range(count):
        r = gym.make_task(split, i)
        yield {"root": r["root"], "task_sha256": r["task_sha256"], "prompt": gym.prompt(r)}


def score_local(path, split, count):
    expected = {x["root"]: x for x in local_tasks(split, count)}
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        root = row["root"]
        if root in rows or root not in expected or row["task_sha256"] != expected[root]["task_sha256"]:
            raise ValueError("duplicate, foreign or altered root")
        rows[root] = row
    if rows.keys() != expected.keys():
        raise ValueError("incomplete paired cohort")
    return [{"root": root, "reward": gym.grade(gym.make_task(split, i), rows[root]["answer"], rows[root].get("completed") is True)}
            for i, root in enumerate(expected)]


def export_manifest(directory):
    root = Path(directory).resolve()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in files):
        raise ValueError("unsafe export")
    if not any(p.name == "adapter_model.safetensors" for p in files):
        raise ValueError("missing expected adapter weights")
    return {"files": [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": file_hash(p)} for p in files]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("train")
    r.add_argument("--model", default=gym.FREE_MODEL)
    r.add_argument("--out", required=True)
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--samples", type=int, default=4)
    r.add_argument("--eval-roots", type=int, default=8)
    r.add_argument("--effort", type=float, default=.3)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--execute-free", action="store_true")
    r.add_argument("--free-storage-checked", action="store_true")
    for name in ("tasks", "score"):
        s = sub.add_parser(name)
        s.add_argument("--split", choices=("dev", "transfer"), required=True)
        s.add_argument("--count", type=int, required=True)
        if name == "score":
            s.add_argument("--input", required=True)
    s = sub.add_parser("manifest")
    s.add_argument("--directory", required=True)
    args = p.parse_args()
    if args.cmd == "train":
        execute(args)
    elif args.cmd == "tasks":
        for x in local_tasks(args.split, args.count): print(json.dumps(x))
    elif args.cmd == "score":
        rows = score_local(args.input, args.split, args.count)
        print(json.dumps({"n": len(rows), "accuracy": sum(r["reward"] for r in rows)/len(rows), "rows": rows}))
    else:
        print(json.dumps(export_manifest(args.directory), indent=2))


if __name__ == "__main__":
    main()
