"""Opt-in free-only Tinker RL and local handoff with resumable checkpoints and zero-spend guards."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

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


def is_retryable_error(exc):
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
        return False
    tokens = ("rate", "429", "timeout", "timed out", "temporar", "502", "503", "504",
              "500", "connection", "reset", "overloaded", "unavailable", "try again")
    return any(t in name or t in msg for t in tokens)


def call_with_retry(fn, *, label="tinker_call", max_attempts=8, base_delay=3.0, max_delay=90.0):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not is_retryable_error(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
            print(f"[retry {attempt}/{max_attempts}] {label} failed ({type(exc).__name__}: {exc}); sleeping {delay:.1f}s",
                  file=sys.stderr, flush=True)
            time.sleep(delay)
    raise last_exc


def extract_text_and_thinking(message):
    """Extract final assistant text (excluding thinking parts) and thinking char count."""
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, str):
        return content, 0
    if isinstance(content, list):
        text_parts = []
        thinking_chars = 0
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif ptype == "thinking" and isinstance(part.get("thinking"), str):
                thinking_chars += len(part["thinking"])
        return "".join(text_parts), thinking_chars
    return "", 0


def parse_sequence(renderer, tokens):
    """Parse sampled tokens with TML/cookbook renderer, extracting final text safely."""
    try:
        message, termination = renderer.parse_response(tokens)
        term_str = getattr(termination, "value", str(termination))
        answer, thinking_chars = extract_text_and_thinking(message)
        return answer, thinking_chars, term_str
    except (ValueError, TypeError, AttributeError):
        return "", 0, "parse_error"


def check_free_tier_and_storage(tinker, model):
    """Verify strictly free model eligibility and $0/GB-month checkpoint storage plan."""
    gym.require_free(model)
    rest = tinker.RestClient()
    caps = call_with_retry(lambda: rest.get_server_capabilities().result(), label="get_server_capabilities")
    matched = [m for m in caps.supported_models if getattr(m, "model_name", None) == model]
    if not matched or not matched[0].trainable or not matched[0].sampleable:
        raise RuntimeError(f"Free model {model!r} is not both trainable and sampleable on server")

    admin_cls = getattr(tinker, "AdminClient", None)
    admin = admin_cls() if admin_cls is not None else rest
    storage = call_with_retry(
        lambda: admin.get_current_checkpoint_storage_usage().result(),
        label="get_current_checkpoint_storage_usage",
    )
    rate = float(getattr(storage, "effective_rate_usd_per_gigabyte_month", -1.0))
    items = getattr(storage, "data", []) or []
    est_cost = sum(float(getattr(item, "estimated_monthly_cost_usd", 0.0) or 0.0) for item in items)
    ckpt_count = sum(int(getattr(item, "checkpoint_count", 0) or 0) for item in items)
    size_bytes = sum(int(getattr(item, "size_bytes", 0) or 0) for item in items)
    if rate != 0.0 or est_cost != 0.0:
        raise RuntimeError(
            f"Refusing paid checkpoint storage: rate={rate} USD/GB-mo, est_cost={est_cost} USD/mo"
        )

    today = datetime.date.today()
    start = (today - datetime.timedelta(days=1)).isoformat()
    end = (today + datetime.timedelta(days=1)).isoformat()
    billing = call_with_retry(
        lambda: admin.get_billing_usage(start, end).result(),
        label="get_billing_usage",
    )
    billing_events = getattr(billing, "data", []) or []
    window_cost_usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in billing_events)
    return {
        "model": model,
        "max_context_length": int(matched[0].max_context_length),
        "trainable": bool(matched[0].trainable),
        "sampleable": bool(matched[0].sampleable),
        "storage_rate_usd_per_gb_month": rate,
        "storage_estimated_monthly_cost_usd": est_cost,
        "checkpoint_count": ckpt_count,
        "storage_bytes": size_bytes,
        "billing_window_start": start,
        "billing_window_end": end,
        "billing_window_cost_usd": window_cost_usd,
    }


def sample_batch(tinker, sampler, renderer, records, count, effort, max_tokens,
                 temperature=0.7, concurrency=8, grade_fn=None, prompt_fn=None):
    """Sample a list of task records with bounded async concurrency and retry."""
    grade_fn = grade_fn or gym.grade
    prompt_fn = prompt_fn or gym.prompt
    results = [None] * len(records)
    stop_seqs = renderer.get_stop_sequences()
    sp = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop_seqs)

    def _run_chunk(indices):
        pending = []
        for idx in indices:
            rec = records[idx]
            inp = renderer.build_generation_prompt([{"role": "user", "content": prompt_fn(rec)}], effort=effort)
            ids = inp.to_ints()
            if len(ids) + max_tokens > 65536:
                raise ValueError("context window exceeded")
            fut = call_with_retry(
                lambda inp=inp: sampler.sample(prompt=inp, num_samples=count, sampling_params=sp),
                label=f"sample_submit({rec['root']})",
            )
            pending.append((idx, rec, inp, ids, fut))

        for idx, rec, inp, ids, fut in pending:
            try:
                seqs = fut.result(timeout=300).sequences
            except Exception as exc:
                if not is_retryable_error(exc):
                    raise
                seqs = call_with_retry(
                    lambda inp=inp: sampler.sample(prompt=inp, num_samples=count, sampling_params=sp).result(timeout=300).sequences,
                    label=f"sample_retry({rec['root']})",
                )
            if len(seqs) != count:
                raise RuntimeError(f"missing rollout for {rec['root']}: got {len(seqs)}, expected {count}")
            rows = []
            for seq in seqs:
                answer, thinking_chars, parse_term = parse_sequence(renderer, seq.tokens)
                stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
                completed = (stop_reason == "stop")
                rows.append({
                    "answer": answer,
                    "reward": grade_fn(rec, answer, completed),
                    "stop_reason": stop_reason,
                    "parse_termination": parse_term,
                    "thinking_chars": thinking_chars,
                    "input_tokens": len(ids),
                    "output_tokens": len(seq.tokens),
                })
            results[idx] = (ids, seqs, rows)

    step = max(1, int(concurrency))
    for start in range(0, len(records), step):
        _run_chunk(list(range(start, min(len(records), start + step))))
    return results


def sample_group(tinker, sampler, renderer, record, count, effort, max_tokens, temperature=0.7):
    return sample_batch(
        tinker, sampler, renderer, [record], count, effort, max_tokens,
        temperature=temperature, concurrency=1,
    )[0]


def _existing_eval_roots(eval_path, stage):
    seen = set()
    if not eval_path.exists():
        return seen
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == stage:
            seen.add(row["root"])
    return seen


def evaluate(tinker, sampler, renderer, args, stage, out, task_mod=None, *,
             eval_roots_override=None, include_extra=True):
    task_mod = task_mod or gym
    eval_path = out / "eval.jsonl"
    done_roots = _existing_eval_roots(eval_path, stage)
    splits = list(getattr(args, "eval_splits", ("dev", "transfer")))
    if include_extra:
        extra_raw = getattr(args, "extra_eval_splits", "") or ""
        for sp in [s.strip() for s in extra_raw.split(",") if s.strip()]:
            if sp in task_mod.SPLITS and sp not in splits:
                splits.append(sp)
    n_cap = eval_roots_override if eval_roots_override is not None else args.eval_roots
    summary = {}
    for split in splits:
        n_split = min(n_cap, task_mod.SPLITS[split])
        records = [task_mod.make_task(split, i) for i in range(n_split)]
        todo = [r for r in records if r["root"] not in done_roots]
        chunk_sz = max(1, int(args.concurrency))
        for start in range(0, len(todo), chunk_sz):
            sub = todo[start:start + chunk_sz]
            sampled = sample_batch(
                tinker, sampler, renderer, sub, 1, args.effort, args.max_tokens,
                temperature=args.temperature, concurrency=args.concurrency,
                grade_fn=task_mod.grade, prompt_fn=task_mod.prompt,
            )
            for rec, (_, _, rows) in zip(sub, sampled, strict=True):
                append(eval_path, {
                    "stage": stage,
                    "root": rec["root"],
                    "task_sha256": rec["task_sha256"],
                    **rows[0],
                })
        # Recompute split metrics from persisted eval.jsonl
        split_rows = []
        prefix = records[0]["root"].rsplit("/", 1)[0] + "/"
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") == stage and row["root"].startswith(prefix):
                split_rows.append(row)
        n_ok = sum(int(r["reward"]) for r in split_rows)
        n_comp = sum(1 for r in split_rows if r.get("stop_reason") == "stop")
        avg_out = sum(int(r.get("output_tokens", 0)) for r in split_rows) / max(1, len(split_rows))
        summary[split] = {
            "n": len(split_rows),
            "correct": n_ok,
            "accuracy": n_ok / max(1, len(split_rows)),
            "completed": n_comp,
            "completion_rate": n_comp / max(1, len(split_rows)),
            "mean_output_tokens": round(avg_out, 1),
        }
        print(f"[eval {stage} {split}] acc={n_ok}/{len(split_rows)} ({100*summary[split]['accuracy']:.1f}%) "
              f"completed={n_comp}/{len(split_rows)} avg_out={avg_out:.0f}", flush=True)
    return summary


def load_task_module(curriculum_name):
    if curriculum_name == "v1":
        return gym
    import curriculum
    return curriculum.get_curriculum(curriculum_name)


def execute(args):
    gym.require_free(args.model)
    if not args.execute_free or not args.free_storage_checked:
        raise SystemExit("requires --execute-free and --free-storage-checked; verify free storage in console")
    if not os.getenv("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY missing")
    if not (1 <= args.rounds <= 120 and 1 <= args.batch <= 32 and 2 <= args.samples <= 8
            and 1 <= args.eval_roots <= 96 and 0 <= args.effort < 1 and 64 <= args.max_tokens <= 8192):
        raise SystemExit("outside registered development budget")
    if args.rounds * args.batch * args.samples > 3840 and not args.allow_over_3840:
        raise SystemExit("training rollouts exceed 3840 registered budget without --allow-over-3840")

    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    task_mod = load_task_module(args.curriculum)
    out = Path(args.out)
    state_path = out / "state.json"

    preflight = check_free_tier_and_storage(tinker, args.model)
    if args.resume and out.exists():
        if not state_path.exists():
            raise SystemExit(f"--resume requested but {state_path} missing")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[resume] loaded state from {state_path}: next_step={state['next_step']} updates={state['updates']} "
              f"ckpt={state.get('last_checkpoint_path')}", flush=True)
    else:
        out.mkdir(parents=True, exist_ok=False)
        config = {k: v for k, v in vars(args).items() if k not in ("out", "execute_free", "free_storage_checked")}
        src_files = [n for n in ("gym.py", "run.py", "curriculum.py") if Path(__file__).with_name(n).exists()]
        config.update(
            python=platform.python_version(),
            tinker=importlib.metadata.version("tinker"),
            cookbook=importlib.metadata.version("tinker-cookbook"),
            source_sha256={name: file_hash(Path(__file__).with_name(name)) for name in src_files},
        )
        write_json(out / "config.json", config)
        write_json(out / "preflight.json", preflight)
        state = {
            "next_step": 0,
            "updates": 0,
            "base_eval_done": False,
            "tuned_eval_done": False,
            "last_checkpoint_path": None,
            "curriculum": args.curriculum,
            "billing_start_usd": preflight["billing_window_cost_usd"],
        }
        write_json(state_path, state)

    svc = tinker.ServiceClient(display_name=args.display_name)
    tokenizer = get_tokenizer(gym.FREE_MODEL)
    renderer_name = model_info.get_recommended_renderer_name(gym.FREE_MODEL)
    renderer = get_renderer(renderer_name, tokenizer)

    if state.get("last_checkpoint_path"):
        print(f"[resume] restoring LoRA training client with optimizer from {state['last_checkpoint_path']}...", flush=True)
        client = call_with_retry(
            lambda: svc.create_training_client_from_state_with_optimizer(state["last_checkpoint_path"]).result(),
            label="resume_training_client",
        )
    else:
        client = call_with_retry(
            lambda: svc.create_lora_training_client(base_model=gym.FREE_MODEL, rank=args.rank, seed=args.seed).result(),
            label="create_lora_training_client",
        )

    if not state.get("base_eval_done"):
        base = call_with_retry(
            lambda: svc.create_sampling_client(base_model=gym.FREE_MODEL).result(),
            label="create_base_sampling_client",
        )
        base_summary = evaluate(tinker, base, renderer, args, "base_api", out, task_mod=task_mod)
        state["base_eval_done"] = True
        state["base_eval_summary"] = base_summary
        write_json(state_path, state)

    updates = int(state["updates"])
    n_train = task_mod.SPLITS["train"]
    run_tag = out.name.replace(" ", "_")

    for step in range(int(state["next_step"]), args.rounds):
        t_step = time.time()
        sampler = call_with_retry(
            lambda: client.save_weights_and_get_sampling_client().result(timeout=300),
            label=f"snapshot_sampler_step_{step}",
        )
        records = [task_mod.make_task("train", (step * args.batch + j) % n_train) for j in range(args.batch)]
        sampled = sample_batch(
            tinker, sampler, renderer, records, args.samples, args.effort, args.max_tokens,
            temperature=args.temperature, concurrency=args.concurrency,
            grade_fn=task_mod.grade, prompt_fn=task_mod.prompt,
        )
        batch = []
        mixed = 0
        total_correct = 0
        total_completed = 0
        total_samples = 0
        total_out_toks = 0
        for rec, (ids, seqs, rows) in zip(records, sampled, strict=True):
            rewards = [r["reward"] for r in rows]
            adv = gym.advantages(rewards)
            for seq, row, a in zip(seqs, rows, adv, strict=True):
                total_samples += 1
                total_correct += int(row["reward"])
                total_completed += int(row["stop_reason"] == "stop")
                total_out_toks += int(row["output_tokens"])
                append(out / "train.jsonl", {
                    "step": step,
                    "root": rec["root"],
                    "task_sha256": rec["task_sha256"],
                    **row,
                    "advantage": a,
                })
                example = task_mod.distill_record(rec, row["answer"], f"api-step-{step}", row["stop_reason"] == "stop")
                if example is not None:
                    append(out / "verified_sft.jsonl", example)
                if a:
                    x, arrays = gym.rl_arrays(ids, seq.tokens, seq.logprobs, a)
                    batch.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(x), loss_fn_inputs=arrays))
            mixed += int(any(adv))

        loss_metrics = {}
        if batch:
            fb_out = call_with_retry(
                lambda: client.forward_backward(batch, args.loss_fn).result(timeout=300),
                label=f"forward_backward_step_{step}",
            )
            call_with_retry(
                lambda: client.optim_step(tinker.AdamParams(learning_rate=args.lr)).result(timeout=300),
                label=f"optim_step_{step}",
            )
            updates += 1
            if getattr(fb_out, "metrics", None):
                loss_metrics = {k: float(v) for k, v in fb_out.metrics.items() if isinstance(v, (int, float))}

        dt = round(time.time() - t_step, 1)
        step_row = {
            "step": step,
            "mixed_groups": mixed,
            "batch_groups": len(records),
            "correct": total_correct,
            "samples": total_samples,
            "train_accuracy": total_correct / max(1, total_samples),
            "completed": total_completed,
            "mean_output_tokens": round(total_out_toks / max(1, total_samples), 1),
            "training_rows": len(batch),
            "updates": updates,
            "elapsed_s": dt,
            "metrics": loss_metrics,
        }
        append(out / "steps.jsonl", step_row)
        print(
            f"[step {step+1}/{args.rounds}] acc={total_correct}/{total_samples} "
            f"({100*step_row['train_accuracy']:.1f}%) mixed={mixed}/{len(records)} "
            f"comp={total_completed}/{total_samples} rows={len(batch)} updates={updates} "
            f"avg_out={step_row['mean_output_tokens']:.0f} dt={dt}s",
            flush=True,
        )

        # Save persistent optimizer state periodically only if updates > 0 and free slot headroom allows
        if updates > 0 and ((step + 1) % args.save_every == 0 or step + 1 == args.rounds):
            cur_storage = check_free_tier_and_storage(tinker, args.model)
            cur_count = int(cur_storage["checkpoint_count"])
            prev_owned = state.get("owned_rolling_checkpoint")
            if args.overwrite_checkpoints and prev_owned:
                rest_del = tinker.RestClient()
                call_with_retry(
                    lambda p=prev_owned: rest_del.delete_checkpoint_from_tinker_path(p).result(),
                    label=f"delete_prev_rolling_ckpt_step_{step+1}",
                )
                state["owned_rolling_checkpoint"] = None
                cur_count = max(0, cur_count - 1)
            # Keep >=1 free slot below the 100-checkpoint cap so the active training client stays open!
            if cur_count <= 98:
                ck_name = f"{run_tag}-latest" if (args.overwrite_checkpoints and step + 1 < args.rounds) else f"{run_tag}-step-{step+1}"
                ck = call_with_retry(
                    lambda ck_name=ck_name: client.save_state(
                        ck_name, ttl_seconds=args.ttl_days * 86400, overwrite=args.overwrite_checkpoints
                    ).result(),
                    label=f"save_state_step_{step+1}",
                )
                append(out / "checkpoints.jsonl", {"step": step + 1, "name": ck_name, "path": ck.path})
                state["last_checkpoint_path"] = ck.path
                if args.overwrite_checkpoints and step + 1 < args.rounds:
                    state["owned_rolling_checkpoint"] = ck.path
            else:
                append(out / "checkpoints.jsonl", {
                    "step": step + 1,
                    "skipped": True,
                    "reason": f"checkpoint_count={cur_count} leaves <=1 slot before 100-checkpoint free cap; preserving live client for final export",
                })
                print(f"[ckpt] deferring intermediate save_state at step {step+1} (account at {cur_count}/100 free slots)", flush=True)

        if args.eval_every > 0 and (step + 1) % args.eval_every == 0 and step + 1 < args.rounds:
            mid_sampler = call_with_retry(
                lambda: client.save_weights_and_get_sampling_client().result(timeout=300),
                label=f"mid_eval_sampler_step_{step+1}",
            )
            mid_summary = evaluate(
                tinker, mid_sampler, renderer, args, f"step_{step+1}_api", out,
                task_mod=task_mod, eval_roots_override=args.mid_eval_roots, include_extra=False,
            )
            append(out / "mid_evals.jsonl", {"step": step + 1, "updates": updates, "summary": mid_summary})

        state["next_step"] = step + 1
        state["updates"] = updates
        write_json(state_path, state)

    if not state.get("tuned_eval_done"):
        print("[tuned_eval] creating final snapshot sampler...", flush=True)
        tuned = call_with_retry(
            lambda: client.save_weights_and_get_sampling_client().result(timeout=300),
            label="final_tuned_sampler",
        )
        tuned_summary = evaluate(tinker, tuned, renderer, args, "tuned_api", out, task_mod=task_mod)
        state["tuned_eval_done"] = True
        state["tuned_eval_summary"] = tuned_summary
        write_json(state_path, state)

    exported = False
    if updates and not args.no_export:
        # Free any owned rolling training checkpoint before exporting external weights if near cap
        if state.get("owned_rolling_checkpoint"):
            cur_storage = check_free_tier_and_storage(tinker, args.model)
            if int(cur_storage["checkpoint_count"]) >= 99:
                rest_del = tinker.RestClient()
                call_with_retry(
                    lambda p=state["owned_rolling_checkpoint"]: rest_del.delete_checkpoint_from_tinker_path(p).result(timeout=120),
                    label="delete_rolling_before_export",
                )
                state["owned_rolling_checkpoint"] = None
        print("[export] saving external PEFT weights...", flush=True)
        export = call_with_retry(
            lambda: client.save_weights_external(f"{run_tag}-final", ttl_seconds=args.ttl_days * 86400).result(timeout=300),
            label="save_weights_external",
        )
        write_json(out / "export.json", {"model": gym.FREE_MODEL, "path": export.path, "updates": updates})
        exported = True
        print(f"[export] saved external weights: {export.path}", flush=True)

    postflight = check_free_tier_and_storage(tinker, args.model)
    write_json(out / "postflight.json", postflight)
    delta_cost = round(postflight["billing_window_cost_usd"] - state.get("billing_start_usd", 0.0), 6)
    write_json(out / "done.json", {
        "updates": updates,
        "exported": exported,
        "curriculum": args.curriculum,
        "billing_delta_usd": delta_cost,
        "base_eval": state.get("base_eval_summary"),
        "tuned_eval": state.get("tuned_eval_summary"),
    })
    print(f"[done] updates={updates} exported={exported} billing_delta_usd={delta_cost}", flush=True)


def local_tasks(split, count, curriculum_name="v1"):
    task_mod = load_task_module(curriculum_name)
    if not 1 <= count <= task_mod.SPLITS[split]:
        raise ValueError("count outside registered split")
    for i in range(count):
        r = task_mod.make_task(split, i)
        yield {"root": r["root"], "task_sha256": r["task_sha256"], "prompt": task_mod.prompt(r)}


def score_local(path, split, count, curriculum_name="v1"):
    task_mod = load_task_module(curriculum_name)
    expected = {x["root"]: x for x in local_tasks(split, count, curriculum_name)}
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        root = row["root"]
        if root in rows or root not in expected or row["task_sha256"] != expected[root]["task_sha256"]:
            raise ValueError("duplicate, foreign or altered root")
        rows[root] = row
    if rows.keys() != expected.keys():
        raise ValueError("incomplete paired cohort")
    return [{
        "root": root,
        "reward": task_mod.grade(task_mod.make_task(split, i), rows[root]["answer"], rows[root].get("completed") is True),
    } for i, root in enumerate(expected)]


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
    r.add_argument("--curriculum", default="v1")
    r.add_argument("--display-name", default="CAPSPIKE-01")
    r.add_argument("--rank", type=int, default=32)
    r.add_argument("--seed", type=int, default=20261209)
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--samples", type=int, default=4)
    r.add_argument("--eval-roots", type=int, default=8)
    r.add_argument("--mid-eval-roots", type=int, default=32)
    r.add_argument("--extra-eval-splits", default="")
    r.add_argument("--effort", type=float, default=.3)
    r.add_argument("--temperature", type=float, default=.7)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--lr", type=float, default=5e-5)
    r.add_argument("--loss-fn", default="importance_sampling",
                   choices=("importance_sampling", "ppo", "cispo", "gspo"))
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--save-every", type=int, default=5)
    r.add_argument("--eval-every", type=int, default=0)
    r.add_argument("--ttl-days", type=int, default=7)
    r.add_argument("--overwrite-checkpoints", action="store_true")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--no-export", action="store_true")
    r.add_argument("--allow-over-3840", action="store_true")
    r.add_argument("--execute-free", action="store_true")
    r.add_argument("--free-storage-checked", action="store_true")
    for name in ("tasks", "score"):
        s = sub.add_parser(name)
        s.add_argument("--split", choices=("train", "dev", "transfer"), required=True)
        s.add_argument("--count", type=int, required=True)
        s.add_argument("--curriculum", default="v1")
        if name == "score":
            s.add_argument("--input", required=True)
    s = sub.add_parser("manifest")
    s.add_argument("--directory", required=True)
    args = p.parse_args()
    if args.cmd == "train":
        execute(args)
    elif args.cmd == "tasks":
        for x in local_tasks(args.split, args.count, args.curriculum):
            print(json.dumps(x))
    elif args.cmd == "score":
        rows = score_local(args.input, args.split, args.count, args.curriculum)
        print(json.dumps({"n": len(rows), "accuracy": sum(r["reward"] for r in rows)/len(rows), "rows": rows}))
    else:
        print(json.dumps(export_manifest(args.directory), indent=2))


if __name__ == "__main__":
    main()
