"""Phase 5: Free Inkling-2-Mini reinforcement learning across the hard computational research gyms
(bpd_state_repair, mech_intervention, triton_quant_opt), with strict $0.00 spend guards,
EvalMath preflight gating, and prospectively sealed fresh_confirm evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import gym
import research_gyms as rg
import run as rmod


ACTIVE_PHASE5_FAMILIES = ("bpd_state_repair", "mech_intervention", "triton_quant_opt")


def build_mixed_train_pool(families: tuple[str, ...]) -> list[dict[str, Any]]:
    pool = []
    for fam in families:
        for i in range(rg.GYM_SPLITS["train"]):
            pool.append(rg.make_research_task(fam, "train", i))
    return pool


def eval_families(
    tinker,
    sampler,
    renderer,
    families: tuple[str, ...],
    split: str,
    count_per_family: int,
    *,
    effort: float,
    max_tokens: int,
    temperature: float,
    concurrency: int,
    stage: str,
    out_fh,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    tot_ok = 0
    tot_n = 0
    for fam in families:
        recs = [rg.make_research_task(fam, split, i) for i in range(count_per_family)]
        res = rmod.sample_batch(
            tinker, sampler, renderer, recs,
            count=1, effort=effort, max_tokens=max_tokens,
            temperature=temperature, concurrency=concurrency,
            grade_fn=rg.grade_research_task, prompt_fn=rg.prompt_research_task,
        )
        ok = 0
        comp = 0
        toks = 0
        for rec, (_, _, rows) in zip(recs, res):
            r0 = rows[0]
            ok += r0["reward"]
            comp += int(r0["stop_reason"] == "stop")
            toks += r0["output_tokens"]
            out_fh.write(json.dumps({
                "stage": stage, "family": fam, "split": split,
                "root": rec["root"], "task_sha256": rec["task_sha256"],
                **r0,
            }, sort_keys=True) + "\n")
        out_fh.flush()
        summary[fam] = {
            "n": count_per_family,
            "correct": ok,
            "accuracy": round(ok / max(1, count_per_family), 6),
            "completed": comp,
            "mean_output_tokens": round(toks / max(1, count_per_family), 1),
        }
        tot_ok += ok
        tot_n += count_per_family
        print(f"  [eval {stage:10s} {fam:18s} {split:13s}] acc={ok:2d}/{count_per_family} "
              f"({100*ok/count_per_family:5.1f}%) comp={comp:2d}/{count_per_family} "
              f"avg_out={summary[fam]['mean_output_tokens']}", flush=True)
    summary["_overall"] = {
        "n": tot_n,
        "correct": tot_ok,
        "accuracy": round(tot_ok / max(1, tot_n), 6),
    }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--eval-per-family", type=int, default=24)
    p.add_argument("--effort", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--ttl-days", type=int, default=7)
    p.add_argument("--evalmath-preflight-script", required=True)
    p.add_argument("--execute-free", action="store_true")
    p.add_argument("--free-storage-checked", action="store_true")
    args = p.parse_args()

    if not args.execute_free or not args.free_storage_checked:
        raise SystemExit("Pass --execute-free --free-storage-checked to run strictly free Phase 5 RL.")

    import tinker
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    families = ACTIVE_PHASE5_FAMILIES

    # 1. Zero-paid-spend preflight
    pre = rmod.check_free_tier_and_storage(tinker, gym.FREE_MODEL)
    (out_dir / "preflight.json").write_text(json.dumps(pre, indent=2) + "\n")
    print(f"[phase5 preflight] free_tier OK, billing={pre['billing_window_cost_usd']} ckpts={pre['checkpoint_count']}", flush=True)

    # 2. Run EvalMath preflight --strict on 64 independent mech_intervention train worlds BEFORE touching fresh_confirm
    pilot_effects = []
    idx = 0
    while len(pilot_effects) < 64 and idx < rg.GYM_SPLITS["train"]:
        rec = rg.make_research_task("mech_intervention", "train", idx)
        idx += 1
        if rec["oracle"] == "NONE":
            continue
        cands = rec["problem"]["candidates"]
        best_c = [c for c in cands if c["id"] == rec["oracle"]][0]
        pilot_effects.append({
            "unit_id": rec["root"],
            "paired_effect": str(round(float(best_c["target_recovery"]) / 100.0, 4)),
            "sham_effects": [str(round(float(z) / 100.0, 4)) for z in best_c["sham_effects"]],
        })
    preflight_res = rg.run_evalmath_preflight_on_mech_worlds(
        Path(args.evalmath_preflight_script),
        pilot_effects,
        experiment_id="capspike01-phase5-mech-dev64",
        out_json=out_dir / "evalmath_preflight.json",
    )
    print(f"[evalmath preflight] exit={preflight_res['preflight_exit_code']} decision={preflight_res.get('decision')}", flush=True)
    if preflight_res["preflight_exit_code"] != 0:
        raise RuntimeError(f"EvalMath preflight --strict failed: {preflight_res}")

    sc = tinker.ServiceClient()
    tok = tokenizer_utils.get_tokenizer(gym.FREE_MODEL)
    renderer = TmlV0Renderer(tok)
    base_sampler = sc.create_sampling_client(base_model=gym.FREE_MODEL)

    # Reuse already-completed base_api rows if present so re-runs skip straight to RL steps
    existing_eval: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    eval_path = out_dir / "eval.jsonl"
    if eval_path.exists():
        for ln in eval_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_eval.setdefault((r["stage"], r["family"], r["split"]), []).append(r)

    def _cached_or_eval(sampler, split: str, stage: str) -> dict[str, Any]:
        if all(len(existing_eval.get((stage, fam, split), [])) >= args.eval_per_family for fam in families):
            summary: dict[str, Any] = {}
            tot_ok = tot_n = 0
            for fam in families:
                rows = existing_eval[(stage, fam, split)][:args.eval_per_family]
                ok = sum(int(r["reward"]) for r in rows)
                comp = sum(1 for r in rows if r.get("stop_reason") == "stop")
                toks = sum(int(r.get("output_tokens", 0)) for r in rows)
                summary[fam] = {
                    "n": len(rows), "correct": ok, "accuracy": round(ok / len(rows), 6),
                    "completed": comp, "mean_output_tokens": round(toks / len(rows), 1),
                }
                tot_ok += ok
                tot_n += len(rows)
                print(f"  [cached {stage:10s} {fam:18s} {split:13s}] acc={ok:2d}/{len(rows)} ({100*ok/len(rows):5.1f}%)", flush=True)
            summary["_overall"] = {"n": tot_n, "correct": tot_ok, "accuracy": round(tot_ok / max(1, tot_n), 6)}
            return summary
        return eval_families(
            tinker, sampler, renderer, families, split, args.eval_per_family,
            effort=args.effort, max_tokens=args.max_tokens, temperature=0.7,
            concurrency=args.concurrency, stage=stage, out_fh=eval_fh,
        )

    eval_fh = eval_path.open("a", encoding="utf-8")
    train_fh = (out_dir / "train.jsonl").open("a", encoding="utf-8")
    steps_fh = (out_dir / "steps.jsonl").open("a", encoding="utf-8")

    base_dev = _cached_or_eval(base_sampler, "dev", "base_api")
    base_tr = _cached_or_eval(base_sampler, "transfer", "base_api")

    # Create LoRA training client
    tc = rmod.call_with_retry(
        lambda: sc.create_lora_training_client(base_model=gym.FREE_MODEL, rank=args.rank),
        label="create_lora_training_client",
    )
    pool = build_mixed_train_pool(families)
    rng = random.Random(20261210)
    rng.shuffle(pool)

    updates = 0
    for step in range(1, args.rounds + 1):
        t0 = time.time()
        batch_recs = [pool[((step - 1) * args.batch + k) % len(pool)] for k in range(args.batch)]
        sampler = rmod.call_with_retry(
            lambda: tc.save_weights_and_get_sampling_client(kind="snapshot"),
            label=f"snapshot(step={step})",
        )
        res = rmod.sample_batch(
            tinker, sampler, renderer, batch_recs,
            count=args.samples, effort=args.effort, max_tokens=args.max_tokens,
            temperature=0.7, concurrency=args.concurrency,
            grade_fn=rg.grade_research_task, prompt_fn=rg.prompt_research_task,
        )
        datums = []
        n_ok = 0
        n_tot = 0
        n_comp = 0
        mixed = 0
        tot_out = 0
        for rec, (prompt_ids, seqs, rows) in zip(batch_recs, res):
            rewards = [r["reward"] for r in rows]
            n_ok += sum(rewards)
            n_tot += len(rewards)
            n_comp += sum(1 for r in rows if r["stop_reason"] == "stop")
            tot_out += sum(r["output_tokens"] for r in rows)
            mean_r = sum(rewards) / len(rewards)
            has_mix = any(r != rewards[0] for r in rewards)
            if has_mix:
                mixed += 1
            for seq, r in zip(seqs, rows):
                adv = r["reward"] - mean_r
                train_fh.write(json.dumps({
                    "step": step, "family": rec["family"], "root": rec["root"],
                    "advantage": round(adv, 4), **r,
                }, sort_keys=True) + "\n")
                if has_mix and adv != 0.0 and getattr(seq, "logprobs", None):
                    x_ids, arrays = gym.rl_arrays(prompt_ids, seq.tokens, seq.logprobs, adv)
                    datums.append(tinker.Datum(
                        model_input=tinker.ModelInput.from_ints(x_ids),
                        loss_fn_inputs=arrays,
                    ))
        train_fh.flush()

        loss_sum = None
        if datums:
            fb = rmod.call_with_retry(
                lambda: tc.forward_backward(datums, "importance_sampling").result(timeout=300),
                label=f"forward_backward(step={step})",
            )
            rmod.call_with_retry(
                lambda: tc.optim_step(tinker.AdamParams(learning_rate=args.lr)).result(timeout=300),
                label=f"optim_step(step={step})",
            )
            updates += 1
            loss_sum = float(getattr(fb, "metrics", {}).get("loss:sum", 0.0))

        dt_s = round(time.time() - t0, 1)
        srow = {
            "step": step, "n_samples": n_tot, "correct": n_ok,
            "acc": round(n_ok / max(1, n_tot), 4), "mixed": mixed,
            "completed": n_comp, "rows": len(datums), "updates": updates,
            "avg_out": round(tot_out / max(1, n_tot), 1), "loss_sum": loss_sum, "dt_s": dt_s,
        }
        steps_fh.write(json.dumps(srow, sort_keys=True) + "\n")
        steps_fh.flush()
        print(f"[phase5 step {step:2d}/{args.rounds}] acc={n_ok}/{n_tot} ({100*srow['acc']:5.1f}%) "
              f"mixed={mixed}/{args.batch} rows={len(datums)} updates={updates} "
              f"avg_out={srow['avg_out']:.0f} dt={dt_s}s", flush=True)

    # Final snapshot evaluation: dev, transfer, AND prospectively sealed fresh_confirm!
    final_sampler = rmod.call_with_retry(
        lambda: tc.save_weights_and_get_sampling_client(kind="snapshot"),
        label="final_snapshot",
    )
    tuned_dev = eval_families(
        tinker, final_sampler, renderer, families, "dev", args.eval_per_family,
        effort=args.effort, max_tokens=args.max_tokens, temperature=0.7,
        concurrency=args.concurrency, stage="tuned_api", out_fh=eval_fh,
    )
    tuned_tr = eval_families(
        tinker, final_sampler, renderer, families, "transfer", args.eval_per_family,
        effort=args.effort, max_tokens=args.max_tokens, temperature=0.7,
        concurrency=args.concurrency, stage="tuned_api", out_fh=eval_fh,
    )
    # One-shot prospectively sealed confirmation comparison (base vs tuned on fresh_confirm!)
    base_confirm = eval_families(
        tinker, base_sampler, renderer, families, "fresh_confirm", args.eval_per_family,
        effort=args.effort, max_tokens=args.max_tokens, temperature=0.7,
        concurrency=args.concurrency, stage="base_confirm", out_fh=eval_fh,
    )
    tuned_confirm = eval_families(
        tinker, final_sampler, renderer, families, "fresh_confirm", args.eval_per_family,
        effort=args.effort, max_tokens=args.max_tokens, temperature=0.7,
        concurrency=args.concurrency, stage="tuned_confirm", out_fh=eval_fh,
    )

    # Export external PEFT adapter if slot available
    export_info: dict[str, Any] = {"exported": False}
    try:
        ttl_s = int(args.ttl_days * 86400) if args.ttl_days > 0 else None
        exp = rmod.call_with_retry(
            lambda: tc.save_weights_external(
                name="capspike01-phase5-research-final",
                ttl_seconds=ttl_s,
            ).result(timeout=300),
            label="save_weights_external",
        )
        export_info = {"exported": True, "path": exp.path}
        (out_dir / "export.json").write_text(json.dumps(export_info, indent=2) + "\n")
        print(f"[phase5 export] saved external weights: {exp.path}", flush=True)
    except Exception as exc:
        export_info = {"exported": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"[phase5 export warning] {export_info['error']}", flush=True)

    eval_fh.close()
    train_fh.close()
    steps_fh.close()

    post = rmod.check_free_tier_and_storage(tinker, gym.FREE_MODEL)
    delta_usd = round(post["billing_window_cost_usd"] - pre["billing_window_cost_usd"], 6)
    done = {
        "run_id": "capspike01-phase5-research-rl",
        "families": list(families),
        "rounds": args.rounds,
        "trajectories": args.rounds * args.batch * args.samples,
        "updates": updates,
        "billing_delta_usd": delta_usd,
        "evalmath_preflight": preflight_res,
        "export": export_info,
        "base_dev": base_dev,
        "tuned_dev": tuned_dev,
        "base_transfer": base_tr,
        "tuned_transfer": tuned_tr,
        "base_fresh_confirm": base_confirm,
        "tuned_fresh_confirm": tuned_confirm,
    }
    (out_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n")
    print(f"[phase5 DONE] updates={updates} billing_delta_usd={delta_usd} "
          f"dev={100*base_dev['_overall']['accuracy']:.1f}%->{100*tuned_dev['_overall']['accuracy']:.1f}% "
          f"tr={100*base_tr['_overall']['accuracy']:.1f}%->{100*tuned_tr['_overall']['accuracy']:.1f}% "
          f"confirm={100*base_confirm['_overall']['accuracy']:.1f}%->{100*tuned_confirm['_overall']['accuracy']:.1f}%",
          flush=True)


if __name__ == "__main__":
    main()
