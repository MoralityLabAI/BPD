"""CAPSPIKE-01: finite recurrence-repair proxy, no native BPD claim."""
import hashlib
import itertools
import json
import random
import re

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SPLITS = {"train": 960, "dev": 96, "transfer": 96}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_free(model):
    if model != FREE_MODEL:
        raise ValueError("paid or unregistered model prohibited")
    return model


def trace(task, mask):
    p = task["p"]
    x = [d if b == "1" else s for s, d, b in zip(task["base"], task["donor"], mask, strict=True)]
    out = []
    for _ in range(task["steps"]):
        x = [(sum(a*b for a, b in zip(row, x, strict=True)) + c) % p for row, c in zip(task["A"], task["bias"], strict=True)]
        out.append(sum(a*b for a, b in zip(task["readout"], x, strict=True)) % p)
    return out


def candidates(task):
    n = len(task["base"])
    return ("".join(bits) for bits in itertools.product("01", repeat=n))


def oracle(task):
    matches = [m for m in candidates(task) if trace(task, m) == task["target"]]
    if not matches:
        raise ValueError("unreachable target")
    k = min(m.count("1") for m in matches)
    return [m for m in matches if m.count("1") == k]


def make_task(split, index):
    if split not in SPLITS or not 0 <= index < SPLITS[split]:
        raise ValueError("unregistered root")
    root = f"capspike01-v1/{split}/{index}"
    rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
    for _ in range(1000):
        n = 6 if split == "transfer" else rng.choice([4, 5])
        p = 11 if split == "transfer" else rng.choice([5, 7])
        base = [rng.randrange(p) for _ in range(n)]
        donor = [(x + rng.randrange(1, p)) % p for x in base]
        task = {"p": p, "steps": 3, "base": base, "donor": donor,
                "A": [[rng.randrange(p) for _ in range(n)] for _ in range(n)],
                "bias": [rng.randrange(p) for _ in range(n)],
                "readout": [rng.randrange(p) for _ in range(n)]}
        mask = "".join(rng.choice("01") for _ in range(n))
        if "1" not in mask:
            continue
        task["target"] = trace(task, mask)
        best = oracle(task)
        if len(best) == 1 and "1" in best[0]:
            return {"root": root, "split": split, "task_sha256": digest(task), "task": task}
    raise RuntimeError("generator exhausted")


def prompt(record):
    t = record["task"]
    spec = ("Choose a binary mask of length n: 1 takes that coordinate from donor, 0 keeps base. "
            "Starting from the resulting x, repeat x = A*x + bias (mod p), then output readout*x (mod p), "
            "for the specified steps. Match the target trace exactly with the fewest 1s. "
            "The optimum is unique. End with a line Answer: followed by only the mask, preserving leading zeros.")
    if record["split"] == "transfer":
        data = "\n".join(f"{k}: {json.dumps(v)}" for k, v in reversed(list(t.items())))
    else:
        data = json.dumps(t, sort_keys=True, separators=(",", ":"))
    return spec + "\n" + data


def grade(record, answer, completed=True):
    if not completed or not isinstance(answer, str):
        return 0
    last = answer.strip().splitlines()[-1:]  # only terminal answer counts
    match = re.fullmatch(r"Answer:\s*([01]+)", last[0]) if last else None
    if not match or len(match[1]) != len(record["task"]["base"]):
        return 0
    return int(match[1] in oracle(record["task"]))


def advantages(rewards):
    if len(rewards) < 2 or any(r not in (0, 1) for r in rewards):
        raise ValueError("need a binary reward group")
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def rl_arrays(prompt_ids, completion, logprobs, advantage):
    import math
    if not prompt_ids or not completion or len(completion) != len(logprobs) or not all(math.isfinite(x) for x in logprobs):
        raise ValueError("unaligned or invalid sampled tokens")
    full = list(prompt_ids) + list(completion)
    prefix = len(prompt_ids) - 1
    return full[:-1], {"target_tokens": full[1:], "logprobs": [0.0]*prefix + list(logprobs),
                       "advantages": [0.0]*prefix + [advantage]*len(completion)}


def pack_context(required, optional, render, count, budget):
    """Required/optional are lists of (id, text); count measures the complete rendered input."""
    ids = [k for k, _ in required + optional]
    if len(ids) != len(set(ids)) or budget <= 0:
        raise ValueError("bad context contract")
    chosen = list(required)
    if count(render(chosen)) > budget:
        raise ValueError("required evidence exceeds budget; escalate")
    for block in optional:
        trial = chosen + [block]
        if count(render(trial)) <= budget:
            chosen = trial
    return render(chosen), [k for k, _ in chosen]


def retention(base_api, tuned_api, base_local, tuned_local):
    if not all(0 <= x <= 1 for x in (base_api, tuned_api, base_local, tuned_local)):
        raise ValueError("scores must be probabilities")
    gain = tuned_api - base_api
    return None if gain <= 0 else (tuned_local - base_local) / gain


def distill_record(record, answer, teacher, completed=True):
    if record["split"] != "train" or not grade(record, answer, completed):
        return None
    return {"schema": "capspike01-sft-v1", "root": record["root"], "task_sha256": record["task_sha256"],
            "teacher": teacher, "messages": [{"role": "user", "content": prompt(record)},
            {"role": "assistant", "content": "Answer: " + oracle(record["task"])[0]}]}
