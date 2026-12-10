"""CAPSPIKE-02: public synthetic modular witness DEVELOPMENT gym."""
import argparse
import hashlib
import itertools
import json
import random
import re
import statistics
import time

SPLITS = {
    "train": ((4, 8, 12, 16), 5, 256),
    "dev": ((4, 8, 12, 16), 5, 64),
    "transfer_dim": ((24, 32), 5, 64),
    "transfer_mod": ((4, 8, 12, 16), 7, 64),
    "transfer_joint": ((24, 32), 7, 64),
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def make_task(split, n, index):
    dims, p, count = SPLITS[split]
    if n not in dims or type(index) is not int or not 0 <= index < count:
        raise ValueError("unregistered public root")
    root = f"capspike02-v1/{split}/{n}/{index}"
    rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
    k, r = max(1, n // 4), max(2, n // 2)
    while True:
        C = [[rng.randrange(p) for _ in range(n)] for _ in range(r)]
        chosen = rng.sample(range(n), k)
        b = [sum(row[j] for j in chosen) % p for row in C]
        if any(b):
            break
    task = {"C": C, "b": b, "p": p, "k": k}
    return {"root": root, "split": split, "task_sha256": digest(task), "task": task}


def prompt(record):
    return ("Find any binary vector m satisfying C m = b modulo p and sum(m) <= k. "
            "End with Answer: followed by the binary mask; preserve leading zeros.\n" + canonical(record["task"]))


def verify(task, mask):
    C, b, p, k = (task[x] for x in ("C", "b", "p", "k"))
    if not isinstance(mask, str) or len(mask) != len(C[0]) or set(mask) - {"0", "1"} or mask.count("1") > k:
        return False
    selected = [i for i, x in enumerate(mask) if x == "1"]
    return all(sum(row[j] for j in selected) % p == y for row, y in zip(C, b, strict=True))


def grade(record, answer, completed=True):
    if completed is not True or not isinstance(answer, str) or not answer.strip():
        return False
    match = re.fullmatch(r"Answer: ([01]+)", answer.strip().splitlines()[-1])
    return bool(match and verify(record["task"], match[1]))


def columns(task):
    return list(zip(*task["C"], strict=True))


def subsets(cols, lo, hi, k, p):
    """Enumerate subsets in weight order with their modular sums."""
    r = len(cols[0])
    for w in range(min(k, hi-lo) + 1):
        for indices in itertools.combinations(range(lo, hi), w):
            residue = tuple(sum(cols[j][i] for j in indices) % p for i in range(r))
            yield indices, residue


def mask_of(n, chosen):
    chosen = set(chosen)
    return "".join("1" if j in chosen else "0" for j in range(n))


def exhaustive(task):
    cols, p, k, target = columns(task), task["p"], task["k"], tuple(task["b"])
    if len(cols) > 16:
        raise ValueError("exhaustive baseline limited to n <= 16")
    count = 0
    for indices, residue in subsets(cols, 0, len(cols), k, p):
        count += 1
        if residue == target:
            return mask_of(len(cols), indices), count
    return None, count


def mitm(task):
    """Exact feasibility: minimum-weight representative per left residue suffices."""
    cols, p, k, target = columns(task), task["p"], task["k"], tuple(task["b"])
    n = len(cols)
    if n > 32 or k > 8:
        raise ValueError("registered CPU bound: n <= 32 and k <= 8")
    half = n // 2
    left = {}
    left_count = right_count = 0
    for indices, residue in subsets(cols, 0, half, k, p):
        left_count += 1
        left.setdefault(residue, indices)  # first is minimum weight
    for indices, residue in subsets(cols, half, n, k, p):
        right_count += 1
        need = tuple((b-a) % p for a, b in zip(residue, target, strict=True))
        other = left.get(need)
        if other is not None and len(other) + len(indices) <= k:
            return mask_of(n, other + indices), left_count, right_count
    return None, left_count, right_count


def certificate(task, mask, order=None):
    """Oracle certificate builder for control arms; never substitute for teacher output."""
    if not verify(task, mask):
        raise ValueError("invalid witness")
    chosen = [i for i, v in enumerate(mask) if v == "1"]
    order = chosen if order is None else list(order)
    if any(type(i) is not int for i in order) or sorted(order) != chosen:
        raise ValueError("order must enumerate selected indices once")
    cols, p = columns(task), task["p"]
    state = [0] * len(task["b"])
    residues = []
    for j in order:
        state = [(a+b) % p for a, b in zip(state, cols[j], strict=True)]
        residues.append(state)
    return {"mask": mask, "order": order, "residues": residues}


def verify_certificate(task, submitted):
    """Checks every submitted partial sum, with strict type/shape and no solver."""
    if not isinstance(submitted, dict) or set(submitted) != {"mask", "order", "residues"}:
        return False
    order, residues = submitted["order"], submitted["residues"]
    if not isinstance(order, list) or not isinstance(residues, list):
        return False
    if any(type(j) is not int for j in order) or any(not isinstance(row, list) or any(type(x) is not int for x in row) for row in residues):
        return False
    try:
        return certificate(task, submitted["mask"], order) == submitted
    except (ValueError, TypeError):
        return False


def certificate_prompt(record):
    return ("Find any binary vector m satisfying C m = b modulo p and sum(m) <= k. "
            "Return a JSON object with mask (binary string), order (zero-based indices of selected columns in any order), "
            "and residues (running modular column sums, one vector per selected column, starting from zero). "
            "The final residue must be b. No extra fields.\n" + canonical(record["task"]))


def admit_teacher(record, submitted, completed, teacher_id):
    """Train-only explicit arithmetic-certificate corpus; preserves teacher submission."""
    if record.get("split") != "train" or completed is not True or not isinstance(teacher_id, str) or not teacher_id.strip():
        return None
    try:
        prefix, split, n, i = record["root"].split("/")
        if prefix != "capspike02-v1" or split != "train" or record != make_task(split, int(n), int(i)):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    if not verify_certificate(record["task"], submitted):
        return None
    return {"root": record["root"], "task_sha256": record["task_sha256"],
            "teacher": teacher_id, "supervision": "teacher_arithmetic_certificate",
            "prompt": certificate_prompt(record), "completion": canonical(submitted)}


def benchmark(roots=8, checks=256):
    if not 1 <= roots <= 16 or not 16 <= checks <= 1024:
        raise ValueError("bounded timing pilot")
    rows = []
    for split in ("dev", "transfer_dim", "transfer_mod", "transfer_joint"):
        dims, p, _ = SPLITS[split]
        for n in dims:
            for i in range(roots):
                rec = make_task(split, n, i)
                t = rec["task"]
                start = time.perf_counter_ns()
                mask, l, r = mitm(t)
                solve_ns = time.perf_counter_ns() - start
                assert verify(t, mask)
                start = time.perf_counter_ns()
                for _ in range(checks):
                    assert verify(t, mask)
                verify_ns = (time.perf_counter_ns() - start) / checks
                row = {"root": rec["root"], "task_sha256": rec["task_sha256"], "split": split, "n": n, "p": p, "k": t["k"], "m": len(t["b"]), "left_count": l, "right_count": r, "mitm_ns": solve_ns, "verify_ns": verify_ns, "solved": True}
                if n <= 16:
                    start = time.perf_counter_ns()
                    alt, count = exhaustive(t)
                    row.update(exhaustive_ns=time.perf_counter_ns()-start, exhaustive_count=count)
                    assert verify(t, alt)
                rows.append(row)
    summary = []
    for split in dict.fromkeys(x["split"] for x in rows):
        for n in SPLITS[split][0]:
            group = [x for x in rows if x["split"] == split and x["n"] == n]
            s = statistics.median(x["mitm_ns"] for x in group)
            v = statistics.median(x["verify_ns"] for x in group)
            summary.append({"split": split, "n": n, "p": group[0]["p"], "roots": len(group), "median_mitm_ms": s/1e6, "median_verify_us": v/1e3, "ratio_of_medians": s/v})
    return {"evidence": "CPU engineering timing pilot; public exposed development roots", "checks_per_root": checks, "rows": rows, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--checks", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.roots, args.checks), indent=2))
