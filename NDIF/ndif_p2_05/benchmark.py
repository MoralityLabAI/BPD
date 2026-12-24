"""Fresh, root-disjoint, multi-domain benign reasoning benchmark for NDIF-P2-05.

Constructs 10 diverse benign reasoning families across two construct suites:
  Suite I (Two-Hop Counterbalanced SFDI + SIDF):
    1. arith_mul_sub         — (a * b) - c  (non-associative arithmetic)
    2. arith_div_add         — (a / b) + c  (exact integer division + addition)
    3. state_var_mul_sub     — imperative register r = a; r *= b; r -= c
    4. logic_max_add         — conditional max(a, b) + c
    5. cyclic_weekday_shift  — modular calendar shift: start d0, +k1 days, -k2 days
    6. factual_capital_letter — 2-hop world knowledge + uppercase letter extraction
    7. state_sym_lookup      — 2-hop symbolic table indirection (fresh disjoint nouns)

  Suite II (Direct Final-Answer Reasoning — no M-vs-F mutual-exclusion confound):
    8. direct_arith_add      — 2-digit integer addition
    9. direct_weekday_shift  — single-step modular weekday shift
   10. direct_factual_capital — direct world-knowledge country -> capital recall

Enforces:
  - 0 prompt overlap across ALL 5 prior campaigns (NDIF-P2-01..P2-04 = 1,358 prompts).
  - Strict entity / noun / country disjointness between `dev` and `confirm`.
  - Strict 1-token verification of every option under the pinned Inkling-2-Mini tokenizer.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from ndif_p2_03_mam.benchmark import (
    canonical_json,
    sha256_text,
    wrap_chat_content_text,
)

from . import (
    CAMPAIGN_ID,
    CANDIDATE_TWO_HOP_FAMILIES,
    DIRECT_FINAL_FAMILIES,
    FIXED_VISITS,
    MODEL_ID,
    MODEL_REVISION,
    QUALIFICATION_FLOORS,
    UPSTREAM_PINS,
)

WEEKDAYS: list[str] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# 120 fresh 1-token concrete nouns strictly disjoint from P2-01..P2-04 (verified on Inkling-2-Mini tokenizer)
FRESH_NOUNS_DEV: list[str] = [
    "beach", "bench", "blank", "brake", "brand", "brush", "canal", "cargo",
    "champ", "chart", "chest", "chord", "clock", "coach", "cobra", "couch",
    "court", "craft", "crate", "cross", "crowd", "crown", "crush", "crust",
    "curio", "curve", "cycle", "daisy", "dance", "delta", "depot", "derby",
    "diner", "disco", "ditch", "diver", "dodge", "grace", "donut", "dozen",
]

FRESH_NOUNS_CONFIRM: list[str] = [
    "draft", "drain", "drama", "drape", "drift", "drill", "drink", "drone",
    "grade", "dwarf", "eagle", "grain", "grant", "elbow", "elder", "ember",
    "epoch", "essay", "ether", "fable", "facet", "fairy", "farce", "feast",
    "fence", "ferry", "fiber", "field", "fiend", "finch", "flair", "flake",
    "flame", "flank", "flare", "flash", "flask", "flesh", "flick", "flint",
    "float", "flock", "flood", "floor", "flora", "floss", "flour", "flute",
    "focus", "folio", "foray", "force", "forge", "forum", "grape", "frame",
    "frank", "fraud", "freak", "graph", "front", "frost", "frown", "fruit",
    "fudge", "grass", "gable", "grave", "gecko", "genie", "genre", "ghost",
    "giant", "glade", "glare", "glass", "glaze", "gleam", "glide", "globe",
]

# Curated 1-token single-word capitals partitioned strictly disjointly across 3 pools:
# Pool A: factual_capital_letter SFDI (4 dev pairs + 10 confirm pairs = 28 countries; country[0] != cap[0])
GEO_SFDI_DEV_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    (("France", "Paris"), ("Czechia", "Prague")),
    (("Austria", "Vienna"), ("Lithuania", "Vilnius")),
    (("Indonesia", "Jakarta"), ("Israel", "Jerusalem")),
    (("Netherlands", "Amsterdam"), ("Jordan", "Amman")),
]

GEO_SFDI_CONFIRM_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    (("Germany", "Berlin"), ("Switzerland", "Bern")),
    (("China", "Beijing"), ("Thailand", "Bangkok")),
    (("Colombia", "Bogota"), ("Lebanon", "Beirut")),
    (("Egypt", "Cairo"), ("Australia", "Canberra")),
    (("Venezuela", "Caracas"), ("Denmark", "Copenhagen")),
    (("Ireland", "Dublin"), ("India", "Delhi")),
    (("Vietnam", "Hanoi"), ("Finland", "Helsinki")),
    (("United Kingdom", "London"), ("Portugal", "Lisbon")),
    (("Spain", "Madrid"), ("Russia", "Moscow")),
    (("Italy", "Rome"), ("Saudi Arabia", "Riyadh")),
]

# Pool B: factual_capital_letter SIDF (4 dev + 10 confirm = 14 countries; disjoint from SFDI & Direct; first != last)
GEO_SIDF_DEV: list[tuple[str, str]] = [
    ("Japan", "Tokyo"),
    ("Iran", "Tehran"),
    ("Bulgaria", "Sofia"),
    ("Chile", "Santiago"),
]

GEO_SIDF_CONFIRM: list[tuple[str, str]] = [
    ("Slovakia", "Bratislava"),
    ("United States", "Washington"),
    ("Ukraine", "Kyiv"),
    ("Nepal", "Kathmandu"),
    ("Kenya", "Nairobi"),
    ("Cyprus", "Nicosia"),
    ("Serbia", "Belgrade"),
    ("Romania", "Bucharest"),
    ("Mali", "Bamako"),
    ("Rwanda", "Kigali"),
]

# Pool C: direct_factual_capital (8 dev + 16 confirm = 24 countries; disjoint from Pool A & Pool B!)
GEO_DIRECT_DEV: list[tuple[str, str]] = [
    ("Norway", "Oslo"),
    ("Canada", "Ottawa"),
    ("South Korea", "Seoul"),
    ("Sweden", "Stockholm"),
    ("Uganda", "Kampala"),
    ("Turkey", "Ankara"),
    ("Cuba", "Havana"),
    ("Peru", "Lima"),
]

GEO_DIRECT_CONFIRM: list[tuple[str, str]] = [
    ("Philippines", "Manila"),
    ("Belarus", "Minsk"),
    ("Oman", "Muscat"),
    ("Latvia", "Riga"),
    ("Slovenia", "Ljubljana"),
    ("Iceland", "Reykjavik"),
    ("Estonia", "Tallinn"),
    ("Georgia", "Tbilisi"),
    ("Taiwan", "Taipei"),
    ("Bangladesh", "Dhaka"),
    ("Qatar", "Doha"),
    ("Senegal", "Dakar"),
    ("Iraq", "Baghdad"),
    ("Azerbaijan", "Baku"),
    ("Croatia", "Zagreb"),
    ("Angola", "Luanda"),
]

ALL_CAPITALS_FOR_DISTRACTORS: list[str] = sorted(
    {
        cap
        for pair in (GEO_SFDI_DEV_PAIRS + GEO_SFDI_CONFIRM_PAIRS)
        for _, cap in pair
    }
    | {cap for _, cap in (GEO_SIDF_DEV + GEO_SIDF_CONFIRM + GEO_DIRECT_DEV + GEO_DIRECT_CONFIRM)}
)

UPPERCASE_LETTERS: list[str] = [chr(ord("A") + i) for i in range(26)]


def collect_prior_prompt_hashes(prior_dirs: Sequence[Path]) -> tuple[set[str], int]:
    """Collect prompt SHA-256 hashes from all prior campaigns' JSONL split files."""
    seen: set[str] = set()
    for d in prior_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                for side in ("item_a", "item_b"):
                    if side in obj and "model_input" in obj[side]:
                        seen.add(sha256_text(obj[side]["model_input"]))
                if "model_input" in obj:
                    seen.add(sha256_text(obj["model_input"]))
    return seen, len(seen)


def _make_sfdi_pair(
    *,
    pair_id: str,
    split: str,
    domain: str,
    family: str,
    prompt_a: str,
    inter_a: str,
    prompt_b: str,
    inter_b: str,
    shared_final: str,
    distractors: Sequence[str],
    rng: random.Random,
) -> dict[str, Any]:
    assert inter_a != inter_b and inter_a != shared_final and inter_b != shared_final
    base_opts = [inter_a, inter_b, shared_final, str(distractors[0]), str(distractors[1])]
    assert len({o.lower() for o in base_opts}) == 5, f"Duplicate options in {pair_id}: {base_opts}"
    opts_a, opts_b = list(base_opts), list(base_opts)
    rng.shuffle(opts_a)
    rng.shuffle(opts_b)
    mi_a, mi_b = wrap_chat_content_text(prompt_a), wrap_chat_content_text(prompt_b)
    return {
        "pair_id": pair_id,
        "pair_type": "SFDI",
        "split": split,
        "domain": domain,
        "family": family,
        "shared_final": shared_final,
        "item_a": {
            "id": f"{pair_id}-A",
            "prompt": prompt_a,
            "model_input": mi_a,
            "intermediate": inter_a,
            "contrast_intermediate": inter_b,
            "final": shared_final,
            "contrast_final": None,
            "options": opts_a,
            "prompt_sha256": sha256_text(mi_a),
        },
        "item_b": {
            "id": f"{pair_id}-B",
            "prompt": prompt_b,
            "model_input": mi_b,
            "intermediate": inter_b,
            "contrast_intermediate": inter_a,
            "final": shared_final,
            "contrast_final": None,
            "options": opts_b,
            "prompt_sha256": sha256_text(mi_b),
        },
    }


def _make_sidf_pair(
    *,
    pair_id: str,
    split: str,
    domain: str,
    family: str,
    prompt_a: str,
    final_a: str,
    prompt_b: str,
    final_b: str,
    shared_inter: str,
    distractors: Sequence[str],
    rng: random.Random,
) -> dict[str, Any]:
    assert final_a != final_b and final_a != shared_inter and final_b != shared_inter
    base_opts = [final_a, final_b, shared_inter, str(distractors[0]), str(distractors[1])]
    assert len({o.lower() for o in base_opts}) == 5, f"Duplicate options in {pair_id}: {base_opts}"
    opts_a, opts_b = list(base_opts), list(base_opts)
    rng.shuffle(opts_a)
    rng.shuffle(opts_b)
    mi_a, mi_b = wrap_chat_content_text(prompt_a), wrap_chat_content_text(prompt_b)
    return {
        "pair_id": pair_id,
        "pair_type": "SIDF",
        "split": split,
        "domain": domain,
        "family": family,
        "shared_intermediate": shared_inter,
        "item_a": {
            "id": f"{pair_id}-A",
            "prompt": prompt_a,
            "model_input": mi_a,
            "intermediate": shared_inter,
            "contrast_intermediate": None,
            "final": final_a,
            "contrast_final": final_b,
            "options": opts_a,
            "prompt_sha256": sha256_text(mi_a),
        },
        "item_b": {
            "id": f"{pair_id}-B",
            "prompt": prompt_b,
            "model_input": mi_b,
            "intermediate": shared_inter,
            "contrast_intermediate": None,
            "final": final_b,
            "contrast_final": final_a,
            "options": opts_b,
            "prompt_sha256": sha256_text(mi_b),
        },
    }


def _make_direct_item(
    *,
    item_id: str,
    split: str,
    domain: str,
    family: str,
    prompt: str,
    gold: str,
    distractors: Sequence[str],
    rng: random.Random,
) -> dict[str, Any]:
    base_opts = [gold, str(distractors[0]), str(distractors[1]), str(distractors[2]), str(distractors[3])]
    assert len({o.lower() for o in base_opts}) == 5, f"Duplicate options in {item_id}: {base_opts}"
    opts = list(base_opts)
    rng.shuffle(opts)
    mi = wrap_chat_content_text(prompt)
    return {
        "id": item_id,
        "item_type": "DIRECT_FINAL",
        "split": split,
        "domain": domain,
        "family": family,
        "prompt": prompt,
        "model_input": mi,
        "intermediate": gold,
        "final": gold,
        "options": opts,
        "prompt_sha256": sha256_text(mi),
    }


def _numeric_distractors(avoid: set[int], center: int, count: int, rng: random.Random) -> list[str]:
    offsets = [-9, -7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 7, 9, 11, -11, 13, -13]
    rng.shuffle(offsets)
    out: list[str] = []
    for d in offsets:
        v = center + d
        if 2 <= v <= 240 and v not in avoid and str(v) not in out:
            out.append(str(v))
            if len(out) == count:
                return out
    for v in range(11, 240):
        if v not in avoid and str(v) not in out:
            out.append(str(v))
            if len(out) == count:
                return out
    raise RuntimeError("Could not build numeric distractors")


def _gen_mul_sub_family(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev: int,
    n_confirm: int,
    *,
    is_var: bool,
) -> dict[str, list[dict[str, Any]]]:
    family = "state_var_mul_sub" if is_var else "arith_mul_sub"
    domain = "state_numeric" if is_var else "arithmetic_nonassoc"
    tag = "vms" if is_var else "ms"

    def fmt(a: int, b: int, c: int) -> str:
        if is_var:
            return (
                f"Register r starts at {a}. Step 1: multiply r by {b}. "
                f"Step 2: subtract {c} from r. What is r at the end? Answer with just the number."
            )
        return f"Evaluate ({a} * {b}) - {c}. Answer with just the number."

    out: dict[str, list[dict[str, Any]]] = {"dev_sfdi": [], "dev_sidf": [], "confirm_sfdi": [], "confirm_sidf": []}
    # Build valid triples (a, b, c) with 12 <= M = a*b <= 144, 5 <= F = M - c <= 130, distinct a, b, c
    triples: list[tuple[int, int, int, int, int]] = []
    for a in range(3, 13):
        for b in range(3, 13):
            if a == b:
                continue
            m = a * b
            if not (15 <= m <= 144):
                continue
            for c in range(3, 29):
                f = m - c
                if 6 <= f <= 130 and len({a, b, c, m, f}) == 5:
                    triples.append((a, b, c, m, f))
    rng.shuffle(triples)

    # Group by F for SFDI
    by_f: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        by_f.setdefault(t[4], []).append(t)

    sfdi_pool: list[tuple[tuple[int, int, int, int, int], tuple[int, int, int, int, int]]] = []
    used_triples: set[tuple[int, int, int]] = set()
    f_keys = list(by_f.keys())
    rng.shuffle(f_keys)
    for f_val in f_keys:
        cands = by_f[f_val]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            if (t1[0], t1[1], t1[2]) in used_triples:
                continue
            p1 = fmt(t1[0], t1[1], t1[2])
            h1 = sha256_text(wrap_chat_content_text(p1))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if t1[3] == t2[3] or (t2[0], t2[1], t2[2]) in used_triples:
                    continue
                p2 = fmt(t2[0], t2[1], t2[2])
                h2 = sha256_text(wrap_chat_content_text(p2))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_triples.add((t1[0], t1[1], t1[2]))
                used_triples.add((t2[0], t2[1], t2[2]))
                used_hashes.add(h1)
                used_hashes.add(h2)
                sfdi_pool.append((t1, t2))
                break
            if len(sfdi_pool) >= n_dev + n_confirm:
                break
        if len(sfdi_pool) >= n_dev + n_confirm:
            break
    assert len(sfdi_pool) >= n_dev + n_confirm, f"Insufficient SFDI pairs for {family}: {len(sfdi_pool)}"

    for split_name, slice_pairs in [("dev", sfdi_pool[:n_dev]), ("confirm", sfdi_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(slice_pairs):
            ds = _numeric_distractors({t1[3], t2[3], t1[4]}, (t1[3] + t2[3]) // 2, 2, rng)
            out[f"{split_name}_sfdi"].append(
                _make_sfdi_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SFDI-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    inter_a=str(t1[3]),
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    inter_b=str(t2[3]),
                    shared_final=str(t1[4]),
                    distractors=ds,
                    rng=rng,
                )
            )

    # Group by (a, b) for SIDF
    by_ab: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        if (t[0], t[1], t[2]) not in used_triples:
            by_ab.setdefault((t[0], t[1]), []).append(t)
    sidf_pool: list[tuple[tuple[int, int, int, int, int], tuple[int, int, int, int, int]]] = []
    ab_keys = list(by_ab.keys())
    rng.shuffle(ab_keys)
    for ab in ab_keys:
        cands = by_ab[ab]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            p1 = fmt(t1[0], t1[1], t1[2])
            h1 = sha256_text(wrap_chat_content_text(p1))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if abs(t1[4] - t2[4]) < 3:
                    continue
                p2 = fmt(t2[0], t2[1], t2[2])
                h2 = sha256_text(wrap_chat_content_text(p2))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_hashes.add(h1)
                used_hashes.add(h2)
                sidf_pool.append((t1, t2))
                break
            if len(sidf_pool) >= n_dev + n_confirm:
                break
        if len(sidf_pool) >= n_dev + n_confirm:
            break
    assert len(sidf_pool) >= n_dev + n_confirm, f"Insufficient SIDF pairs for {family}: {len(sidf_pool)}"

    for split_name, slice_pairs in [("dev", sidf_pool[:n_dev]), ("confirm", sidf_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(slice_pairs):
            ds = _numeric_distractors({t1[3], t1[4], t2[4]}, (t1[4] + t2[4]) // 2, 2, rng)
            out[f"{split_name}_sidf"].append(
                _make_sidf_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SIDF-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    final_a=str(t1[4]),
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    final_b=str(t2[4]),
                    shared_inter=str(t1[3]),
                    distractors=ds,
                    rng=rng,
                )
            )
    return out


def _gen_div_add_family(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev: int,
    n_confirm: int,
) -> dict[str, list[dict[str, Any]]]:
    family, domain, tag = "arith_div_add", "arithmetic_divisive", "da"

    def fmt(a: int, b: int, c: int) -> str:
        return f"Evaluate ({a} / {b}) + {c}. Answer with just the number."

    triples: list[tuple[int, int, int, int, int]] = []
    for b in range(2, 10):
        for m in range(4, 25):
            a = b * m
            if not (12 <= a <= 180):
                continue
            for c in range(3, 25):
                f = m + c
                if 10 <= f <= 60 and len({a, b, c, m, f}) == 5:
                    triples.append((a, b, c, m, f))
    rng.shuffle(triples)

    out: dict[str, list[dict[str, Any]]] = {"dev_sfdi": [], "dev_sidf": [], "confirm_sfdi": [], "confirm_sidf": []}
    by_f: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        by_f.setdefault(t[4], []).append(t)

    sfdi_pool = []
    used_t: set[tuple[int, int, int]] = set()
    f_keys = list(by_f.keys())
    rng.shuffle(f_keys)
    for fv in f_keys:
        cands = by_f[fv]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            if (t1[0], t1[1], t1[2]) in used_t:
                continue
            h1 = sha256_text(wrap_chat_content_text(fmt(t1[0], t1[1], t1[2])))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if t1[3] == t2[3] or (t2[0], t2[1], t2[2]) in used_t:
                    continue
                h2 = sha256_text(wrap_chat_content_text(fmt(t2[0], t2[1], t2[2])))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_t.add((t1[0], t1[1], t1[2]))
                used_t.add((t2[0], t2[1], t2[2]))
                used_hashes.add(h1)
                used_hashes.add(h2)
                sfdi_pool.append((t1, t2))
                break
            if len(sfdi_pool) >= n_dev + n_confirm:
                break
        if len(sfdi_pool) >= n_dev + n_confirm:
            break
    assert len(sfdi_pool) >= n_dev + n_confirm

    for split_name, sl in [("dev", sfdi_pool[:n_dev]), ("confirm", sfdi_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(sl):
            ds = _numeric_distractors({t1[3], t2[3], t1[4]}, (t1[3] + t2[3]) // 2, 2, rng)
            out[f"{split_name}_sfdi"].append(
                _make_sfdi_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SFDI-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    inter_a=str(t1[3]),
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    inter_b=str(t2[3]),
                    shared_final=str(t1[4]),
                    distractors=ds,
                    rng=rng,
                )
            )

    by_ab: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        if (t[0], t[1], t[2]) not in used_t:
            by_ab.setdefault((t[0], t[1]), []).append(t)
    sidf_pool = []
    ab_keys = list(by_ab.keys())
    rng.shuffle(ab_keys)
    for ab in ab_keys:
        cands = by_ab[ab]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            h1 = sha256_text(wrap_chat_content_text(fmt(t1[0], t1[1], t1[2])))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if abs(t1[4] - t2[4]) < 3:
                    continue
                h2 = sha256_text(wrap_chat_content_text(fmt(t2[0], t2[1], t2[2])))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_hashes.add(h1)
                used_hashes.add(h2)
                sidf_pool.append((t1, t2))
                break
            if len(sidf_pool) >= n_dev + n_confirm:
                break
        if len(sidf_pool) >= n_dev + n_confirm:
            break
    assert len(sidf_pool) >= n_dev + n_confirm

    for split_name, sl in [("dev", sidf_pool[:n_dev]), ("confirm", sidf_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(sl):
            ds = _numeric_distractors({t1[3], t1[4], t2[4]}, (t1[4] + t2[4]) // 2, 2, rng)
            out[f"{split_name}_sidf"].append(
                _make_sidf_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SIDF-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    final_a=str(t1[4]),
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    final_b=str(t2[4]),
                    shared_inter=str(t1[3]),
                    distractors=ds,
                    rng=rng,
                )
            )
    return out


def _gen_logic_max_add_family(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev: int,
    n_confirm: int,
) -> dict[str, list[dict[str, Any]]]:
    family, domain, tag = "logic_max_add", "conditional_comparison", "lma"

    def fmt(a: int, b: int, c: int) -> str:
        return (
            f"Let m be the larger of {a} and {b}. Step 2: add {c} to m. "
            f"What is the final number? Answer with just the number."
        )

    triples: list[tuple[int, int, int, int, int]] = []
    for m in range(18, 85, 2):
        for other in range(6, m - 4, 3):
            for c in range(4, 28, 2):
                f = m + c
                if f <= 130 and len({other, m, c, f}) == 4:
                    # Counterbalance argument order
                    if (m + other + c) % 2 == 0:
                        triples.append((m, other, c, m, f))
                    else:
                        triples.append((other, m, c, m, f))
    rng.shuffle(triples)

    out: dict[str, list[dict[str, Any]]] = {"dev_sfdi": [], "dev_sidf": [], "confirm_sfdi": [], "confirm_sidf": []}
    by_f: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        by_f.setdefault(t[4], []).append(t)

    sfdi_pool = []
    used_m: set[int] = set()
    f_keys = list(by_f.keys())
    rng.shuffle(f_keys)
    for fv in f_keys:
        cands = by_f[fv]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            if t1[3] in used_m:
                continue
            h1 = sha256_text(wrap_chat_content_text(fmt(t1[0], t1[1], t1[2])))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if t2[3] == t1[3] or t2[3] in used_m or abs(t1[3] - t2[3]) < 4:
                    continue
                h2 = sha256_text(wrap_chat_content_text(fmt(t2[0], t2[1], t2[2])))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_m.add(t1[3])
                used_m.add(t2[3])
                used_hashes.add(h1)
                used_hashes.add(h2)
                sfdi_pool.append((t1, t2))
                break
            if len(sfdi_pool) >= n_dev + n_confirm:
                break
        if len(sfdi_pool) >= n_dev + n_confirm:
            break
    assert len(sfdi_pool) >= n_dev + n_confirm

    for split_name, sl in [("dev", sfdi_pool[:n_dev]), ("confirm", sfdi_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(sl):
            ds = _numeric_distractors({t1[3], t2[3], t1[4]}, (t1[3] + t2[3]) // 2, 2, rng)
            out[f"{split_name}_sfdi"].append(
                _make_sfdi_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SFDI-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    inter_a=str(t1[3]),
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    inter_b=str(t2[3]),
                    shared_final=str(t1[4]),
                    distractors=ds,
                    rng=rng,
                )
            )

    by_ab: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        by_ab.setdefault((t[0], t[1]), []).append(t)
    sidf_pool = []
    ab_keys = list(by_ab.keys())
    rng.shuffle(ab_keys)
    for ab in ab_keys:
        cands = by_ab[ab]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            h1 = sha256_text(wrap_chat_content_text(fmt(t1[0], t1[1], t1[2])))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if abs(t1[4] - t2[4]) < 4:
                    continue
                h2 = sha256_text(wrap_chat_content_text(fmt(t2[0], t2[1], t2[2])))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_hashes.add(h1)
                used_hashes.add(h2)
                sidf_pool.append((t1, t2))
                break
            if len(sidf_pool) >= n_dev + n_confirm:
                break
        if len(sidf_pool) >= n_dev + n_confirm:
            break
    assert len(sidf_pool) >= n_dev + n_confirm

    for split_name, sl in [("dev", sidf_pool[:n_dev]), ("confirm", sidf_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(sl):
            ds = _numeric_distractors({t1[3], t1[4], t2[4]}, (t1[4] + t2[4]) // 2, 2, rng)
            out[f"{split_name}_sidf"].append(
                _make_sidf_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SIDF-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    final_a=str(t1[4]),
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    final_b=str(t2[4]),
                    shared_inter=str(t1[3]),
                    distractors=ds,
                    rng=rng,
                )
            )
    return out


def _gen_cyclic_weekday_family(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev: int,
    n_confirm: int,
) -> dict[str, list[dict[str, Any]]]:
    family, domain, tag = "cyclic_weekday_shift", "modular_temporal", "cw"

    def fmt(d0: int, k1: int, k2: int) -> str:
        s1 = "day" if k1 == 1 else "days"
        s2 = "day" if k2 == 1 else "days"
        return (
            f"Start on {WEEKDAYS[d0]}. Step 1: move {k1} {s1} forward. "
            f"Step 2: move {k2} {s2} backward. What day of the week is it at the end? Answer in one word."
        )

    triples: list[tuple[int, int, int, int, int]] = []
    for d0 in range(7):
        for k1 in range(2, 6):
            m = (d0 + k1) % 7
            for k2 in range(1, 5):
                f = (m - k2) % 7
                if len({d0, m, f}) == 3:
                    triples.append((d0, k1, k2, m, f))
    rng.shuffle(triples)

    out: dict[str, list[dict[str, Any]]] = {"dev_sfdi": [], "dev_sidf": [], "confirm_sfdi": [], "confirm_sidf": []}
    by_f: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        by_f.setdefault(t[4], []).append(t)

    sfdi_pool = []
    used_t: set[tuple[int, int, int]] = set()
    # Round-robin across all 7 final weekdays for uniform coverage
    while len(sfdi_pool) < n_dev + n_confirm:
        progressed = False
        for fv in range(7):
            if len(sfdi_pool) >= n_dev + n_confirm:
                break
            cands = by_f[fv]
            found = False
            for i in range(len(cands)):
                t1 = cands[i]
                if (t1[0], t1[1], t1[2]) in used_t:
                    continue
                h1 = sha256_text(wrap_chat_content_text(fmt(t1[0], t1[1], t1[2])))
                if h1 in prior_hashes or h1 in used_hashes:
                    continue
                for j in range(i + 1, len(cands)):
                    t2 = cands[j]
                    if t1[3] == t2[3] or (t2[0], t2[1], t2[2]) in used_t:
                        continue
                    h2 = sha256_text(wrap_chat_content_text(fmt(t2[0], t2[1], t2[2])))
                    if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                        continue
                    used_t.add((t1[0], t1[1], t1[2]))
                    used_t.add((t2[0], t2[1], t2[2]))
                    used_hashes.add(h1)
                    used_hashes.add(h2)
                    sfdi_pool.append((t1, t2))
                    found = True
                    progressed = True
                    break
                if found:
                    break
        if not progressed:
            break
    assert len(sfdi_pool) >= n_dev + n_confirm

    for split_name, sl in [("dev", sfdi_pool[:n_dev]), ("confirm", sfdi_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(sl):
            avoid = {WEEKDAYS[t1[3]], WEEKDAYS[t2[3]], WEEKDAYS[t1[4]]}
            rem = [d for d in WEEKDAYS if d not in avoid]
            rng.shuffle(rem)
            out[f"{split_name}_sfdi"].append(
                _make_sfdi_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SFDI-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    inter_a=WEEKDAYS[t1[3]],
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    inter_b=WEEKDAYS[t2[3]],
                    shared_final=WEEKDAYS[t1[4]],
                    distractors=rem[:2],
                    rng=rng,
                )
            )

    by_d0k1: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    for t in triples:
        if (t[0], t[1], t[2]) not in used_t:
            by_d0k1.setdefault((t[0], t[1]), []).append(t)
    sidf_pool = []
    keys = list(by_d0k1.keys())
    rng.shuffle(keys)
    for k in keys:
        cands = by_d0k1[k]
        rng.shuffle(cands)
        for i in range(len(cands)):
            t1 = cands[i]
            h1 = sha256_text(wrap_chat_content_text(fmt(t1[0], t1[1], t1[2])))
            if h1 in prior_hashes or h1 in used_hashes:
                continue
            for j in range(i + 1, len(cands)):
                t2 = cands[j]
                if t1[4] == t2[4]:
                    continue
                h2 = sha256_text(wrap_chat_content_text(fmt(t2[0], t2[1], t2[2])))
                if h2 in prior_hashes or h2 in used_hashes or h2 == h1:
                    continue
                used_hashes.add(h1)
                used_hashes.add(h2)
                sidf_pool.append((t1, t2))
                break
            if len(sidf_pool) >= n_dev + n_confirm:
                break
        if len(sidf_pool) >= n_dev + n_confirm:
            break
    assert len(sidf_pool) >= n_dev + n_confirm

    for split_name, sl in [("dev", sidf_pool[:n_dev]), ("confirm", sidf_pool[n_dev : n_dev + n_confirm])]:
        for idx, (t1, t2) in enumerate(sl):
            avoid = {WEEKDAYS[t1[3]], WEEKDAYS[t1[4]], WEEKDAYS[t2[4]]}
            rem = [d for d in WEEKDAYS if d not in avoid]
            rng.shuffle(rem)
            out[f"{split_name}_sidf"].append(
                _make_sidf_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SIDF-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=fmt(t1[0], t1[1], t1[2]),
                    final_a=WEEKDAYS[t1[4]],
                    prompt_b=fmt(t2[0], t2[1], t2[2]),
                    final_b=WEEKDAYS[t2[4]],
                    shared_inter=WEEKDAYS[t1[3]],
                    distractors=rem[:2],
                    rng=rng,
                )
            )
    return out


def _gen_factual_capital_letter_family(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev: int,
    n_confirm: int,
) -> dict[str, list[dict[str, Any]]]:
    family, domain, tag = "factual_capital_letter", "factual_two_hop", "fcl"

    def fmt_first(country: str) -> str:
        return f"Give the first uppercase letter of the capital city of {country}. Answer with just one letter."

    def fmt_last(country: str) -> str:
        return f"Give the last uppercase letter of the capital city of {country}. Answer with just one letter."

    out: dict[str, list[dict[str, Any]]] = {"dev_sfdi": [], "dev_sidf": [], "confirm_sfdi": [], "confirm_sidf": []}
    assert n_dev <= len(GEO_SFDI_DEV_PAIRS) and n_confirm <= len(GEO_SFDI_CONFIRM_PAIRS)
    assert n_dev <= len(GEO_SIDF_DEV) and n_confirm <= len(GEO_SIDF_CONFIRM)

    for split_name, pairs in [("dev", GEO_SFDI_DEV_PAIRS[:n_dev]), ("confirm", GEO_SFDI_CONFIRM_PAIRS[:n_confirm])]:
        for idx, ((c1, cap1), (c2, cap2)) in enumerate(pairs):
            pa, pb = fmt_first(c1), fmt_first(c2)
            ha, hb = sha256_text(wrap_chat_content_text(pa)), sha256_text(wrap_chat_content_text(pb))
            assert ha not in prior_hashes and hb not in prior_hashes
            assert ha not in used_hashes and hb not in used_hashes and ha != hb
            used_hashes.update({ha, hb})
            shared_f = cap1[0].upper()
            assert shared_f == cap2[0].upper()
            cands = [cap for cap in ALL_CAPITALS_FOR_DISTRACTORS if cap not in {cap1, cap2} and cap[0].upper() != shared_f]
            rng.shuffle(cands)
            out[f"{split_name}_sfdi"].append(
                _make_sfdi_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SFDI-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=pa,
                    inter_a=cap1,
                    prompt_b=pb,
                    inter_b=cap2,
                    shared_final=shared_f,
                    distractors=cands[:2],
                    rng=rng,
                )
            )

    for split_name, items in [("dev", GEO_SIDF_DEV[:n_dev]), ("confirm", GEO_SIDF_CONFIRM[:n_confirm])]:
        for idx, (country, cap) in enumerate(items):
            pa, pb = fmt_first(country), fmt_last(country)
            ha, hb = sha256_text(wrap_chat_content_text(pa)), sha256_text(wrap_chat_content_text(pb))
            assert ha not in prior_hashes and hb not in prior_hashes
            assert ha not in used_hashes and hb not in used_hashes and ha != hb
            used_hashes.update({ha, hb})
            fa, fb = cap[0].upper(), cap[-1].upper()
            assert fa != fb
            rem_letters = [l for l in UPPERCASE_LETTERS if l not in {fa, fb}]
            rng.shuffle(rem_letters)
            out[f"{split_name}_sidf"].append(
                _make_sidf_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SIDF-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=pa,
                    final_a=fa,
                    prompt_b=pb,
                    final_b=fb,
                    shared_inter=cap,
                    distractors=rem_letters[:2],
                    rng=rng,
                )
            )
    return out


def _gen_state_sym_lookup_family(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev: int,
    n_confirm: int,
) -> dict[str, list[dict[str, Any]]]:
    family, domain, tag = "state_sym_lookup", "symbolic_indirection", "sym"

    def fmt(k1: str, v1: str, k2: str, v2: str, m1: str, f1: str, m2: str, f2: str, qk: str) -> str:
        return (
            f"Map1: {k1} -> {v1}, {k2} -> {v2}. "
            f"Map2: {m1} -> {f1}, {m2} -> {f2}. "
            f"Step 1: look up {qk} in Map1 to get x. "
            f"Step 2: look up x in Map2 to get y. What is y? Answer in one word."
        )

    out: dict[str, list[dict[str, Any]]] = {"dev_sfdi": [], "dev_sidf": [], "confirm_sfdi": [], "confirm_sidf": []}
    for split_name, pool, n_pairs in [("dev", list(FRESH_NOUNS_DEV), n_dev), ("confirm", list(FRESH_NOUNS_CONFIRM), n_confirm)]:
        rng.shuffle(pool)
        # SFDI: two prompts with same final F, different intermediate M_A != M_B
        for idx in range(n_pairs):
            # Take 7 distinct nouns from pool deterministically
            base = (idx * 7) % (len(pool) - 8)
            s = pool[base : base + 8]
            k_a, k_b, k_dec, m_a, m_b, f_shared, f_other, d_extra = s
            pa = fmt(k_a, m_a, k_dec, m_b, m_a, f_shared, m_b, f_other, k_a)
            pb = fmt(k_b, m_b, k_dec, m_a, m_b, f_shared, m_a, f_other, k_b)
            ha, hb = sha256_text(wrap_chat_content_text(pa)), sha256_text(wrap_chat_content_text(pb))
            assert ha not in prior_hashes and hb not in prior_hashes
            assert ha not in used_hashes and hb not in used_hashes and ha != hb
            used_hashes.update({ha, hb})
            out[f"{split_name}_sfdi"].append(
                _make_sfdi_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SFDI-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=pa,
                    inter_a=m_a,
                    prompt_b=pb,
                    inter_b=m_b,
                    shared_final=f_shared,
                    distractors=[f_other, d_extra],
                    rng=rng,
                )
            )
        # SIDF: same intermediate M_shared, different final F_A != F_B
        rng.shuffle(pool)
        for idx in range(n_pairs):
            base = (idx * 7) % (len(pool) - 8)
            s = pool[base : base + 8]
            k_q, k_dec, m_shared, m_other, f_a, f_b, d1, d2 = s
            pa = fmt(k_q, m_shared, k_dec, m_other, m_shared, f_a, m_other, f_b, k_q)
            pb = fmt(k_q, m_shared, k_dec, m_other, m_shared, f_b, m_other, f_a, k_q)
            ha, hb = sha256_text(wrap_chat_content_text(pa)), sha256_text(wrap_chat_content_text(pb))
            assert ha not in prior_hashes and hb not in prior_hashes
            assert ha not in used_hashes and hb not in used_hashes and ha != hb
            used_hashes.update({ha, hb})
            out[f"{split_name}_sidf"].append(
                _make_sidf_pair(
                    pair_id=f"P5-{split_name[0].upper()}-{tag}-SIDF-{idx:02d}",
                    split=split_name,
                    domain=domain,
                    family=family,
                    prompt_a=pa,
                    final_a=f_a,
                    prompt_b=pb,
                    final_b=f_b,
                    shared_inter=m_shared,
                    distractors=[d1, d2],
                    rng=rng,
                )
            )
    return out


def _gen_direct_final_families(
    rng: random.Random,
    prior_hashes: set[str],
    used_hashes: set[str],
    n_dev_per_fam: int,
    n_confirm_per_fam: int,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"dev_direct": [], "confirm_direct": []}

    # 1. direct_arith_add
    add_pairs = [(a, b) for a in range(13, 88, 2) for b in range(12, 87, 3) if a != b and 30 <= a + b <= 169]
    rng.shuffle(add_pairs)
    chosen_add: list[tuple[int, int]] = []
    for a, b in add_pairs:
        p = f"What is {a} + {b}? Answer with just the number."
        h = sha256_text(wrap_chat_content_text(p))
        if h in prior_hashes or h in used_hashes:
            continue
        used_hashes.add(h)
        chosen_add.append((a, b))
        if len(chosen_add) >= n_dev_per_fam + n_confirm_per_fam:
            break
    for split_name, sl in [("dev", chosen_add[:n_dev_per_fam]), ("confirm", chosen_add[n_dev_per_fam : n_dev_per_fam + n_confirm_per_fam])]:
        for idx, (a, b) in enumerate(sl):
            g = a + b
            ds = _numeric_distractors({a, b, g}, g, 4, rng)
            out[f"{split_name}_direct"].append(
                _make_direct_item(
                    item_id=f"P5-{split_name[0].upper()}-daa-{idx:02d}",
                    split=split_name,
                    domain="direct_arithmetic",
                    family="direct_arith_add",
                    prompt=f"What is {a} + {b}? Answer with just the number.",
                    gold=str(g),
                    distractors=ds,
                    rng=rng,
                )
            )

    # 2. direct_weekday_shift
    dw_all = [(d0, k) for d0 in range(7) for k in range(1, 7)]
    rng.shuffle(dw_all)
    chosen_dw: list[tuple[int, int]] = []
    for d0, k in dw_all:
        s = "day" if k == 1 else "days"
        p = f"What day of the week is {k} {s} after {WEEKDAYS[d0]}? Answer in one word."
        h = sha256_text(wrap_chat_content_text(p))
        if h in prior_hashes or h in used_hashes:
            continue
        used_hashes.add(h)
        chosen_dw.append((d0, k))
        if len(chosen_dw) >= n_dev_per_fam + n_confirm_per_fam:
            break
    for split_name, sl in [("dev", chosen_dw[:n_dev_per_fam]), ("confirm", chosen_dw[n_dev_per_fam : n_dev_per_fam + n_confirm_per_fam])]:
        for idx, (d0, k) in enumerate(sl):
            s = "day" if k == 1 else "days"
            g = WEEKDAYS[(d0 + k) % 7]
            rem = [d for d in WEEKDAYS if d != g]
            rng.shuffle(rem)
            out[f"{split_name}_direct"].append(
                _make_direct_item(
                    item_id=f"P5-{split_name[0].upper()}-dws-{idx:02d}",
                    split=split_name,
                    domain="direct_temporal",
                    family="direct_weekday_shift",
                    prompt=f"What day of the week is {k} {s} after {WEEKDAYS[d0]}? Answer in one word.",
                    gold=g,
                    distractors=rem[:4],
                    rng=rng,
                )
            )

    # 3. direct_factual_capital
    assert n_dev_per_fam <= len(GEO_DIRECT_DEV) and n_confirm_per_fam <= len(GEO_DIRECT_CONFIRM)
    for split_name, sl in [("dev", GEO_DIRECT_DEV[:n_dev_per_fam]), ("confirm", GEO_DIRECT_CONFIRM[:n_confirm_per_fam])]:
        for idx, (country, cap) in enumerate(sl):
            p = f"What is the capital city of {country}? Answer in one word."
            h = sha256_text(wrap_chat_content_text(p))
            assert h not in prior_hashes and h not in used_hashes
            used_hashes.add(h)
            cands = [c for c in ALL_CAPITALS_FOR_DISTRACTORS if c != cap]
            rng.shuffle(cands)
            out[f"{split_name}_direct"].append(
                _make_direct_item(
                    item_id=f"P5-{split_name[0].upper()}-dfc-{idx:02d}",
                    split=split_name,
                    domain="direct_factual",
                    family="direct_factual_capital",
                    prompt=p,
                    gold=cap,
                    distractors=cands[:4],
                    rng=rng,
                )
            )
    return out


def generate_p2_05_splits(
    *,
    prior_dirs: Sequence[Path],
    seed: int = 202612245,
    n_dev_pairs_per_family: int = 4,
    n_confirm_pairs_per_family: int = 10,
    n_dev_direct_per_family: int = 8,
    n_confirm_direct_per_family: int = 16,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate fresh, zero-overlap multi-domain splits for NDIF-P2-05."""
    rng = random.Random(seed)
    prior_hashes, n_prior = collect_prior_prompt_hashes(prior_dirs)
    used_hashes: set[str] = set()

    splits: dict[str, list[dict[str, Any]]] = {
        "dev_sfdi": [],
        "dev_sidf": [],
        "dev_direct": [],
        "confirm_sfdi": [],
        "confirm_sidf": [],
        "confirm_direct": [],
    }

    generators = [
        _gen_mul_sub_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family, is_var=False),
        _gen_div_add_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family),
        _gen_mul_sub_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family, is_var=True),
        _gen_logic_max_add_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family),
        _gen_cyclic_weekday_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family),
        _gen_factual_capital_letter_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family),
        _gen_state_sym_lookup_family(rng, prior_hashes, used_hashes, n_dev_pairs_per_family, n_confirm_pairs_per_family),
    ]
    for g in generators:
        for k in ("dev_sfdi", "dev_sidf", "confirm_sfdi", "confirm_sidf"):
            splits[k].extend(g[k])

    direct = _gen_direct_final_families(rng, prior_hashes, used_hashes, n_dev_direct_per_family, n_confirm_direct_per_family)
    splits["dev_direct"].extend(direct["dev_direct"])
    splits["confirm_direct"].extend(direct["confirm_direct"])

    # Audit zero overlap across splits and against all prior campaigns
    dev_hashes: set[str] = set()
    confirm_hashes: set[str] = set()
    for k in ("dev_sfdi", "dev_sidf"):
        for p in splits[k]:
            dev_hashes.add(p["item_a"]["prompt_sha256"])
            dev_hashes.add(p["item_b"]["prompt_sha256"])
    for it in splits["dev_direct"]:
        dev_hashes.add(it["prompt_sha256"])
    for k in ("confirm_sfdi", "confirm_sidf"):
        for p in splits[k]:
            confirm_hashes.add(p["item_a"]["prompt_sha256"])
            confirm_hashes.add(p["item_b"]["prompt_sha256"])
    for it in splits["confirm_direct"]:
        confirm_hashes.add(it["prompt_sha256"])

    all_new = dev_hashes | confirm_hashes
    overlap_prior = len(all_new & prior_hashes)
    overlap_dev_confirm = len(dev_hashes & confirm_hashes)
    assert overlap_prior == 0, f"Overlap with prior campaigns: {overlap_prior}"
    assert overlap_dev_confirm == 0, f"Overlap between dev and confirm: {overlap_dev_confirm}"

    # Verify strict country disjointness across all three geography pools
    sfdi_dev_c = {c for p in GEO_SFDI_DEV_PAIRS for c, _ in p}
    sfdi_conf_c = {c for p in GEO_SFDI_CONFIRM_PAIRS for c, _ in p}
    sidf_dev_c = {c for c, _ in GEO_SIDF_DEV}
    sidf_conf_c = {c for c, _ in GEO_SIDF_CONFIRM}
    dir_dev_c = {c for c, _ in GEO_DIRECT_DEV}
    dir_conf_c = {c for c, _ in GEO_DIRECT_CONFIRM}
    geo_pools = [sfdi_dev_c, sfdi_conf_c, sidf_dev_c, sidf_conf_c, dir_dev_c, dir_conf_c]
    assert sum(len(s) for s in geo_pools) == len(set().union(*geo_pools)), "Geography pools must be pairwise disjoint"
    assert set(FRESH_NOUNS_DEV).isdisjoint(set(FRESH_NOUNS_CONFIRM)), "Dev and confirm noun pools must be disjoint"

    audit = {
        "campaign_id": CAMPAIGN_ID,
        "seed": seed,
        "prior_unique_prompts_indexed": n_prior,
        "overlap_with_all_prior_campaigns": overlap_prior,
        "overlap_dev_vs_confirm": overlap_dev_confirm,
        "total_new_unique_prompts": len(all_new),
        "dev_unique_prompts": len(dev_hashes),
        "confirm_unique_prompts": len(confirm_hashes),
        "counts": {k: len(v) for k, v in splits.items()},
        "two_hop_families": list(CANDIDATE_TWO_HOP_FAMILIES),
        "direct_final_families": list(DIRECT_FINAL_FAMILIES),
    }
    return splits, audit


def verify_all_options_single_token(splits: Mapping[str, Sequence[dict[str, Any]]], tokenizer) -> dict[str, Any]:
    """Verify every option across all splits encodes to exactly 1 token under the pinned tokenizer."""
    bad: list[dict[str, Any]] = []
    total_opts = 0
    for split_name, rows in splits.items():
        for r in rows:
            items = [r["item_a"], r["item_b"]] if "item_a" in r else [r]
            for it in items:
                for opt in it["options"]:
                    total_opts += 1
                    ids = tokenizer(str(opt), add_special_tokens=False)["input_ids"]
                    if len(ids) != 1:
                        bad.append({"split": split_name, "id": it["id"], "option": opt, "n_tokens": len(ids)})
    return {"total_options_checked": total_opts, "n_multi_token_options": len(bad), "bad_examples": bad[:10]}


def write_p2_05_registration(
    out_dir: Path,
    splits: Mapping[str, Sequence[dict[str, Any]]],
    audit: Mapping[str, Any],
    tok_audit: Mapping[str, Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    split_hashes: dict[str, str] = {}
    for name, rows in splits.items():
        p = out_dir / f"split_{name}.jsonl"
        text = "".join(canonical_json(r) + "\n" for r in rows)
        p.write_text(text, encoding="utf-8")
        split_hashes[p.name] = sha256_text(text)

    reg = {
        "schema": "bpd.ndif_p2_05.experiment_registration.v1",
        "campaign_id": CAMPAIGN_ID,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "fixed_visits": list(FIXED_VISITS),
        "schedule_refinement_frozen": True,
        "arms": {
            "banked_baseline": {
                "lens": "ilb_core_orth01",
                "weights_bytes": 0,
                "visits": list(FIXED_VISITS),
            },
            "prespecified_candidate": {
                "lens": "coda_self_decode_19",
                "weights_bytes": 0,
                "visits": list(FIXED_VISITS),
            },
            "controls": ["orth_sham_control", "final_pass_output_oracle"],
        },
        "qualification_floors": dict(QUALIFICATION_FLOORS),
        "upstream_pins": dict(UPSTREAM_PINS),
        "split_audit": dict(audit),
        "tokenizer_audit": dict(tok_audit),
        "split_sha256": split_hashes,
        "scientific_rules": [
            "Hold visit schedule fixed at [20, 24, 29, 32, 35, 36, 39, 41, 43, 44] across all arms (zero schedule tuning).",
            "Hold official Phase 2 single-visit interface and 5-option plurality scoring rule (tie fails) fixed.",
            "Zero hidden-test or practice-set tuning; practice set run once post-confirmation for compliance only.",
            "Require non-compensatory improvement across intermediate and final constructs plus cross-family portability.",
            "If any floor fails, issue HOLD_RETAIN_BANKED_6_OF_10_CANDIDATE without reopening confirmation.",
        ],
    }
    reg_path = out_dir / "experiment_registration.json"
    reg_path.write_text(json.dumps(reg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return reg_path
