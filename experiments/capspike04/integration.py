"""CPU-only v2 integration smoke. Run from capspike04 in the full repository."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "capspike03"))
import gym_v2
from coda import candidate_packet, compact_analytical, compile_ids, digest, encode_ids, fresh_stream


def scan(public, top=4):
    tools = gym_v2.BoundedDiscoveryToolsV2(public, max_calls=8)
    families = {}
    for name in ("invariants", "lin_mod", "prod_mod", "quad_lin_mod", "cond_lin_mod"):
        families[name] = tools.call("scan_family", {"family": name, "top_k": top}).get("top", [])
    return candidate_packet({"p": tools.p, "families": families}, gym_v2.parse_program_v2)


def smoke():
    # Public fixture only; never use these worlds as scientific confirmation.
    salt = "capspike04-public-integration-v1"
    episodes = fresh_stream(gym_v2.make_world_v2, "dev", 0, salt, repeats=5)
    base = gym_v2.make_world_v2("dev", 0, salt=salt)
    assert episodes[0]["query"] == base["query"]
    hashes = [digest(x["task"]) for w in episodes for x in w["query"]]
    assert len(set(hashes)) == 20
    packet = scan(gym_v2.packet_v2(base))
    validator = gym_v2.parse_program_v2
    selection = [[0, 1]] if packet["candidates"] else []
    program = compile_ids(packet, selection, packet["table_sha256"], validator)
    assert encode_ids(packet, program, validator) == selection
    quant = compact_analytical(program, packet["p"], validator, qmax=4)
    result = gym_v2.evaluate_v2(base, quant)
    assert len(result["query"]) == 4
    return {"schema": "capspike04-integration-smoke-v1", "evidence": "public fixture only",
            "confirmation_authorized": False, "distinct_queries": len(set(hashes)),
            "candidate_count": len(packet["candidates"]), "table_sha256": packet["table_sha256"],
            "query_hashes": hashes, "program": program, "quantized_program": quant, "evaluation": result}


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2))
