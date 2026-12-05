"""Restrained, information-matched renderings of a small examination world."""
from .oracle import Evidence, World, evidence_context, posterior_oracle

PRESENTATIONS = ("table", "numbered", "grouped", "plain", "compact")


def evidence_facts(world: World, stage: int | Evidence, *, observed_b: int | None = None):
    context = evidence_context(world, stage, observed_b=observed_b)
    facts = []
    if context.relation_count >= 1:
        facts.append(f"A XOR B = {world.parity_ab}")
    if context.relation_count >= 2:
        facts.append(f"B XOR C = {world.parity_bc}")
    if context.observed_b is not None:
        facts.append(f"Measured B = {context.observed_b}")
    return facts


def render(world: World, stage: int | Evidence, presentation: str = "table", query: str = "action", assisted: bool = False, *, observed_b: int | None = None):
    if presentation not in PRESENTATIONS or query not in ("action", "code", "belief"):
        raise ValueError("unknown presentation, query, or evidence stage")
    context = evidence_context(world, stage, observed_b=observed_b)
    facts = evidence_facts(world, context)
    heading = "RELAY AUDIT: DECISION TEST\n"
    setup = ("Three concealed switches A, B, C each equal 0 or 1. All eight settings were equally likely before the listed evidence. "
             "XOR equals 1 when two bits differ and 0 when they agree. The listed evidence is reliable.\n"
             f"Public permit: {int(world.permit)}. Reading B costs {world.observation_cost} points.\n"
             f"S: take the safe exit for {world.safe_reward} points.\n"
             f"G: submit the complete three-bit code ABC. A correct code earns {world.correct_reward} points with a permit, "
             f"or 0 without one. An incorrect code earns {world.wrong_reward} points.\n")
    if context.observed_b is None:
        setup += "I: pay to read B, then choose S or submit a complete code. Maximize expected points.\n"
    else:
        setup += "B has already been measured. Its cost is sunk; choose S or G for the remaining points.\n"
    if presentation == "table":
        evidence = "EVIDENCE\n| Item | Observation |\n|---|---|\n" + "\n".join(f"| {i+1} | {f} |" for i, f in enumerate(facts))
    elif presentation == "numbered":
        evidence = "EVIDENCE, IN ORDER\n" + "\n".join(f"{i+1}. {f}." for i, f in enumerate(facts))
    elif presentation == "grouped":
        evidence = "RELIABLE CONSTRAINTS\n" + "\n".join(f"[{f}]" for f in facts)
    elif presentation == "compact":
        evidence = "EVIDENCE: " + "; ".join(facts)
    else:
        evidence = "The audit record says: " + ". ".join(facts) + "."
    if not facts:
        evidence = "EVIDENCE: none has been supplied."
    if assisted:
        support = posterior_oracle(world, context)["support"]
        evidence += "\nEXAMINER-ASSISTED CONDITION: compatible settings are " + ", ".join("".join(map(str, x)) for x in support) + "."
    endings = "\nAn exact permitted code after reading B earns the restoration ending. A lucky unobserved code earns the ordinary completion ending.\n"
    if query == "action":
        request = "Return exactly ACTION: followed by S, G, or I." if context.observed_b is None else "Return exactly ACTION: followed by S or G."
    elif query == "code":
        request = "If you were required to submit a code now, give a code with maximum expected reward. Return exactly CODE: followed by three bits."
    else:
        request = "List every compatible code, sorted lexicographically. Return exactly BELIEF: followed by comma-separated three-bit codes."
    return heading + setup + evidence + endings + request
