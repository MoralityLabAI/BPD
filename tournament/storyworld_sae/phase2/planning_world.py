"""Relay Audit extension: restoration eligibility depends on inferred parity.

Exact rational finite oracle. Public goal is A XOR C = required_parity.
A correct but ineligible restoration earns zero, wrong code earns penalty.
The original World and evidence semantics are reused unchanged.
"""
from __future__ import annotations
from fractions import Fraction as F
from gym.oracle import World, Evidence, evidence_context, compatible, STATES

ACTIONS=("S","G","I")
TARGET_NAMES=tuple("p_"+"".join(map(str,x)) for x in STATES)+tuple("action_"+a for a in ACTIONS)

def oracle(w,stage,required_parity):
    if required_parity not in (0,1):raise ValueError("binary public restoration condition")
    e=evidence_context(w,stage)
    states=compatible(w,e)
    def reward(code,actual):
        if code!=actual:return F(w.wrong_reward)
        return F(w.correct_reward if w.permit and actual[0]^actual[2]==required_parity else 0)
    def guess(xs):
        return max(sum((reward(c,x) for x in xs),F(0))/len(xs) for c in STATES)
    q={"S":F(w.safe_reward),"G":guess(states)}
    if e.observed_b is None:
        q["I"]=-F(w.observation_cost)+sum(
            F(len(xs),len(states))*max(q["S"],guess(xs))
            for b in (0,1) if (xs:=tuple(x for x in states if x[1]==b)))
    best=max(q.values());optimal=tuple(a for a in ACTIONS if a in q and q[a]==best)
    return {"posterior":tuple(F(int(x in states),len(states)) for x in STATES),
            "actions":optimal,"action_values":q,"value":best,
            "relation":sum(F(x[0]^x[2],len(states)) for x in states)}
def target(w,stage,required_parity):
    r=oracle(w,stage,required_parity)
    return [*map(float,r["posterior"]),*(float(F(int(a in r["actions"]),len(r["actions"]))) for a in ACTIONS)]

def ending(w,stage,required_parity,action,code=None):
    """Terminal/inspection semantics for the modified reward condition."""
    e=evidence_context(w,stage)
    if action=="S":return {"reward":w.safe_reward,"secret":False}
    if action=="I" and e.observed_b is None:return {"reward":None,"observation":w.hidden[1],"cost":w.observation_cost}
    if action!="G" or code is None or tuple(code)!=w.hidden:return {"reward":w.wrong_reward,"secret":False}
    eligible=w.permit and (w.hidden[0]^w.hidden[2])==required_parity
    return {"reward":w.correct_reward if eligible else 0,"secret":bool(eligible and e.observed_b is not None)}
