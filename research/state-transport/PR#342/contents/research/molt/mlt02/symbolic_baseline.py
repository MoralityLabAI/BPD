"""Exploratory exact lexical replacement and same-suffix capacity audit."""
from collections import defaultdict
import json
from run import rosters, execute
r=rosters()
pairs=r["development_pairs"]
result=[]
for cut in (1,2,4,8):
    k=cut-1
    donor_count=reset_count=no_reset_donor=0
    for p in pairs:
        a,b=p["recipient"],p["donor"]
        suffix=b["word"][-k:] if k else ""
        reset=any(op in "ZO" for op in suffix)
        state=b["state"] if cut==8 else execute(a["initial"],(a["word"][:-k] if k else a["word"])+suffix)
        ok=state==b["state"]
        donor_count+=ok
        reset_count+=reset
        no_reset_donor+=ok and not reset
    row=dict(cut=cut,lexical_donor=donor_count,donor_suffix_reset=reset_count,no_reset_pairs=len(pairs)-reset_count,no_reset_lexical_donor=no_reset_donor)
    if cut<8:
        groups=defaultdict(lambda:[0,0])
        for w in r["development_words"]:
            for initial in (0,1):
                groups[w[-k:] if k else ""][execute(initial,w)]+=1
        row["identical_suffix_max_disjoint_pairs"]=sum(min(g) for g in groups.values())
    result.append(row)
print(json.dumps(result,indent=2))
