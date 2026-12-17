"""Independently replay pilot labels, root custody and balancing before capture."""
from collections import Counter,defaultdict
import hashlib,json,re,sys
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
DG=Path('C:/Users/patri/Documents/Codex/2026-11-28/get-dor/work/datagoblin')
sys.path.insert(0,str(DG))
from Agonist import agn02
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def interpret(x,definition):
    if m:=re.fullmatch(r'bit (\d) XOR= 1',definition):return x^(1<<int(m[1]))
    if m:=re.fullmatch(r'bit (\d) XOR= bit (\d)',definition):return x^(((x>>int(m[2]))&1)<<int(m[1]))
    if m:=re.fullmatch(r'swap bits (\d) and (\d)',definition):
        a,b=map(int,m.groups()); delta=((x>>a)^(x>>b))&1; return x^(delta<<a)^(delta<<b)
    raise ValueError('unrecognized Boolean definition')
def signature(a,b):
    keys=('available','required','safety_approved','source_fresh')
    return tuple(sorted(tuple(s[k] for k in keys) for s in (a,b)))
def main():
    spec=json.loads((OUT/'registration.json').read_text()); roots=json.loads((OUT/'roots.json').read_text())
    cases=[json.loads(s) for s in (OUT/'cases.jsonl').read_text().splitlines()]
    assert sha(OUT/'roots.json')==spec['roots_sha256'] and sha(OUT/'cases.jsonl')==spec['cases_sha256']
    prior=json.loads((OUT/'prior-agn-signatures.json').read_text())
    reserved={tuple(tuple(x) for x in item['signature']) for item in prior['pairs']}
    rootmap={r['root']:r for r in roots}; assert len(rootmap)==24 and len(cases)==96
    checks=Counter(); groups=defaultdict(list)
    for case in cases:
        root=rootmap[case['root']]; assert case['family']==root['family'] and case['split']==root['split']
        j=case['pair_member']
        if root['family']=='Boolean-4bit':
            x=root['starts'][j]
            for i in root['word']:x=interpret(x,root['definitions'][i])
            target=str(x&1)
        else:
            agn02.validate_root(root['world']); target=agn02.exact_actions(root['world'])[j]
            assert signature(root['world']['world_a']['state'],root['world']['world_b']['state']) not in reserved
        assert target==case['semantic_target'] and case['target_code']=='AB'[case['option_order'].index(target)]
        groups[(case['family'],case['split'],case['root'])].append(case); checks[case['family']]+=1
    for key,rows in groups.items():
        assert len(rows)==4 and Counter(x['target_code'] for x in rows)=={'A':2,'B':2}
        assert len({(x['pair_member'],tuple(x['option_order'])) for x in rows})==4
        assert len({x['semantic_target'] for x in rows})==2
    for family in ('Boolean-4bit','AGN-02'):
        train={r['root'] for r in roots if r['family']==family and r['split']=='train'}
        dev={r['root'] for r in roots if r['family']==family and r['split']=='development'}
        assert len(train)==8 and len(dev)==4 and not train&dev
    result={'status':'passed','roots':len(roots),'cases':len(cases),'cases_by_family':dict(checks),
            'checks':'Independent Boolean string interpreter and AGN-02 exact oracle; four prompt variants per root; root-disjoint split; balanced A/B; prior exposed AGN state pairs excluded.',
            'limitations':'Boolean and AGN each use a common synthetic task template; roots are not independent real-world domains. No protected final cohort opened.',
            'cases_sha256':spec['cases_sha256'],'roots_sha256':spec['roots_sha256']}
    path=OUT/'case-audit.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
