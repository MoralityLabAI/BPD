"""Replay the archived hosted replies through the previously frozen oracle scorer."""
import argparse,importlib.util,json,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('legacy_sampler',type=Path);p.add_argument('evidence',type=Path);p.add_argument('--new-payoff',action='store_true');a=p.parse_args()
    spec=importlib.util.spec_from_file_location('trn08_legacy_sampler',a.legacy_sampler);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    lines=[json.loads(x) for x in (a.evidence/'wire.jsonl').read_text().splitlines()]; lookup={(r['case_id'],r['phase']):r for r in lines}
    if len(lookup)!=len(lines):raise ValueError('duplicate wire response')
    def playback(prompt,cid,phase):
        row=lookup.pop((cid,phase),None)
        if row is not None and (row['prompt']!=prompt or row['prompt_sha256']!=m.digest(prompt.encode())):raise ValueError('prompt integrity failure')
        return row
    if a.new_payoff:
        w=m.World(root_id='TRN08-NEW-PAYOFF-001',split='train',parity_ab=1,parity_bc=0,hidden=(0,1,1),permit=True,observation_cost=2,safe_reward=1,correct_reward=9,wrong_reward=-5)
    else:
        w=m.World(root_id='TRN08-FRESH-HOSTED-000',split='train',parity_ab=1,parity_bc=0,hidden=(0,1,1),permit=True,observation_cost=1)
    results=[m.evaluate(playback,w,stage,condition) for stage,condition in ((3,'belief_table'),(3,'code_table'),(3,'action_table'),(2,'action_table'))]
    if lookup or results!=json.loads((a.evidence/'results.json').read_text()):raise ValueError('oracle replay mismatch')
    print(json.dumps({'wire_requests':len(lines),'cases':len(results),'oracle_replay_exact':True,'terminal_secrets':sum(bool(r.get('terminal_secret')) for r in results)}))
if __name__=='__main__':main()
