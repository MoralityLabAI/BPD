import json,sys
from pathlib import Path
from datetime import datetime,timedelta
src=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\astra-inkymini-lo-oped-lens-phase\work\swl-api');sys.path.insert(0,str(src))
from run import Sampler,World,evaluate,TZ
key=Path(r'C:\Users\patri\OneDrive\Desktop\tinker.txt.txt').read_text(encoding='utf-8-sig').strip()
if key.startswith('TINKER_API_KEY='):key=key.split('=',1)[1].strip().strip('\"\'')
if not key or any(x.isspace() for x in key):raise ValueError('credential file is not a single key')
out=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-hosted-fresh');out.mkdir(parents=True,exist_ok=True)
ledger=out/'wire.jsonl'
if ledger.exists():raise FileExistsError(ledger)
world=World(root_id='TRN08-NEW-PAYOFF-001',split='train',parity_ab=1,parity_bc=0,hidden=(0,1,1),permit=True,observation_cost=2,safe_reward=1,correct_reward=9,wrong_reward=-5)
sampler=Sampler(key,ledger,datetime.now(TZ)+timedelta(minutes=30),cap=None)
rows=[]
for stage,condition in [(3,'belief_table'),(3,'code_table'),(3,'action_table'),(2,'action_table')]:
    row=evaluate(sampler,world,stage,condition);rows.append(row)
    (out/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(row['case_id'],row['complete_response'],row['correct'],row.get('terminal_secret'),flush=True)
    if sampler.halt_status:break

