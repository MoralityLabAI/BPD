"""Separate exposed pilot tasks, server-only targets, and verified solutions."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent

def main():
    cases=[json.loads(x) for x in (H/'cover_gym.jsonl').read_text().splitlines()]
    out=H/'gym_export';out.mkdir(exist_ok=True)
    def write(name,rows):
        (out/name).write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows))
    write('tasks.jsonl',[{'id':x['id'],'split':x['split'],'alphabet':list(range(8)),'state_bound':x['bound'],'proposal':x['proposal'],'task':'Query membership; submit a policy and checked proof. Abstain if evidence or budget is insufficient.'} for x in cases])
    write('server_targets.jsonl',[{'id':x['id'],'teacher':x['target']} for x in cases])
    write('verified_demonstrations.jsonl',[{'id':x['id'],'split':x['split'],'proof':x['proof'],'solution':x['solution']} for x in cases])
    print('exported',len(cases),'exposed tasks, targets kept separate')
if __name__=='__main__':main()
