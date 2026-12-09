"""Record a scoped source/receipt collision search for fixed exploratory seeds."""
import argparse,json,subprocess
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cmd=['rg','--pcre2','-n',r'(?<![\d.])22730(?:0[1-9]|1[0-2]|9[12])(?!\d)',
         'research/bpd_foundations','mechinterp','-g','*.py','-g','*.json','-g','*.md',
         '-g','!TRM_DEPTH_TRANSFER_PLAN.md','-g','!scan_depth_seeds.py','--max-count','1']
    run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    out={'command':cmd,'rg_exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
         'scope':'checked local repository source and text receipts only; not every historical branch',
         'dev_roots':list(range(2273001,2273013)),'smoke_roots':[2273091,2273092]}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    if run.returncode!=1 or run.stdout:raise SystemExit('seed collision found or search error')
    print(json.dumps({'status':'PASS','scope':out['scope']}))
if __name__=='__main__':main()
