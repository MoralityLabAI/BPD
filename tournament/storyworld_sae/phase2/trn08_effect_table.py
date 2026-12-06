"""Expand held-out effect predictions into root/visit relative errors."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from .constrained_lens import centered_effect_bank

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();r=json.loads((a.run/'results.json').read_text());m,_,E,audit=centered_effect_bank(a.run/'bank/manifest.json',r['effect_audit']['monitor_ids']);root_ids=sorted({x['root_id'] for x in m['rows']});out=[]
 for key,rec in r['scores'].items():
  f=a.run/(key+'-effects.npz');
  with f.open('rb') as h:d=hashlib.file_digest(h,'sha256').hexdigest()
  if d!=rec['predicted_sha256']:raise ValueError('effect prediction digest mismatch')
  with np.load(f,allow_pickle=False) as z:pred=z['predicted']
  for root in root_ids:
   ix=[i for i,x in enumerate(m['rows']) if x['root_id']==root];den=float(np.mean(E[ix]**2))
   for t,visit in enumerate((29,41)):
    mse=float(np.mean((pred[ix,t]-E[ix])**2));out.append({'fit':key,'root_id':root,'visit':visit,'mse':mse,'zero_reference_mse':den,'relative_mse':mse/den if den>1e-16 else None})
 with a.out.open('w',encoding='utf-8',newline='\n') as f:
  for row in out:f.write(json.dumps(row,allow_nan=False)+'\n')
 print('wrote',len(out),'effect root-visit-fit rows')
if __name__=='__main__':main()
