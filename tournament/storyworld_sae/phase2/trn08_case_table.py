"""Expand frozen score arrays into explicit per-case, per-visit records."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();manifest=json.loads((a.run/'evaluation/manifest.json').read_text());labels=json.loads((a.run/'evaluation-labels.json').read_text());results=json.loads((a.run/'evaluation-results/results.json').read_text());records=[]
 for key,receipt in results['scores'].items():
  f=a.run/'evaluation-results'/(key+'.npz')
  with f.open('rb') as h: digest=hashlib.file_digest(h,'sha256').hexdigest()
  if digest!=receipt['arrays_sha256']:raise ValueError('score digest mismatch')
  with np.load(f,allow_pickle=False) as z:top=z['top_ids'];nll=z['nll'];radius=z['radius']
  for i,row in enumerate(manifest['rows']):
   target=labels[row['case_id']]
   for j,visit in enumerate((29,41)):
    ids=top[i,j].tolist();records.append({'fit':key,'case_id':row['case_id'],'root_id':row['root_id'],'family':row['family'],'visit':visit,'label_id':target,'top10':ids,'top1_correct':ids[0]==target,'top10_correct':target in ids,'nll':float(nll[i,j]),'relative_correction_radius':float(radius[i,j])})
 with a.out.open('w',encoding='utf-8',newline='\n') as f:
  for row in records:f.write(json.dumps(row,allow_nan=False)+'\n')
 print('wrote',len(records),'case-visit-fit rows')
if __name__=='__main__':main()
