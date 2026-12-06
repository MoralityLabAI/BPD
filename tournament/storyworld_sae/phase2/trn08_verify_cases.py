"""Independently parse and solve TRN-08 prompts and verify tokenizer custody."""
import argparse,hashlib,json,re
from pathlib import Path
from itertools import product
import numpy as np
from tokenizers import Tokenizer

def main():
 p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('tokenizer',type=Path);p.add_argument('out',type=Path);a=p.parse_args();tokenizer=Tokenizer.from_file(str(a.tokenizer));rows=json.loads(a.plan.read_text());seen=set();checked=[]
 for row in rows:
  text=row['prompt'];family=row['family']; label=row['label_text']
  if family=='pointer_three_hop':
   m=re.fullmatch(r'Follow the arrows exactly: ([A-F]) points to ([A-F]); ([A-F]) points to ([A-F]); ([A-F]) points to ([A-F])\. Starting at ([A-F]), the destination after three arrows is',text)
   if not m:raise ValueError('pointer parse')
   A,B,C,D,E,F,start=m.groups();edges={A:B,C:D,E:F};x=edges[start];x=edges[x];middle=x;final=edges[x]
   if label!=' '+middle or row['final']!=final:raise ValueError('pointer oracle')
  elif family=='relational_lineage':
   m=re.fullmatch(r'In the lineage, ([A-F]) is parent of ([A-F]); ([A-F]) is parent of ([A-F]); ([A-F]) is parent of ([A-F])\. The great-grandchild of ([A-F]) is',text)
   if not m:raise ValueError('lineage parse')
   A,B,C,D,E,F,start=m.groups();edges={A:B,C:D,E:F};middle=edges[edges[start]];final=edges[middle]
   if label!=' '+middle or row['final']!=final:raise ValueError('lineage oracle')
  elif family=='boolean_relay':
   m=re.fullmatch(r'Switch audit ([A-F])([A-F])([A-F]): ([A-F]) and ([A-F]) are (different|the same); ([A-F]) and ([A-F]) are (different|the same)\. ([A-F]) is (ON|OFF)\. The state of ([A-F]) is',text)
   if not m:raise ValueError('relay parse')
   A,B,C,A1,B1,ab,B2,C1,bc,B3,obs,C2=m.groups()
   if (A,B,C)!=(A1,B1,C1) or B!=B2 or B!=B3 or C!=C2:raise ValueError('relay naming')
   worlds=[x for x in product((0,1),repeat=3) if (x[0]^x[1])==(ab=='different') and (x[1]^x[2])==(bc=='different') and x[1]==(obs=='ON')]
   if len(worlds)!=1 or label!=(' ON' if worlds[0][0] else ' OFF') or row['final']!=worlds[0][2]:raise ValueError('relay oracle')
  elif family=='arithmetic_add_double':
   m=re.fullmatch(r'For calculation [A-F]{3}, first add (\d+) and (\d+), then double the result\. The final result is',text)
   if not m:raise ValueError('arithmetic parse')
   x,y=map(int,m.groups());middle=x+y
   if label!=str(middle) or row['final']!=middle*2:raise ValueError('arithmetic oracle')
  else:raise ValueError('unknown family')
  ids=tokenizer.encode(text).ids;gold=tokenizer.encode(label,add_special_tokens=False).ids
  if ids!=row['token_ids'] or gold!=[row['label_id']] or row['read_position']!=len(ids)-1:raise ValueError('tokenizer mismatch')
  ph=hashlib.sha256(text.encode()).hexdigest();th=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()
  if ph!=row['prompt_sha256'] or th!=row['token_ids_sha256'] or (ph,th) in seen:raise ValueError('identity mismatch')
  seen.add((ph,th));checked.append({'case_id':row['case_id'],'family':family,'split':row['split'],'label_id':gold[0]})
 a.out.write_text(json.dumps({'cases_checked':len(checked),'unique_prompt_and_token_pairs':len(seen),'checks':checked},indent=2)+'\n');print('independently parsed and verified',len(checked),'cases')
if __name__=='__main__':main()
