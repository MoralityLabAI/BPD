"""Summarize sampled supervisor resources without treating absent samples as zero."""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('logs',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();result=[]
 for path in a.logs:
  rows=[json.loads(s) for s in path.read_text().splitlines()];final=next((x for x in reversed(rows) if x.get('final')),None)
  if not final:raise ValueError(f'incomplete supervisor log: {path}')
  gpu=[];alloc=[];reserved=[]
  for x in rows:
   if 'gpu_memory_mib' in x:
    try:gpu.append(int(x['gpu_memory_mib'].split(',')[0].strip()))
    except ValueError:pass
   if x.get('progress'):
    if 'cuda_allocated' in x['progress']:alloc.append(x['progress']['cuda_allocated'])
    if 'cuda_reserved' in x['progress']:reserved.append(x['progress']['cuda_reserved'])
  result.append({'log':path.name,'exit_code':final['exit_code'],'reason':final['reason'],'seconds':final['seconds'],'peak_process_tree_rss_bytes':final['peak_rss_bytes'],'peak_sampled_gpu_used_mib':max(gpu) if gpu else None,'peak_heartbeat_cuda_allocated_bytes':max(alloc) if alloc else None,'peak_heartbeat_cuda_reserved_bytes':max(reserved) if reserved else None,'gpu_after_exit':final.get('gpu_memory_mib_after_exit')})
 a.out.write_text(json.dumps({'scope':'process-tree RSS and device-wide GPU use are sampled; heartbeat allocator figures are not process peak statistics','runs':result},indent=2)+'\n')
if __name__=='__main__':main()
