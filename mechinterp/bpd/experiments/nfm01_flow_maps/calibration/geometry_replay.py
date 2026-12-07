"""NFM-01F-G2: post-seed-audit disjoint geometry replay; same locked function."""
import json,time,platform
from concurrent.futures import ProcessPoolExecutor
from pilot_f import P, geometry_world, sha, torch, DEPS

def main():
    t=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(geometry_world,range(200,264)):
            rows.append(r);print(r['world'],flush=True)
    data=dict(schema='NFM-01F/geometry-replay/v1',source_sha256=sha(P/'geometry_replay.py'),pilot_sha256=sha(P/'pilot_f.py'),dependencies={n:sha(P.parent/n) for n in DEPS},python=platform.python_version(),torch=torch.__version__,workers=3,wall_s=time.perf_counter()-t,worlds=rows)
    (P/'geometry_replay.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
if __name__=='__main__':main()
