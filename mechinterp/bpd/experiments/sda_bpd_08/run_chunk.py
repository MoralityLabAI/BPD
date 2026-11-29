"""Restartable root-by-root driver for the frozen SDA08 campaign."""
import gzip,json,sys,pathlib
from concurrent.futures import ProcessPoolExecutor
import pilot
ARMS=('dense','block8','wide16','known16','known','random','prefix','target','residual','sham0','sham1','sham2','sham3')
REGIMES=('local','rank2','moving','anisotropic','permutation')
OUT=pathlib.Path(__file__).resolve().parent/'roots'
OUT.mkdir(exist_ok=True)
def run(root):
    pilot.lib.threads(1);path=OUT/f'{root}.json.gz'
    if path.exists():return root
    rr={}
    for j,g in enumerate(REGIMES):
        data=pilot.stream(root,j);rr[g]={a:pilot.run_arm(root,j,a,data) for a in ARMS}
    row={'id':f'sda08-dev-{root}','regimes':rr}
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',compresslevel=1) as f:json.dump(row,f,separators=(',',':'))
    tmp.replace(path)
    return root
if __name__=='__main__':
    start,end=map(int,sys.argv[1:3]);assert 1000<=start<end<=1064
    with ProcessPoolExecutor(max_workers=4) as pool:
        for root in pool.map(run,range(start,end)):print(root,flush=True)
