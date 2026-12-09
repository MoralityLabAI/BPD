"""Check continuation supervisors, expected failures, artifacts and output cap."""
import argparse,json
from pathlib import Path

NAMES=('additional-family-freeze additional-family-collect additional-family-score additional-family-audit '
 'depth-seed-scan depth-transfer-smoke depth-transfer-smoke-audit depth-transfer-dev depth-transfer-dev-audit '
 'depth-transfer-dev-audit-record depth-transfer-fd64 paired-one-block-smoke paired-one-block-smoke-audit '
 'paired-one-block-dev paired-one-block-dev-audit fresh-one-block-geometry-bind fresh-one-block-translated '
 'fresh-one-block-direct fresh-one-block-shuffled_correspondence fresh-one-block-shuffled_key '
 'fresh-one-block-audit-1 fresh-one-block-audit-2 lape-index-invariance lape-index-invariance-audit '
 'lape-prompt-variants lape-prompt-variants-score lape-prompt-variants-audit theta-subspace-overlap '
 'theta-subspace-overlap-audit lens-block-allocation lens-block-allocation-audit fit-block-scaling '
 'fit-block-scaling-audit block-only-baselines block-only-baselines-audit r-block-rank-spectrum '
 'r-block-rank-spectrum-audit r-input-columns r-input-columns-audit lens-input-scale lens-input-scale-audit '
 'target-column-subspace target-column-subspace-audit z-scale-smoke z-scale-smoke-audit z-scale-dev '
 'z-scale-dev-audit z-scale-dev-score z-scale-dev-score-audit z-scale-mechanism z-scale-mechanism-audit '
 'z-gradient-decomposition z-gradient-decomposition-audit r-upstream-smoke r-upstream-smoke-audit '
 'r-upstream-dev r-upstream-dev-audit r-upstream-dev-score r-upstream-dev-score-audit '
 'branch-switch-dev branch-switch-score branch-switch-audit').split()
EXPECTED_FAILURES={'depth-transfer-dev-audit','depth-transfer-dev-audit-record','depth-transfer-fd64','z-scale-dev-audit'}
ARTIFACTS={'additional-family-audit.json':True,'depth-transfer-dev/audit.json':False,'depth-transfer-dev/fd64.json':False,
 'paired-one-block-dev/audit.json':True,'fresh-one-block-geometry/fresh-one-block-audit-1.json':None,
 'lape-index-invariance-audit.json':True,'lape-prompt-variants-audit.json':True,'theta-subspace-overlap-audit.json':True,
 'lens-block-allocation-audit.json':True,'fit-block-scaling-audit.json':True,'block-only-baselines-audit.json':True,
 'r-block-rank-spectrum-audit.json':True,'r-input-columns-audit.json':True,'lens-input-scale/audit.json':True,
 'target-column-subspace-audit.json':True,'z-scale-dev/audit.json':False,'z-scale-dev/scores-audit.json':True,
 'z-scale-mechanism-audit.json':True,'z-gradient-decomposition-audit.json':True,'r-upstream-dev/audit.json':True,
 'r-upstream-dev/scores-audit.json':True,'branch-switch-scores/audit.json':True}
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[];problems=[]
    for name in NAMES:
        path=a.base/'logs'/name/'supervisor.json'
        if not path.is_file():problems.append('missing supervisor '+name);continue
        r=json.loads(path.read_text(encoding='utf8'));wanted=1 if name in EXPECTED_FAILURES else 0
        if r.get('exit_code')!=wanted or r.get('stop_reason') is not None or r.get('effective_temperature_limit_c')!=87:problems.append('unexpected supervisor status '+name)
        if r.get('maximum_sampled_temp_c',999)>87 or r.get('minimum_sampled_available_bytes',0)<2*1024**3 or r.get('peak_sampled_rss_bytes',0)>4*1024**3:problems.append('resource threshold violation '+name)
        rows.append({'name':name,'exit_code':r.get('exit_code'),'max_temp_c':r.get('maximum_sampled_temp_c'),
                     'peak_rss_bytes':r.get('peak_sampled_rss_bytes'),'minimum_available_bytes':r.get('minimum_sampled_available_bytes')})
    artifacts={}
    for path,wanted in ARTIFACTS.items():
        data=json.loads((a.base/path).read_text(encoding='utf8'))
        actual=(data['direct']['status']=='PASS' and data['shuffled']['status']=='PASS') if wanted is None else data.get('passed')
        expected=True if wanted is None else wanted;artifacts[path]=actual
        if actual is not expected:problems.append('unexpected artifact status '+path)
    def size(root,exclude=()):
        total=0
        for pth in root.rglob('*'):
            if pth.is_file() and not any(x in pth.relative_to(root).parts for x in exclude):total+=pth.stat().st_size
        return total
    staged=size(a.base,('inputs','runtime','hf-cache'))+size(a.bundle)+size(a.original)
    if staged>2*1024**3:problems.append('conservative output cap exceeded')
    out={'passed':not problems,'problems':problems,'n_supervisors':len(rows),'expected_failed_audits':sorted(EXPECTED_FAILURES),
         'maximum_sampled_temp_c':max(x['max_temp_c'] for x in rows),'peak_sampled_rss_bytes':max(x['peak_rss_bytes'] for x in rows),
         'minimum_sampled_available_bytes':min(x['minimum_available_bytes'] for x in rows),'conservative_output_bytes':staged,
         'output_size_scope':'provisioning outputs excluding immutable checkpoint inputs/runtime/cache plus entire research bundle and original gradient export; duplicate receipts counted',
         'artifacts':artifacts,'supervisors':rows}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({k:out[k] for k in ('passed','problems','n_supervisors','maximum_sampled_temp_c','peak_sampled_rss_bytes','minimum_sampled_available_bytes','conservative_output_bytes')}))
    if problems:raise ValueError('continuation audit failed; witness retained')
if __name__=='__main__':main()
