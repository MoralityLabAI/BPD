"""Bind reconstructed historical root effects and shams to pinned EvalMath."""
import argparse,hashlib,json,subprocess,sys
from fractions import Fraction
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--evalmath',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    native=ROOT/'research/bpd_foundations/overnight3050/receipts/fdn07_native_audit/report.json'
    sham=ROOT/'research/bpd_foundations/overnight3050/receipts/fdn07_sham_audit/report.json'
    for path in (native,sham):
        rel=path.relative_to(ROOT).as_posix()
        expected=subprocess.check_output(['git','rev-parse','HEAD:'+rel],text=True,cwd=ROOT).strip()
        actual=subprocess.check_output(['git','hash-object',str(path)],text=True,cwd=ROOT).strip()
        if expected!=actual:raise ValueError('committed audit receipt mismatch: '+rel)
    source=a.evalmath/'skills/evalmath-mechinterp-power/scripts/preflight.py'
    commit=subprocess.check_output(['git','-C',str(a.evalmath),'rev-parse','HEAD'],text=True).strip()
    blob=subprocess.check_output(['git','-C',str(a.evalmath),'hash-object',str(source)],text=True).strip()
    if commit!='814bc8f4bdac895f13c2811a204ba711503b8516' or blob!='bc45006d675378ab963aae42dd3270939e25e150':
        raise ValueError('EvalMath source pin mismatch')
    manifest_path=a.archive/'raw-manifest.json';manifest=json.loads(manifest_path.read_text())
    expected=next(x for x in manifest['files'] if x['path']=='fdn07/pilot.json')
    original=a.archive/'fdn07/pilot.json'
    if original.stat().st_size!=expected['bytes'] or sha(original)!=expected['sha256']:raise ValueError('pilot archive mismatch')
    pilot=json.loads(original.read_text());primary=json.loads(native.read_text());controls=json.loads(sham.read_text())
    if primary['status']!='PASS' or controls['status']!='PASS':raise ValueError('audits did not pass')
    if [r['seed'] for r in primary['roots']]!=list(range(1261201,1261213)) or [r['seed'] for r in controls['roots']]!=list(range(1261201,1261213)):
        raise ValueError('unexpected audit root roster')
    if [int(r['unit_id']) for r in pilot['pilot']]!=list(range(1261201,1261213)):
        raise ValueError('unexpected pilot root roster')
    for p_row,n_row,s_row in zip(pilot['pilot'],primary['roots'],controls['roots']):
        effect=Fraction(n_row['scores']['maximin6']-n_row['scores']['mean6'],128)
        if Fraction(p_row['paired_effect'])!=effect or len(p_row['sham_effects'])!=6:
            raise ValueError('primary effect mismatch: '+p_row['unit_id'])
        if [Fraction(x) for x in p_row['sham_effects']]!=[Fraction(str(x)) for x in s_row['sham_contrasts']]:
            raise ValueError('sham effect mismatch: '+p_row['unit_id'])
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'pilot.json').write_bytes(original.read_bytes())
    command=[sys.executable,str(source),'--pilot',str((a.out/'pilot.json').resolve()),'--report','--strict','--out',str((a.out/'report.json').resolve())]
    run=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    (a.out/'stdout.log').write_text(run.stdout,encoding='utf8');(a.out/'stderr.log').write_text(run.stderr,encoding='utf8')
    (a.out/'strict_exit.txt').write_text(str(run.returncode)+'\n')
    binding={'scope':'historical development preflight; no new roots or confirmation authorization',
             'matched_root_effects':12,'matched_root_sham_contrasts':72,
             'native_audit_sha256':sha(native),'sham_audit_sha256':sha(sham),
             'archive_manifest_sha256':sha(manifest_path),'original_pilot_sha256':sha(original),
             'evalmath_commit':commit,'preflight_git_blob':blob,'preflight_sha256':sha(source),
             'source_sha256':sha(Path(__file__)),'strict_exit':run.returncode,'command':command}
    if (a.out/'report.json').exists():binding['report_sha256']=sha(a.out/'report.json')
    (a.out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
    if run.returncode not in (0,2) or 'report_sha256' not in binding:
        raise RuntimeError('preflight execution failed; strict exit '+str(run.returncode))
    report=json.loads((a.out/'report.json').read_text())
    print(json.dumps({'strict_exit':run.returncode,'verdict':report.get('verdict'),
                      'statistical_gate':report.get('statistical_gate'),'pilot_worlds':report.get('pilot_worlds')}))
if __name__=='__main__':main()
