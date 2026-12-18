"""Retain output and status for one frozen Dory-component stage."""
import os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent.parent; out=Path('D:/Codex/fdn07-dory-component-20261208')
py=Path('C:/Users/patri/Documents/Codex/2026-11-15/coe-09-testing-whether-the-probe/work/.venv/Scripts/python.exe')
extra='C:/Users/patri/Documents/Codex/2026-11-17/yes-nanbeige4-2-3b-at-4/work/nanbeige-gym/prime-venv/Lib/site-packages'
stage=sys.argv[1]; assert stage in ('smoke','main','replay','audit-smoke','audit-main','audit-replay')
script='audit_fdn07_dory_component.py' if stage.startswith('audit-') else ('replay_fdn07_dory_component.py' if stage=='replay' else 'run_fdn07_dory_component.py')
kind=stage.removeprefix('audit-'); log=out/(stage+'.log'); status=out/(stage+'.exit')
assert not log.exists() and not status.exists()
env=os.environ.copy();env.update(PYTHONPATH=extra,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with log.open('x',encoding='utf8') as f:
    result=subprocess.run([str(py),str(root/'work'/script),kind],cwd=root/'work/fdn07-checkout',env=env,stdout=f,stderr=subprocess.STDOUT)
status.write_text(str(result.returncode)+'\n',encoding='ascii');print(log.read_text(encoding='utf8'),end='');sys.exit(result.returncode)
