from pathlib import Path

root = Path(__file__).resolve().parent
src = (root / 'thermal_supervisor.py').read_text()
old = "reason = 'monitor_failure:' + type(exc).__name__"
assert src.count(old) == 1
dst = root / 'thermal_supervisor_relay.py'
if dst.exists():
    raise FileExistsError(dst)
dst.write_text(src.replace(old, old + " + ':' + str(exc)"), encoding='utf-8', newline='\n')
shell = root / 'run_long_relay_cpu_supervised.sh'
text = shell.read_text()
assert text.count('thermal_supervisor.py') == 1
shell.write_text(text.replace('thermal_supervisor.py', 'thermal_supervisor_relay.py'), encoding='utf-8', newline='\n')
print('Detailed, fail-closed monitor prepared.')
