"""Derive the established supervisor with an additional fail-closed C: guard."""
from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'thermal_supervisor.py').read_text()
old="'output_disk_free_bytes':shutil.disk_usage(out.parent).free,"
assert s.count(old)==1
s=s.replace(old,old+"'system_disk_free_bytes':shutil.disk_usage('/mnt/c').free,")
old="elif sample['output_disk_free_bytes'] < a.disk_reserve_gib * 1024**3:"
assert s.count(old)==1
s=s.replace(old,"elif sample['system_disk_free_bytes'] < 1 * 1024**3:\n                    reason = 'system_disk_reserve'\n                "+old)
old="reason = 'monitor_failure:' + type(exc).__name__"
assert s.count(old)==1
s=s.replace(old,old+" + ':' + str(exc)")
p=root/'thermal_supervisor_balanced.py'
if p.exists():raise FileExistsError(p)
p.write_text(s,encoding='utf8',newline='\n')
print('Prepared D: output supervisor with separate 1 GiB C: stop.')
