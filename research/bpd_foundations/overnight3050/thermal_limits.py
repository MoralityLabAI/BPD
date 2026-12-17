"""Compute a fail-closed user and hardware GPU temperature ceiling."""
import re,subprocess

FIELDS=('GPU Shutdown Temp','GPU Slowdown Temp','GPU Max Operating Temp',
        'GPU Target Temperature Specification')

def parse_hardware_limits(text):
    result={}
    for label in FIELDS:
        match=re.search(r'^\s*'+re.escape(label)+r'\s*:\s*(\d+)\s*C\s*$',text,re.MULTILINE)
        if match:result[label]=int(match.group(1))
    if not result:raise ValueError('no hardware temperature thresholds available')
    return result

def effective_limit(requested,text):
    if type(requested) is not int or not 1<=requested<=87:raise ValueError('temperature limit must be 1..87 C')
    limits=parse_hardware_limits(text)
    return min(requested,*limits.values()),limits

def query_limit(requested):
    text=subprocess.check_output(['nvidia-smi','-i','0','-q','-d','TEMPERATURE'],text=True,timeout=10)
    return effective_limit(requested,text)
