"""Windows job-object cap and wall deadline for a CPU worker process."""
import argparse
import ctypes
from ctypes import wintypes
import json
import queue
import threading
import subprocess
import sys
import time

LIMIT = 6 * 1024**3

class BASIC(ctypes.Structure):
    _fields_ = [('PerProcessUserTimeLimit',ctypes.c_int64),('PerJobUserTimeLimit',ctypes.c_int64),('LimitFlags',wintypes.DWORD),('MinimumWorkingSetSize',ctypes.c_size_t),('MaximumWorkingSetSize',ctypes.c_size_t),('ActiveProcessLimit',wintypes.DWORD),('Affinity',ctypes.c_size_t),('PriorityClass',wintypes.DWORD),('SchedulingClass',wintypes.DWORD)]
class IO(ctypes.Structure):
    _fields_ = [(name,ctypes.c_uint64) for name in ('ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
class EXTENDED(ctypes.Structure):
    _fields_ = [('BasicLimitInformation',BASIC),('IoInfo',IO),('ProcessMemoryLimit',ctypes.c_size_t),('JobMemoryLimit',ctypes.c_size_t),('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]


def run(command, timeout=25, ready=False, setup_timeout=120):
    if ready and timeout > 25: raise ValueError('arm deadline cannot exceed 25 seconds')
    if sys.platform != 'win32': raise RuntimeError('Windows job-object enforcement required')
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.argtypes=[ctypes.c_void_p,wintypes.LPCWSTR]; k.CreateJobObjectW.restype=wintypes.HANDLE
    k.SetInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]; k.SetInformationJobObject.restype=wintypes.BOOL
    k.AssignProcessToJobObject.argtypes=[wintypes.HANDLE,wintypes.HANDLE]; k.AssignProcessToJobObject.restype=wintypes.BOOL
    k.QueryInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p]; k.QueryInformationJobObject.restype=wintypes.BOOL
    k.CloseHandle.argtypes=[wintypes.HANDLE]
    k.GetProcessWorkingSetSizeEx.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(wintypes.DWORD)]; k.GetProcessWorkingSetSizeEx.restype=wintypes.BOOL
    k.SetProcessWorkingSetSizeEx.argtypes=[wintypes.HANDLE,ctypes.c_size_t,ctypes.c_size_t,wintypes.DWORD]; k.SetProcessWorkingSetSizeEx.restype=wintypes.BOOL
    job=k.CreateJobObjectW(None,None)
    if not job: raise ctypes.WinError(ctypes.get_last_error())
    info=EXTENDED(); info.BasicLimitInformation.LimitFlags=0x8 | 0x100 | 0x200 | 0x2000; info.BasicLimitInformation.ActiveProcessLimit=1; info.ProcessMemoryLimit=LIMIT; info.JobMemoryLimit=LIMIT
    if not k.SetInformationJobObject(job,9,ctypes.byref(info),ctypes.sizeof(info)): raise ctypes.WinError(ctypes.get_last_error())
    start=time.monotonic()
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,creationflags=0x4)
    try:
        if not k.AssignProcessToJobObject(job,wintypes.HANDLE(child._handle)):
            child.kill(); child.communicate(); raise ctypes.WinError(ctypes.get_last_error())
        if not k.SetProcessWorkingSetSizeEx(wintypes.HANDLE(child._handle), 1024 * 1024, LIMIT, 0x4):
            child.kill(); child.communicate(); raise ctypes.WinError(ctypes.get_last_error())
        check=EXTENDED(); wsmin=ctypes.c_size_t(); wsmax=ctypes.c_size_t(); wsflags=wintypes.DWORD()
        valid_job=k.QueryInformationJobObject(job,9,ctypes.byref(check),ctypes.sizeof(check),None)
        valid_ws=k.GetProcessWorkingSetSizeEx(wintypes.HANDLE(child._handle),ctypes.byref(wsmin),ctypes.byref(wsmax),ctypes.byref(wsflags))
        if not valid_job or not valid_ws or check.JobMemoryLimit != LIMIT or check.ProcessMemoryLimit != LIMIT or wsmax.value != LIMIT or not (wsflags.value & 0x4):
            child.kill(); child.communicate(); raise RuntimeError(f'effective limits: job={valid_job}, ws={valid_ws}, joblimit={check.JobMemoryLimit}, proclimit={check.ProcessMemoryLimit}, wsmax={wsmax.value}, flags={wsflags.value}')
        # The process is created suspended, assigned to the capped job, then resumed.
        ntdll=ctypes.WinDLL('ntdll')
        ntdll.NtResumeProcess.argtypes=[wintypes.HANDLE]; ntdll.NtResumeProcess.restype=ctypes.c_long
        status_code=ntdll.NtResumeProcess(wintypes.HANDLE(child._handle))
        if status_code != 0:
            child.kill(); child.communicate(); raise OSError(f'NtResumeProcess failed: {status_code}')
        prefix=''
        if ready:
            lines=queue.Queue()
            threading.Thread(target=lambda: lines.put(child.stdout.readline()),daemon=True).start()
            try: prefix=lines.get(timeout=setup_timeout)
            except queue.Empty:
                child.kill(); out,err=child.communicate()
                return {'status':'setup_timeout','wall_seconds':time.monotonic()-start,'stdout':prefix+out,'stderr':err[-2000:]}
            if not prefix.startswith('READY '):
                child.kill(); out,err=child.communicate()
                return {'status':'setup_failed','wall_seconds':time.monotonic()-start,'stdout':prefix+out,'stderr':err[-2000:]}
            arm_start=time.monotonic()
        else: arm_start=start
        try: out,err=child.communicate(timeout=max(0,timeout-(time.monotonic()-arm_start))); status='completed' if child.returncode == 0 else 'failed'
        except subprocess.TimeoutExpired:
            child.kill(); out,err=child.communicate(); status='timeout'
        result=EXTENDED()
        if not k.QueryInformationJobObject(job,9,ctypes.byref(result),ctypes.sizeof(result),None): raise ctypes.WinError(ctypes.get_last_error())
        return {'status':status,'wall_seconds':time.monotonic()-start,'arm_wall_seconds':time.monotonic()-arm_start,'process_commit_limit_bytes':LIMIT,'hard_working_set_limit_bytes':wsmax.value,'working_set_flags':wsflags.value,'job_commit_limit_bytes':check.JobMemoryLimit,'peak_process_commit_bytes':result.PeakProcessMemoryUsed,'returncode':child.returncode,'stdout':prefix+out,'stderr':err[-2000:]}
    finally: k.CloseHandle(job)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); a=p.parse_args()
    print(json.dumps(run([sys.executable,'-m','mechinterp.bpd.experiments.probabilistic_recurrence.native_parity','--checkpoint',a.checkpoint]),indent=2))
