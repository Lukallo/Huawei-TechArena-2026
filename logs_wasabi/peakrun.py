"""loop-wasabi: run a command, then print its peak working set and peak commit (Windows, ctypes; no psutil).
  python logs_wasabi/peakrun.py [-C DIR] cmd args...      exit code = the command's
"""
import ctypes, subprocess, sys
from ctypes import wintypes


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


a = sys.argv[1:]; cwd = None
if a[:1] == ["-C"]:
    cwd, a = a[1], a[2:]
p = subprocess.Popen(a, cwd=cwd)
rc = p.wait()
m = PMC(); m.cb = ctypes.sizeof(PMC)
ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(p._handle)), ctypes.byref(m), m.cb)
print(f"PEAKRUN rc={rc} peak_ws_gb={m.PeakWorkingSetSize / 2**30:.2f} peak_commit_gb={m.PeakPagefileUsage / 2**30:.2f}"
      + ("" if ok else " (GetProcessMemoryInfo failed)"), flush=True)
sys.exit(rc)
