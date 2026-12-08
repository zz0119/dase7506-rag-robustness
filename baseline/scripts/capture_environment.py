import ctypes, json, os, platform, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, write_json

class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total_phys',ctypes.c_ulonglong),
              ('avail_phys',ctypes.c_ulonglong),('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),
              ('total_virtual',ctypes.c_ulonglong),('avail_virtual',ctypes.c_ulonglong),('avail_extended',ctypes.c_ulonglong)]

if __name__=='__main__':
    memory=MemoryStatus(); memory.length=ctypes.sizeof(memory)
    memory_ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) if os.name=='nt' else False
    cpu=platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    exe=ROOT/'runtime/llama-b12973/llama-server.exe'
    version=subprocess.run([str(exe),'--version'],capture_output=True,text=True,encoding='utf-8',errors='replace')
    write_json(ROOT/'reports/environment.json',{'python_version':sys.version,'platform':platform.platform(),
           'cpu':cpu,'logical_cpus':os.cpu_count(),'total_memory_bytes':memory.total_phys if memory_ok else None,
           'runtime_version_stdout':version.stdout,'runtime_version_stderr':version.stderr,'gpu_layers_used':0})
    print('Local environment captured')
