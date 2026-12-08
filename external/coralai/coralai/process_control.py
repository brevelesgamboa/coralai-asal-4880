"""Owned containment: POSIX sessions and Windows kill-on-close Job Objects.

A Windows bootstrap waits on a pipe until assignment succeeds. The real
command cannot spawn descendants before containment. Windows cleanup uses
the retained process handle rather than reopening a possibly reused PID.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class WindowsJob:
    def __init__(self, kernel=None):
        import ctypes as c
        if kernel is None:
            kernel = c.WinDLL('kernel32', use_last_error=True)
            H, D, B = c.c_void_p, c.c_uint32, c.c_int
            for name, args, result in [
                ('CreateJobObjectW', [H, c.c_wchar_p], H),
                ('SetInformationJobObject', [H, c.c_int, H, D], B),
                ('AssignProcessToJobObject', [H, H], B),
                ('TerminateJobObject', [H, D], B), ('CloseHandle', [H], B)]:
                f = getattr(kernel, name);f.argtypes=args;f.restype=result
        self.kernel, self.handle = kernel, None
        class Basic(c.Structure):
            _fields_ = [('process_time', c.c_int64), ('job_time', c.c_int64), ('flags', c.c_uint32),
                ('min_working', c.c_size_t), ('max_working', c.c_size_t), ('active', c.c_uint32),
                ('affinity', c.c_size_t), ('priority', c.c_uint32), ('scheduling', c.c_uint32)]
        class Limits(c.Structure):
            _fields_ = [('basic', Basic), ('io', c.c_uint64*6), ('process_memory', c.c_size_t),
                ('job_memory', c.c_size_t), ('peak_process', c.c_size_t), ('peak_job', c.c_size_t)]
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:raise OSError('CreateJobObjectW failed')
        limits = Limits();limits.basic.flags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            self.close();raise OSError('Could not configure owned Windows job')

    def assign(self, process):
        # CPython 3.11 retains this authoritative process handle. Keep the one
        # platform-specific Popen detail isolated here, without PID reopening.
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise OSError('Could not contain worker in a Windows Job Object; command was not started')

    def terminate(self):
        if self.handle and not self.kernel.TerminateJobObject(self.handle, 1):
            raise OSError('Could not stop owned Windows job')

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle);self.handle=None


def proc_info(pid):
    """Optional Linux ownership evidence; no import dependency on /proc."""
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
        return (int(fields[1]), int(fields[2]), int(fields[3]), fields[19], fields[0])
    except (OSError, ValueError, IndexError):return None


def descendants(pid):
    if not sys.platform.startswith('linux'):return {}
    try:paths = list(Path('/proc').iterdir())
    except OSError:return {}
    table = {int(p.name): proc_info(p.name) for p in paths if p.name.isdigit()}
    found, parents = {}, {pid}
    while parents:
        children = {p: row for p,row in table.items() if row and row[0] in parents and p not in found}
        found.update(children);parents=set(children)
    return found


def launch_owned(argv, *, popen=subprocess.Popen, platform=None, job_factory=WindowsJob, **kwargs):
    platform = platform or os.name
    if platform != 'nt':
        process = popen(argv, start_new_session=True, **kwargs)
        process._coralai_owned = True
        pid = getattr(process, 'pid', None)
        process._coralai_identity = proc_info(pid) if type(pid) is int else None
        return process
    job = job_factory();process=None
    try:
        process = popen([sys.executable, str(Path(__file__).resolve()), '--child'],
            stdin=subprocess.PIPE, creationflags=0x00000200, **kwargs)
        job.assign(process)
        process._coralai_job=job;process._coralai_windows_job=True
        process.stdin.write((json.dumps(list(map(os.fspath, argv)), ensure_ascii=False)+'\n').encode('utf-8'))
        process.stdin.close()
        return process
    except BaseException:
        try:
            if process is not None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        finally:
            try:
                if process is not None:
                    try:process.stdin.close()
                    except (OSError, ValueError):pass
                    handle = getattr(process, '_handle', None)
                    if handle is not None and process.returncode is not None and hasattr(handle, 'Close'):
                        handle.Close();process._handle=None
            finally:job.close()
        raise


def stop_owned(process, timeout=5):
    job = getattr(process, '_coralai_job', None)
    if isinstance(job, WindowsJob) or getattr(process, '_coralai_windows_job', False) is True:
        try:job.terminate();process.wait(timeout=timeout)
        finally:release_process(process)
        return
    if os.name == 'nt':raise ValueError('Refusing to terminate a Windows process without an owned job')
    pid = process.pid
    if type(pid) is not int or pid in (os.getpid(), os.getppid()) or pid <= 1:
        raise ValueError('Refusing to stop an unowned process')
    initial = proc_info(pid)
    recorded = getattr(process, '_coralai_identity', None)
    if recorded is not None and initial is not None and recorded[3] != initial[3]:
        raise ValueError('Owned worker identity changed')
    if initial and (initial[1] != pid or initial[2] != pid):
        raise ValueError('Worker is not an isolated session leader')
    members = descendants(pid)
    if initial:members[pid] = initial
    elif getattr(process, '_coralai_owned', False) is not True:
        try:
            if os.getpgid(pid) != pid:raise ValueError('Worker is not an isolated group leader')
        except ProcessLookupError:return
    def send(sig):
        groups = set()
        for child, info in members.items():
            now = proc_info(child)
            if now and now[3] == info[3] and now[4] != 'Z':groups.add(now[1])
        if not sys.platform.startswith('linux') and process.returncode is None:groups.add(pid)
        try:parent_group = os.getpgid(os.getppid())
        except ProcessLookupError:parent_group = None
        for group in groups:
            if group in (os.getpgrp(), parent_group) or group <= 1:
                raise ValueError('Refusing to signal the GUI or parent process group')
            try:os.killpg(group, sig)
            except ProcessLookupError:pass
    send(signal.SIGTERM)
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        process.poll()
        if not any((now:=proc_info(child)) and now[3]==info[3] and now[4]!='Z' for child,info in members.items()):break
        time.sleep(.02)
    send(signal.SIGKILL)
    try:process.wait(timeout=max(1, timeout))
    finally:release_process(process)


def release_process(process):
    job = getattr(process, '_coralai_job', None)
    if isinstance(job, WindowsJob) or getattr(process, '_coralai_windows_job', False) is True:
        job.close();process._coralai_job=None;process._coralai_windows_job=False
        handle = getattr(process, '_handle', None)
        if handle is not None and process.returncode is not None and hasattr(handle, 'Close'):
            handle.Close();process._handle=None


def child_main():
    line = sys.stdin.buffer.readline()
    if not line:return 1  # Owner exited before containment; start nothing.
    argv=json.loads(line)
    if not isinstance(argv, list) or not argv or any(not isinstance(s,str) for s in argv):return 1
    return subprocess.call(argv, stdin=subprocess.DEVNULL)


if __name__ == '__main__':
    if sys.argv[1:] != ['--child']:raise SystemExit('Internal worker bootstrap')
    raise SystemExit(child_main())
