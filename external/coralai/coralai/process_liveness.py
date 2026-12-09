"""Non-destructive owner queries shared by interactive and search workers."""
import errno
import os


def _windows_alive(pid, kernel=None):
    import ctypes
    from ctypes import wintypes
    if kernel is None:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        error = ctypes.get_last_error
    else:
        error = kernel.last_error
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        code = error()
        if code == 87:  # ERROR_INVALID_PARAMETER: PID no longer exists
            return False
        if code == 5:  # Access denied: cannot establish that the owner is gone
            return True
        raise OSError(code, 'Cannot query owner process')
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise OSError(error(), 'Cannot query owner exit status')
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel.CloseHandle(handle)


def owner_alive(pid):
    """Missing owner means monitoring is disabled; invalid IDs mean absent.

    Permission denied is conservatively alive. Windows only opens a query
    handle and reads exit status; it never signals or terminates a process.
    PID reuse remains possible because the launch format records only a PID.
    """
    if pid is None:
        return True
    if type(pid) is not int or not 0 < pid <= 0xffffffff:
        return False
    if os.name == 'nt':
        return _windows_alive(pid)
    if pid > 0x7fffffff:  # POSIX pid_t is signed; avoid Python conversion overflow.
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as error:
        if error.errno == errno.ESRCH:
            return False
        raise
    return True
