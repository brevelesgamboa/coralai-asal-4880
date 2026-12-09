"""No scientific workers: disposable Python children and a Windows API adapter."""
import os
import subprocess
import sys
import unittest
from unittest.mock import patch, Mock
from external.coralai.coralai.process_liveness import owner_alive, _windows_alive


class Kernel:
    def __init__(self, handle=123, error=0, code=259, query=True):
        self.handle, self.error, self.code, self.query = handle, error, code, query
        self.closed = []
    def OpenProcess(self, access, inherit, pid):
        assert access == 0x1000 and inherit is False
        return self.handle
    def last_error(self): return self.error
    def GetExitCodeProcess(self, handle, output):
        output._obj.value = self.code
        return self.query
    def CloseHandle(self, handle): self.closed.append(handle)


class LivenessTests(unittest.TestCase):
    def test_disposable_child_survives_queries_and_exit_is_detected(self):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            for _ in range(10): self.assertTrue(owner_alive(child.pid))
            self.assertIsNone(child.poll())
        finally:
            child.terminate()
            child.wait(timeout=5)
        self.assertFalse(owner_alive(child.pid))

    def test_missing_and_invalid(self):
        self.assertTrue(owner_alive(None))
        for value in (0, -1, True, '123', 2**32, 1.5):
            with patch('os.kill', side_effect=AssertionError('must not query invalid PID')):
                self.assertFalse(owner_alive(value))

    @unittest.skipIf(os.name == 'nt', 'POSIX adapter')
    def test_posix_inaccessible_and_absent(self):
        with patch('os.kill', side_effect=AssertionError): self.assertFalse(owner_alive(0xffffffff))
        with patch('os.kill', side_effect=PermissionError): self.assertTrue(owner_alive(123))
        with patch('os.kill', side_effect=ProcessLookupError): self.assertFalse(owner_alive(123))

    def test_windows_query_and_closed_handles(self):
        for code, alive in ((259, True), (0, False), (1, False)):
            kernel = Kernel(code=code)
            with patch('os.kill', side_effect=AssertionError('Windows must never signal')):
                self.assertEqual(_windows_alive(123, kernel), alive)
            self.assertEqual(kernel.closed, [123])

    def test_windows_missing_and_inaccessible(self):
        for error, alive in ((87, False), (5, True)):
            kernel = Kernel(handle=0, error=error)
            self.assertEqual(_windows_alive(123, kernel), alive)
            self.assertEqual(kernel.closed, [])
        with self.assertRaises(OSError): _windows_alive(123, Kernel(handle=0, error=6))

    def test_windows_failed_query_closes_handle(self):
        kernel = Kernel(query=False, error=6)
        with self.assertRaises(OSError): _windows_alive(123, kernel)
        self.assertEqual(kernel.closed, [123])

    def test_windows_dispatch_never_uses_kill(self):
        with patch('os.name', 'nt'), patch('os.kill', side_effect=AssertionError), \
                patch('external.coralai.coralai.process_liveness._windows_alive', return_value=True) as query:
            self.assertTrue(owner_alive(42))
            query.assert_called_once_with(42)

    def test_interactive_gate_stops_when_owner_is_gone(self):
        import json
        from pathlib import Path
        import tempfile
        from external.coralai.coralai.interactive import InteractiveControl
        with tempfile.TemporaryDirectory() as tmp:
            control=InteractiveControl.__new__(InteractiveControl)
            control.directory=Path(tmp)
            (control.directory/'request.json').write_text(json.dumps({'action':'resume'}))
            control.metadata={'interactive':{'owner_pid':-1}}
            control.publish=Mock();control.stopped=False
            self.assertFalse(control.gate(7))
            self.assertTrue(control.stopped)
            control.publish.assert_called_once_with(7,'stopping',force=True)
