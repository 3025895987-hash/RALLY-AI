"""Exercise real worker lifecycles and inter-process locking without GPU models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import adapter, engine


# These stand-ins run in a separate interpreter with a temporary model directory.
_PROBE = """
from pathlib import Path
def model(device):
    return [Path('tracknet.npz').read_text(), 0]
"""

_FAST_TRACK = """
import json
import sys

def supported(probe):
    return True

def track(work, probe, model):
    model[1] += 1
    (work / 'track.json').write_text(json.dumps(model))
    if work.name == 'pending':
        sys.stdin.readline()  # interrupted worker exits when the parent closes stdin
        return False
    return work.name != 'failed'
"""


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        worker_script = self.root / "engine.py"
        worker_script.write_bytes(Path(engine.__file__).read_bytes())
        self.enterContext(patch.object(engine, "__file__", str(worker_script)))
        self.enterContext(patch.object(adapter, "BACKEND", self.root))
        self.enterContext(patch.object(tempfile, "gettempdir", return_value=str(self.root)))
        self.enterContext(patch.dict(os.environ, RALLY_FAST_TRACK="1", RALLY_WARM_SECONDS="30"))
        (self.root / "probe.py").write_text(_PROBE)
        (self.root / "fast_track.py").write_text(_FAST_TRACK)
        (self.root / "torch.py").write_text("from types import SimpleNamespace\n"
                                            "cuda = SimpleNamespace(is_available=lambda: True)\n")
        (self.root / "tracknet.npz").write_text("v1")
        self.progress = SimpleNamespace(stopping=threading.Event())
        self.worker = engine._Worker("track")
        self.addCleanup(self.worker.close)
        self.enterContext(patch.dict(engine._workers, track=self.worker))

    def run_job(self, name, timeout=10, poll=None):
        work = self.root / name
        work.mkdir()
        args = [sys.executable, "-B", "bridge.py", "track", str(work)]
        engine.run("track", args, work, timeout, self.progress, cwd=self.root, poll=poll)
        return json.loads((work / "track.json").read_bytes())

    def test_reuse_until_model_or_source_changes(self):
        self.assertEqual(self.run_job("训练 一"), ["v1", 1])
        first = self.worker.process
        self.assertEqual(self.run_job("训练 二"), ["v1", 2])
        self.assertIs(first, self.worker.process)
        (self.root / "tracknet.npz").write_text("v2")
        self.assertEqual(self.run_job("new-weights"), ["v2", 1])
        self.assertIsNotNone(first.poll())
        second = self.worker.process
        (self.root / "probe.py").write_text(_PROBE.replace(", 0]", ", 5]"))
        self.assertEqual(self.run_job("new-source"), ["v2", 6])
        self.assertIsNotNone(second.poll())

    def test_idle_timer_reaps_only_current_process(self):
        self.run_job("warm")
        old_timer = self.worker.timer
        self.run_job("again")
        process = self.worker.process
        with patch.object(threading, "current_thread", return_value=old_timer):
            self.worker._expire()
        self.assertIsNone(process.poll())
        with patch.object(threading, "current_thread", return_value=self.worker.timer):
            self.worker._expire()
        self.assertIsNotNone(process.poll())
        self.assertIsNone(self.worker.process)

    def test_cancellation_discards_running_worker(self):
        self.run_job("warm")
        first = self.worker.process
        with self.assertRaises(InterruptedError):
            self.run_job("pending", poll=self.progress.stopping.set)
        self.assertIsNone(self.worker.process)
        self.assertIsNotNone(first.poll())
        self.progress.stopping.clear()
        self.assertEqual(self.run_job("retry"), ["v1", 1])

    def test_timeout_discards_running_worker(self):
        self.run_job("warm")
        first = self.worker.process
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_job("pending", timeout=0)
        self.assertIsNone(self.worker.process)
        self.assertIsNotNone(first.poll())

    def test_failed_worker_output_not_reused_on_fallback(self):
        def run_fresh(args, *unused, **kwargs):
            target = Path(args[-1]) / "track.json"
            self.assertFalse(target.exists())
            target.write_text("[42]")

        with patch.object(adapter, "_run", side_effect=run_fresh) as fallback:
            self.assertEqual(self.run_job("failed"), [42])
        fallback.assert_called_once()
        self.assertIsNone(self.worker.process)

    def test_racket_signature_covers_code_and_weights(self):
        cwd = self.root / "benchmark" / "racket_v1"
        weights = self.root / "models" / "racketpose"
        cwd.mkdir(parents=True)
        weights.mkdir(parents=True)
        files = [cwd / "network.py", cwd / "infer.py", weights / "det.npz",
                 weights / "pose.npz", weights / "sha256.json"]
        for path in files:
            path.write_bytes(b"original")
        key = engine._signature("racket", sys.executable, cwd)
        for path in files:
            path.write_bytes(b"modified")
            changed = engine._signature("racket", sys.executable, cwd)
            self.assertNotEqual(changed, key, path)
            key = changed

    def test_interprocess_exclusion_and_cancel_wait(self):
        # Force cancellation only if the child actually encountered a busy lock.
        script = """
import sys, tempfile, threading
from types import SimpleNamespace
from backend import engine
tempfile.tempdir = sys.argv[1]
stop = threading.Event()
engine.time.sleep = lambda delay: stop.set()
try:
    with engine._device(SimpleNamespace(stopping=stop)):
        print('acquired')
except InterruptedError:
    print('cancelled')
"""

        def try_lock():
            output = subprocess.check_output(
                [sys.executable, "-B", "-c", script, str(self.root)],
                cwd=Path(__file__).resolve().parents[1], timeout=10, creationflags=adapter._FLAGS)
            return output.strip()

        with engine._device(self.progress):
            self.assertEqual(try_lock(), b"cancelled")
        self.assertEqual(try_lock(), b"acquired")
