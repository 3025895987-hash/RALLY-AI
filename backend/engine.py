"""Serialize GPU phases across local sites and briefly retain loaded model weights.

Workers accept paths via the parent process's stdin. Each request uses an unpublished, empty scratch folder.
"""
import atexit
from contextlib import contextmanager
import errno
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


@contextmanager
def _device(progress):
    """A process exit also releases this lock. Never unlink an active lock file."""
    from . import adapter
    name = 'rally-gpu' if os.name == 'nt' else 'rally-gpu-' + str(os.getuid())
    with (Path(tempfile.gettempdir()) / (name + '.lock')).open('a+b') as file:
        while True:
            adapter._check_stop(progress)
            try:
                if os.name == 'nt':
                    import msvcrt
                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(.15)
        yield


def _signature(kind, python, cwd):
    from . import adapter
    if kind == 'track':
        files = [cwd / 'probe.py', cwd / 'tracknet.npz', adapter.BACKEND / 'fast_track.py']
    else:
        weights = cwd.parents[1] / 'models/racketpose'
        files = [cwd / 'infer.py', cwd / 'network.py', weights / 'det.npz',
                 weights / 'pose.npz', weights / 'sha256.json']
    return (python, cwd, os.getenv('CUDA_VISIBLE_DEVICES'), os.getenv('NVIDIA_TF32_OVERRIDE'),
            *(adapter._digest(path) for path in [Path(__file__), *files]))


class _Worker:
    """One job at a time. A timed-out or cancelled process is never recycled."""
    def __init__(self, kind):
        self.kind = kind
        self.lock = threading.Lock()
        self.process = self.timer = self.key = None

    def _discard(self):
        from . import adapter
        if self.timer:
            self.timer.cancel()
        worker, self.process = self.process, None
        if worker:
            try:
                worker.stdin.close()
                worker.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                adapter._terminate(worker)

    def close(self):
        with self.lock:
            self._discard()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._discard()

    def execute(self, args, work, cwd, timeout, progress, poll, idle):
        from . import adapter
        with self.lock:
            if self.timer:
                self.timer.cancel()
            try:
                key = _signature(self.kind, args[0], cwd)
                adapter._check_stop(progress)
                if self.process is None or self.process.poll() is not None or key != self.key:
                    self._discard()
                    self.key = key
                    self.process = subprocess.Popen(
                        [args[0], '-B', '-u', str(Path(__file__).resolve()), self.kind],
                        cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, creationflags=adapter._FLAGS,
                        env={**os.environ, 'PYTHONUTF8': '1'})
                worker = self.process
                # Adapter creates a new private work directory for every request.
                done = work / '.inference-complete'
                done.unlink(missing_ok=True)
                video = args[args.index('--video') + 1] if self.kind == 'racket' else None
                request = json.dumps([str(work), video]) + '\n'
                adapter._check_stop(progress)
                try:
                    worker.stdin.write(request.encode('ascii'))
                    worker.stdin.flush()
                except OSError as exc:
                    # A closed Windows pipe can report EINVAL rather than EPIPE.
                    raise BrokenPipeError('inference worker disconnected') from exc
                deadline = time.monotonic() + timeout
                while not done.exists():
                    adapter._check_stop(progress)
                    if worker.poll() is not None:
                        raise BrokenPipeError('inference worker exited')
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(args, timeout)
                    if poll:
                        poll()
                    time.sleep(.1)
                adapter._check_stop(progress)
                self.timer = threading.Timer(idle, self._expire)
                self.timer.daemon = True
                self.timer.start()
            except BaseException:
                self._discard()
                raise


_workers = {kind: _Worker(kind) for kind in ('track', 'racket')}


def close():
    for worker in _workers.values():
        worker.close()


def run(kind, args, work, timeout, progress, *, cwd, poll=None):
    from . import adapter
    with _device(progress):
        # Keep command-line benchmark invocations isolated by default.
        warm = getattr(progress, 'warm', getattr(progress, 'stopping', None) is not None)
        default = '120' if warm else '0'
        try:
            idle = int(os.getenv('RALLY_WARM_SECONDS', default))
        except ValueError:
            idle = 0
        if idle > 0 and kind in _workers and (kind != 'track' or os.getenv('RALLY_FAST_TRACK') != '0'):
            try:
                _workers[kind].execute(args, work, cwd, timeout, progress, poll, idle)
                return
            except BrokenPipeError:
                logging.warning('Warm %s worker exited, retrying in a fresh interpreter', kind)
                # Never consume output from a failed request.
                (work / ('track.json' if kind == 'track' else 'rackets.json')).unlink(missing_ok=True)
        if poll is None:
            adapter._run(args, timeout, progress, cwd=cwd)
        else:
            adapter._run(args, timeout, progress, cwd=cwd, poll=poll)


def _serve(kind):
    sys.path.insert(1, str(Path.cwd()))  # fast_track comes from the backend
    if kind == 'track':
        import probe
        import fast_track
        import torch
        if not fast_track.supported(probe) or not torch.cuda.is_available():
            return  # the parent runs the original CPU detector
        model = probe.model('cuda')
    else:
        import infer
        # Same configuration and provenance as benchmark/racket_v1/infer.py.
        infer.cv2.setNumThreads(2)
        infer.torch.set_num_threads(3)
        infer.torch.backends.cudnn.allow_tf32 = True
        hashes = {f.name: infer.sha(f) for f in [
            infer.WEIGHTS / 'det.npz', infer.WEIGHTS / 'pose.npz',
            infer.HERE / 'network.py', infer.HERE / 'infer.py']}
        expected = json.loads((infer.WEIGHTS / 'sha256.json').read_bytes())
        if any(hashes[n] != expected[n] for n in ('det.npz', 'pose.npz')):
            raise ValueError('Model digest mismatch')
        model = infer.RacketPose(device='cuda' if infer.torch.cuda.is_available() else 'cpu')
    for line in sys.stdin:
        directory, video = json.loads(line)
        work = Path(directory)
        if kind == 'track':
            if not fast_track.track(work, probe, model=model):
                return
        else:
            infer.run(model, Path(video), work / 'rackets.json', hashes, infer.BATCH)
        (work / '.inference-complete').touch()


if __name__ == '__main__':
    _serve(sys.argv[1])
else:
    atexit.register(close)
