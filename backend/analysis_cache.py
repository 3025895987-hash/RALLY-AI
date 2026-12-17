"""Verified, owner-scoped reuse of website jobs. No service is needed for offline runs.

SQLite publishes a small manifest with the job, never before the report commits.
Keep the original per-job artifacts and only persist one new intermediate, the
detector output before the contact/landing rules mutate it. No decoded frames.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmark"
WEIGHTS = HERE.parent / "models" / "racketpose"
VIDEO = "video.mp4"
BALL = ".ball-cache.json"
BASE = ".analysis-base.json"
POSE = "rackets.json"
IMAGES = ("cover.jpg", "near.jpg", "far.jpg")
PROFILES = {"backend.mix_upload:analyze"}
log = logging.getLogger("uvicorn.error")
current = ContextVar("analysis_cache", default=None)


def _local_code():
    # The parent Python process doesn't reload analysis functions on source edits.
    # A stale worker must not publish an old computation under a new code hash.
    sources = [*HERE.glob("*.py"), BENCH / "mix_profile.py"]
    for part in ("racket_merge", "racket_open", "racket_v1"):
        sources.extend((BENCH / part).glob("*.py"))
    return {p: hashlib.sha256(p.read_bytes()).digest() for p in sources
            if not p.name.startswith("test_") and p.is_file()}


_LOADED = _local_code()


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _versions(profile, corners):
    """Keys form a dependency graph: changing only geometry never invalidates a racket."""
    from . import adapter

    def hashes(root, *names):
        return {name: adapter._digest(root / name) for name in names}

    def optional(name):
        return adapter._digest(HERE / name) if (HERE / name).is_file() else None

    def settings(*names):
        return {k: os.environ.get(k) for k in names}

    tools = [adapter._digest(Path(shutil.which(name) or name)) for name in ("ffmpeg", "ffprobe")]
    video = _key(1, tools, hashes(HERE, "adapter.py", "analysis_cache.py"), sys.version,
                 settings("RALLY_MAX_SECONDS", "RALLY_MAX_FRAMES"))
    runtime = settings("CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "RALLY_WARM_SECONDS")
    ball = _key(video, hashes(adapter.MODELS, "probe.py", "tracknet.npz"), hashes(HERE, "bridge.py"),
                optional("fast_track.py"), optional("engine.py"), runtime,
                settings("RALLY_GPU_PYTHON", "RALLY_FAST_TRACK"))
    base = _key(ball, corners, settings("RALLY_PARALLEL"), hashes(HERE, "court.py", "movement.py"),
                hashes(adapter.MODELS, "rally_check.py", "yolov8n.onnx"))
    pose = _key(video, hashes(WEIGHTS, "det.npz", "pose.npz", "sha256.json"),
                hashes(BENCH / "racket_v1", "network.py", "infer.py"), optional("engine.py"),
                runtime, settings("RACKET_PYTHON"))
    report = _key(base, pose, profile, hashes(HERE, "ordered.py", "contact_review.py", "ball_pixels.py",
                                               "rebounds.py", "shot_segments.py", "mix_upload.py"),
                  hashes(BENCH, "mix_profile.py", "racket_open/provider.py", "racket_open/contact.py",
                         "racket_merge/margin.py", "racket_merge/continuity.py", "racket_merge/flight.py",
                         "racket_merge/provider.py"))
    report = _key(report, hashes(HERE, "terminal_bounce.py"))
    return dict(video=video, ball=ball, base=base, pose=pose, report=report)


def _copy(source, dest):
    """Do not overwrite any file in place, including a video linked by an earlier job."""
    if source == dest:
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        if source.name == VIDEO:
            try:
                os.link(source, path)
            except OSError:
                shutil.copyfile(source, path)
        else:
            shutil.copyfile(source, path)
        path.replace(dest)


def retain_image(session, folder, name):
    """Manual calibration must keep the user's original frame only if it is intact."""
    from . import adapter

    path = folder / name
    if session is None:  # Unchanged standalone behavior, with no queue manifest.
        return path.exists()
    expected = session.prior_images.get(name)
    return bool(expected and path.is_file() and adapter._digest(path) == expected)


class Cache:
    def __init__(self, folder):
        self.folder = folder
        self.keys = None
        self.source = None
        self.hits = set()
        self.has_base = False
        self.prior_images = {}

    def lookup(self, jobs, row, profile, corners):
        from . import adapter

        if os.getenv("RALLY_ANALYSIS_CACHE", "1") == "0" or _local_code() != _LOADED:
            return
        self.source = adapter._digest(self.folder / "input.bin")
        self.profile, self.corners = profile, corners
        self.keys = _versions(profile, corners)
        with jobs.db() as db:
            candidates = db.execute("""
                SELECT id,resultSlot,manifest FROM jobs JOIN analysis_cache ON id=job
                WHERE owner=? AND source=? AND (status='ready' OR id=?)
                ORDER BY (id=?) DESC, createdAt DESC""",
                (row["owner"], self.source, row["id"], row["id"])).fetchall()
        # Prefer an exact match, even if the most recent job used another calibration.
        best = None
        for candidate in candidates:
            folder = jobs.root / candidate["id"]
            report = "result-alt.json" if candidate["resultSlot"] else "result.json"
            try:
                entry = json.loads(candidate["manifest"])
                hits, files = self._valid(folder, report, entry)
                if candidate["id"] == row["id"] and "video" in hits:
                    self.prior_images = {name: entry["files"].get(name) for name in IMAGES}
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if len(hits) > len(self.hits):
                best = folder, report, files
                self.hits = hits
                if "report" in hits:
                    break
        if best is None:
            return
        folder, report, files = best
        for name in files:
            # A manual calibration refers to the existing job's cover.
            if corners and name in IMAGES and retain_image(self, self.folder, name):
                continue
            _copy(folder / name, self.folder / name)
        self.has_base = "base" in self.hits
        log.info("Reused analysis stages for %s: %s", row["id"], sorted(self.hits))
        if "report" in self.hits:
            # The immutable published file contains no job title, player choice or edits.
            return json.loads((folder / report).read_bytes())

    def _valid(self, folder, report, manifest):
        from . import adapter

        if not isinstance(manifest, dict) or manifest.get("source") != self.source:
            return set(), []
        keys, digests = manifest["keys"], manifest["files"]
        if not isinstance(keys, dict) or not isinstance(digests, dict):
            return set(), []

        def valid(stage, *names):
            if keys.get(stage) != self.keys[stage]:
                return False
            return all((folder / n).is_file() and adapter._digest(folder / n) == digests.get(n)
                       for n in names)

        if not valid("video", VIDEO):
            return set(), []
        hits, files = {"video"}, [VIDEO]
        if valid("ball", BALL):
            hits.add("ball")
            files.append(BALL)
            if valid("base", BASE, *IMAGES):
                hits.add("base")
                files.extend((BASE, *IMAGES))
        if valid("pose", POSE):
            hits.add("pose")
            files.append(POSE)
        if "base" in hits and "pose" in hits and valid("report", report):
            hits.add("report")
        return hits, files

    def save_base(self, result):
        if not self.keys:
            return
        try:
            data = json.dumps(result, allow_nan=False).encode()
            temp = self.folder / ".analysis-base.tmp"
            temp.write_bytes(data)
            temp.replace(self.folder / BASE)
            self.has_base = True
        except (OSError, ValueError, TypeError):
            log.warning("Skipping analysis intermediate for %s", self.folder.name, exc_info=True)

    def manifest(self, report, result):
        """Authorize only fully aligned immutable outputs. Each hit rechecks their hashes."""
        from . import adapter

        if not self.keys or not self.has_base:
            return None
        try:
            base, ball, pose = (json.loads((self.folder / n).read_bytes()) for n in (BASE, BALL, POSE))
            names = (VIDEO, BALL, BASE, POSE, *IMAGES, report.name)
            files = {n: adapter._digest(self.folder / n) for n in names}
            count = len(result["positions"])
            if not (count and count == len(ball["positions"]) == len(base["positions"]) == len(pose["frames"])
                    and len(base.get("_tracks", base["positions"])) == count
                    and math.isclose(result["fps"], pose["fps"], rel_tol=1e-5)
                    and result["fps"] == base["fps"]
                    and math.isclose(result["duration"], count / result["fps"], abs_tol=.001)
                    and ball["key"][0] == self.source
                    and files[VIDEO] == ball["video"] == pose["source_sha256"]):
                return None
            # Never promote a run straddling a model, configuration or input change.
            if (self.source != adapter._digest(self.folder / "input.bin")
                    or self.keys != _versions(self.profile, self.corners) or _local_code() != _LOADED):
                return None
            return json.dumps(dict(source=self.source, keys=self.keys, files=files))
        except (OSError, KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
            log.warning("Skipping analysis cache for %s", self.folder.name, exc_info=True)
            return None


@contextmanager
def for_job(jobs, row, folder, corners):
    """Restrict reuse to known website analyzers, scoped to this queue invocation."""
    analyzer = jobs.analyzer
    profile = f"{getattr(analyzer, '__module__', '')}:{getattr(analyzer, '__name__', '')}"
    if profile not in PROFILES:
        yield None, None
        return
    cache = Cache(folder)
    try:
        report = cache.lookup(jobs, row, profile, corners)
    except (OSError, ValueError, TypeError, KeyError):
        # A missing optional model/runtime or broken cache cannot block a fresh run.
        log.warning("Analysis cache unavailable for %s", row["id"], exc_info=True)
        cache, report = Cache(folder), None
    token = current.set(cache)
    try:
        yield cache, report
    finally:
        current.reset(token)
