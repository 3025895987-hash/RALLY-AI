"""Local video -> existing TrackNet + rally_check -> JSON and browser media.

Each request owns a folder. Files other than input.bin are private until analyze
returns. The server is the only publisher of finished jobs.
"""
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from . import analysis_cache

BACKEND = Path(__file__).resolve().parent
MODELS = Path(os.getenv("RALLY_MODEL_DIR", BACKEND.parent / "models")).resolve()
_ENGINE = threading.Lock()
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_FORMATS = ["-protocol_whitelist", "file", "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"]
Progress = Callable[[int, str], None]

# Initial outline when court detection cannot establish a homography.
_DEFAULT = [[245.5, 106], [393, 106], [450, 282.5], [190.5, 282.5]]


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_stop(progress):
    stopping = getattr(progress, "stopping", None)
    if stopping is not None and stopping.is_set():
        raise InterruptedError("服务正在关闭")


@contextmanager
def _slot(progress):
    while not _ENGINE.acquire(timeout=0.2):
        _check_stop(progress)
    try:
        _check_stop(progress)
        yield
    finally:
        _ENGINE.release()


def _terminate(worker):
    if worker.poll() is not None:
        return
    if os.name == "nt":
        # A Windows venv's python.exe is a launcher. Leaving its interpreter
        # running would keep the decoded frame map open after shutdown.
        tool = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
        try:
            subprocess.run([str(tool), "/PID", str(worker.pid), "/T", "/F"],
                           timeout=4, capture_output=True, creationflags=_FLAGS)
        except (OSError, subprocess.TimeoutExpired):
            logging.warning("Could not stop child tree for %d", worker.pid)
    if worker.poll() is None:
        worker.kill()
    worker.wait()


def _run(args, timeout, progress, *, poll=None, cwd=None):
    """Poll a single owned process, including while decoding or loading weights."""
    _check_stop(progress)
    # Redirect to a file to avoid pipe waits on Windows when stopping a venv.
    with tempfile.TemporaryFile(dir=Path(args[-1]).parent) as log, subprocess.Popen(
        args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
        stderr=subprocess.STDOUT if cwd else subprocess.DEVNULL,
        creationflags=_FLAGS, env={**os.environ, "PYTHONUTF8": "1"},
    ) as worker:
        end = time.monotonic() + timeout
        try:
            while worker.poll() is None:
                _check_stop(progress)
                if time.monotonic() >= end:
                    raise subprocess.TimeoutExpired(args, timeout)
                if poll:
                    poll()
                try:
                    worker.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            _terminate(worker)
        _check_stop(progress)
        log.seek(0)
        output = log.read()
        if worker.returncode:
            raise subprocess.CalledProcessError(worker.returncode, args, output)
        return output


def _metadata(path: Path, progress: Progress):
    try:
        result = _run(
            ["ffprobe", "-v", "error", *_FORMATS, "-select_streams", "V:0", "-show_entries",
             "format=duration:stream=width,height,duration,nb_frames,avg_frame_rate,r_frame_rate",
             "-of", "json", str(path)],
            timeout=20, progress=progress)
        doc = json.loads(result)
        stream = doc["streams"][0]
        seconds = float(stream.get("duration", doc["format"].get("duration")))
        rate = stream.get("avg_frame_rate")
        fps = float(Fraction(rate if rate and rate != "0/0" else stream["r_frame_rate"]))
        if not (math.isfinite(seconds) and seconds > 0 and math.isfinite(fps) and fps > 0):
            raise ValueError
        frames = int(stream.get("nb_frames") or round(seconds * fps))
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, TypeError, ArithmeticError, KeyError, IndexError, subprocess.CalledProcessError):
        raise ValueError("无法读取录像，请选择可播放的 MP4、MOV、AVI 或 WebM 视频。") from None

    max_seconds = int(os.getenv("RALLY_MAX_SECONDS", "300"))
    max_frames = int(os.getenv("RALLY_MAX_FRAMES", "18000"))
    if seconds > max_seconds + 0.001:
        raise ValueError(f"录像时长超出限制，请选取 {max_seconds} 秒以内的片段。")
    if frames > max_frames:
        raise ValueError(f"录像超过 {max_frames} 帧，请选取较短的片段。")
    if min(width, height) < 16 or width * height > 4096 * 2304:
        raise ValueError("请使用分辨率不超过 4K 的网球录像。")
    if fps < 5 or fps > 240 or frames < 6 or seconds < 0.5:
        raise ValueError("请使用正常帧率、时长至少半秒的录像。")
    # probe.prepare uses an unpacked 640 x 360 BGR memory map. Reserve scratch
    # and media headroom before allocating it, including after CFR conversion.
    required = frames * 640 * 360 * 3 + path.stat().st_size + 512 * 1024**2
    if shutil.disk_usage(path.parent).free < required:
        raise ValueError("电脑存储空间不足，请清理后重试或选择较短的录像。")
    return fps, frames


def _video(source, video, fps, progress):
    # Normalize every upload to a constant frame rate for the overlay timeline.
    codec = [
        "-vf", "scale=w='min(iw,1920)':h='min(ih,1920)':force_original_aspect_ratio=decrease:"
               "force_divisible_by=2,setsar=1",
        "-fps_mode", "cfr", "-r", str(Fraction(fps).limit_denominator(100000)),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "17",
    ]
    try:
        _run(
            ["ffmpeg", "-v", "error", "-nostdin", "-xerror", *_FORMATS, "-i", str(source),
             "-map", "0:V:0", "-map", "0:a:0?", "-map_chapters", "-1", "-map_metadata", "-1",
             *codec, "-c:a", "aac", "-ac", "2", "-movflags", "+faststart", str(video)],
            timeout=600, progress=progress)
    except subprocess.CalledProcessError:
        raise ValueError("录像转码失败，请确认文件完整，或换用 MP4 格式。") from None


def _script(phase: str, work: Path, timeout: int, progress: Progress, count: int):
    executable = sys.executable
    if phase == "track":
        executable = os.getenv("RALLY_GPU_PYTHON", sys.executable)
    args = [executable, "-B", str(BACKEND / "bridge.py"), phase, str(work)]
    last = 0
    completed = work / ("player-frames" if phase == "events" else "completed")

    def report_frames():
        nonlocal last
        if completed.exists():
            done = completed.stat().st_size
            if done > last:
                last = done
                if phase == "events":
                    progress(85 + int(12 * done / count), f"追踪球员跑动 · {done}/{count} 帧")
                else:
                    progress(16 + int(67 * done / (count - 2)), f"追踪球路 · {done}/{count - 2} 帧")

    try:
        if phase == "track":
            from . import engine
            engine.run("track", args, work, timeout, progress, poll=report_frames, cwd=MODELS)
        else:
            _run(args, timeout, progress, poll=report_frames if phase == "events" else None, cwd=MODELS)
        return True
    except FileNotFoundError:
        raise ValueError("本机分析环境未就绪，请检查模型目录和运行环境。") from None
    except subprocess.CalledProcessError as error:
        if phase == "events" and error.returncode == 42:
            return False
        logging.error("Video worker %s failed: %s", phase, error.output.decode("utf-8", "replace")[-2000:])
        raise ValueError({"prepare": "录像解码失败，请检查视频完整性后重试。",
                          "track": "球路追踪失败，请检查电脑上的模型和运行环境后重试。",
                          "players": "球员追踪失败，请检查模型后重试。",
                          "events": "击球分析失败，请稍后重试。"}[phase])


def _parallel(work, progress, count, track_timeout, player_timeout):
    """Run both readers of the immutable frame map, report on the job thread."""
    def worker_progress(*_):
        pass  # Only the job thread should update the database.

    worker_progress.stopping = threading.Event()
    worker_progress.warm = getattr(progress, "stopping", None) is not None
    ball = work / "completed"
    players = work / "player-frames"
    progress(16, "追踪球路与球员")
    last = (0, 0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            tasks = [pool.submit(_script, phase, work, timeout, worker_progress, count)
                     for phase, timeout in (("track", track_timeout), ("players", player_timeout))]
            while tasks:
                done, tasks = wait(tasks, timeout=.2, return_when=FIRST_EXCEPTION)
                _check_stop(progress)
                for task in done:
                    task.result()
                b = max(last[0], ball.stat().st_size if ball.exists() else 0)
                p = max(last[1], players.stat().st_size if players.exists() else 0)
                if (b, p) != last:
                    last = b, p
                    progress(16 + int(43 * b / (count - 2) + 24 * p / count),
                             f"追踪球路 · {b}/{count - 2} 帧　球员 · {p}/{count} 帧")
        finally:
            # On error/shutdown _run will terminate and reap the other process
            # before the executor joins and the Windows frame map is removed.
            worker_progress.stopping.set()


def _detect(work, progress, count, positions, calibration):
    event_timeout = 600 + math.ceil(count * .1)
    if positions is not None:
        (work / "track.json").write_text(json.dumps(positions))
    else:
        track_timeout = max(240, int(os.getenv("RALLY_GPU_TIMEOUT", "3600")))
        if os.getenv("RALLY_PARALLEL", "1") != "0":
            _parallel(work, progress, count, track_timeout, event_timeout)
        else:
            progress(16, "追踪球路")
            _script("track", work, track_timeout, progress, count)
    progress(84, "识别场地、击球与落点" if calibration == "estimated" else "分析击球与落点")
    return _script("events", work, event_timeout, progress, count)


def _validated(corners):
    from math import isfinite
    try:
        points = [[float(x), float(y)] for x, y in corners]
        if len(points) != 4 or not all(isfinite(x) and isfinite(y) and 0 <= x <= 640 and 0 <= y <= 360
                                       for x, y in points):
            raise ValueError
        for i, (x, y) in enumerate(points):
            a, b = points[i - 1]
            c, d = points[(i + 1) % 4]
            if (x - a) * (d - y) - (y - b) * (c - x) < 1:
                raise ValueError
        return points
    except (ValueError, TypeError, OverflowError):
        raise ValueError("球场四角位置不正确，请按远左、远右、近右、近左的顺序调整。") from None


def _analyze(folder: Path, progress: Progress, corners: list | None, work: Path, enriched=False):
    session = analysis_cache.current.get()
    if session and session.has_base:
        progress(84, "读取球路与场地")
        return json.loads((folder / analysis_cache.BASE).read_bytes())
    if enriched:
        (work / "enrich").touch()
    progress(4, "读取录像")
    source = folder / "input.bin"
    fps, _ = _metadata(source, progress)
    fingerprint = (session and session.source) or _digest(source)
    calibration = "estimated" if corners is None else "manual"
    points = _DEFAULT if corners is None else _validated(corners)
    request = {"fallback": points} if calibration == "estimated" else points
    (work / "corners.json").write_text(json.dumps(request))
    if not all((MODELS / f).is_file() for f in ["probe.py", "rally_check.py", "tracknet.npz", "yolov8n.onnx"]):
        raise ValueError("缺少本机识别模型，请补齐模型文件后重试。")
    key = [fingerprint, _digest(MODELS / "probe.py"), _digest(MODELS / "tracknet.npz")]
    cache = folder / ".ball-cache.json"
    video = folder / "video.mp4"
    if session:
        # Website jobs may only read verified files from a successfully committed analysis.
        reuse = "video" in session.hits
        previous = json.loads(cache.read_bytes()) if "ball" in session.hits else {}
    else:
        # Standalone research scripts use their own paired, job-local TrackNet cache.
        try:
            previous = json.loads(cache.read_text("utf-8"))
            reuse = (previous["key"] == key and video.exists() and previous["video"] == _digest(video))
        except (OSError, ValueError, TypeError, KeyError):
            reuse = False
    prepared = work / "frames.mp4"
    if reuse:
        try:
            os.link(video, prepared)
        except OSError:
            shutil.copyfile(video, prepared)
    else:
        progress(7, "准备视频回放")
        _video(source, prepared, fps, progress)
    fps, count = _metadata(prepared, progress)
    progress(12, "读取视频帧")
    _script("prepare", work, 600, progress, count)
    track = work / "track.json"
    positions = previous.get("positions") if reuse else None
    if len(positions or []) != count:
        positions = None
    has_hits = _detect(work, progress, count, positions, calibration)
    _check_stop(progress)
    # A cold website retry may still need these fresh positions for racket-only recovery.
    if positions is None and (session is not None or has_hits or not video.exists() or reuse):
        saved = work / "cache.json"
        saved.write_text(json.dumps({"key": key, "video": _digest(prepared),
                                    "positions": json.loads(track.read_text())}))
        if not reuse:
            prepared.replace(video)
        saved.replace(cache)
    if not has_hits:
        if not analysis_cache.retain_image(session, folder, "cover.jpg") and (work / "cover.jpg").is_file():
            (work / "cover.jpg").replace(folder / "cover.jpg")
        raise ValueError("未识别到击球，请调整球场四角后重试，或选择更清晰的对打录像。")
    result = json.loads((work / "result.json").read_text())
    if result.get("calibration") != "auto":
        result.update(corners=points, calibration=calibration)
    for name in ["cover.jpg", "near.jpg", "far.jpg"]:
        # Cached manual adjustments still refer to the exact cover the user edited.
        if not reuse or result["calibration"] == "auto" or not analysis_cache.retain_image(session, folder, name):
            (work / name).replace(folder / name)
    progress(98, "生成个人报告")
    if session:
        session.save_base(result)
    return result


def analyze(folder: Path, progress: Progress, corners: list | None = None, *, enriched=False) -> dict:
    """Process one input using one local inference slot. Do not publish partial results."""
    folder = folder.resolve()
    if not (folder / "input.bin").is_file():
        raise ValueError("录像文件不存在，请重新上传。")
    try:
        with _slot(progress), tempfile.TemporaryDirectory(prefix=".work-", dir=folder) as tmp:
            return _analyze(folder, progress, corners, Path(tmp), enriched)
    except subprocess.TimeoutExpired:
        raise ValueError("分析超时，请缩短录像后重试。") from None
    except FileNotFoundError:
        raise ValueError("缺少视频处理工具或文件，请检查后重试。") from None
    except InterruptedError:
        raise
    except OSError:
        raise ValueError("电脑无法写入录像，请检查存储空间和文件权限。") from None
