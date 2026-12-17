"""Build a single MP4 download from validated offsets in a local playback file."""

import json
import math
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Annotated

from fastapi import HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field


SLOT = threading.BoundedSemaphore(1)
MAX_BYTES = 56 * 1024 * 1024
SECOND = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
LOCAL_MP4 = ["-protocol_whitelist", "file", "-f", "mov"]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ranges: list[tuple[SECOND, SECOND]] = Field(min_length=1, max_length=12)

    def ordered(self, duration):
        merged = []
        for start, end in sorted(self.ranges):
            # Player and container durations may differ by one frame at the end.
            if end > duration + 0.04 or min(end, duration) - start < 0.099999:
                raise HTTPException(422, "片段需在录像范围内，且时长不少于 0.1 秒")
            end = min(end, duration)
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        if sum(end - start for start, end in merged) > 120.000001:
            raise HTTPException(422, "集锦最长 120 秒，请减少选中的回合")
        return merged


def _probe(source):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", *LOCAL_MP4, "-show_entries",
        "stream=codec_type,duration:format=duration", "-of", "json", str(source),
    ], stderr=subprocess.DEVNULL, timeout=6, creationflags=HIDDEN))
    tracks = info["streams"]
    video = next(track for track in tracks if track["codec_type"] == "video")
    duration = float(video.get("duration", info["format"].get("duration")))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError
    return duration, any(track["codec_type"] == "audio" for track in tracks)


def _render(source, ranges, with_audio, output):
    args = ["ffmpeg", "-v", "error", "-nostdin", "-filter_complex_threads", "2"]
    filters = []
    inputs = []
    for i, (start, end) in enumerate(ranges):
        args += ["-threads", "1", "-ss", f"{start:.6f}", "-t", f"{end-start:.6f}",
                 *LOCAL_MP4, "-i", str(source)]
        filters.append(f"[{i}:v:0]setpts=PTS-STARTPTS[v{i}]")
        inputs.append(f"[v{i}]")
        if with_audio:
            filters.append(f"[{i}:a:0]asetpts=PTS-STARTPTS[a{i}]")
            inputs.append(f"[a{i}]")
    audio = "[audio]" if with_audio else ""
    filters.append(f"{''.join(inputs)}concat=n={len(ranges)}:v=1:a={int(with_audio)}[joined]{audio}")
    filters.append("[joined]scale=w='min(iw,1280)':h='min(ih,1280)':"
                   "force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1[out]")
    args += ["-filter_complex", ";".join(filters), "-map", "[out]"]
    if with_audio:
        args += ["-map", audio, "-c:a", "aac", "-ac", "2", "-b:a", "128k"]
    args += ["-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-r", "30", "-preset", "veryfast", "-threads", "3",
             "-crf", "20", "-maxrate", "3000k", "-bufsize", "3000k", "-movflags", "+faststart",
             "-fs", str(MAX_BYTES), str(output)]
    subprocess.run(args, check=True, timeout=90, stderr=subprocess.DEVNULL, creationflags=HIDDEN)


def download(source: Path, selection: Selection, root: Path):
    if not source.is_file():
        raise HTTPException(404, "未找到可用的录像")
    if not SLOT.acquire(blocking=False):
        raise HTTPException(429, "已有集锦正在生成，请稍后重试")
    try:
        duration, with_audio = _probe(source)
        ranges = selection.ordered(duration)
        with tempfile.TemporaryDirectory(prefix="highlight-", dir=root) as scratch:
            mp4 = Path(scratch) / "reel.mp4"
            _render(source, ranges, with_audio, mp4)
            if not 0 < mp4.stat().st_size < MAX_BYTES:
                raise HTTPException(422, "集锦过大，请减少选中的回合")
            # Finish cleanup before sending, even if the browser closes mid-download.
            return Response(mp4.read_bytes(), media_type="video/mp4",
                            headers={"Content-Disposition": 'attachment; filename="rally-highlights.mp4"'})
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "生成超时，请减少选中的回合后重试") from exc
    except (OSError, subprocess.CalledProcessError, ValueError, TypeError, KeyError, StopIteration) as exc:
        raise HTTPException(503, "集锦生成失败，请稍后重试") from exc
    finally:
        SLOT.release()
