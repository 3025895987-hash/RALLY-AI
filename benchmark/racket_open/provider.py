"""Run racket detection against the normalized replay and verify frame alignment."""
import json
import os
from pathlib import Path
import shutil
import sys

from backend import adapter, analysis_cache

HERE = Path(__file__).resolve().parent
NO_HIT = "未识别到击球，请调整球场四角后重试，或选择更清晰的对打录像。"


def _infer(video, work, progress, result, detector):
    session = analysis_cache.current.get()
    if detector == "v1" and session and "pose" in session.hits:
        cached = video.parent / "rackets.json"
        pose = json.loads(cached.read_bytes())
        if (pose["source_sha256"] == adapter._digest(video)
                and len(pose["frames"]) == len(result["positions"])):
            shutil.copyfile(cached, work / "rackets.json")
            return pose
    script = HERE.parent / "racket_v1" / "infer.py"
    args = [os.getenv("RACKET_PYTHON") or sys.executable, "-B", str(script), "--video", str(video)]
    dest = work / "rackets.json"
    from backend import engine
    engine.run("racket", [*args, "--output", str(dest)],
               work, int(os.getenv("RALLY_GPU_TIMEOUT", "3600")), progress, cwd=script.parent)
    pose = json.loads(dest.read_bytes())
    if pose["source_sha256"] != adapter._digest(video):
        raise ValueError("球拍数据与录像不匹配，请重新分析。")
    return pose
