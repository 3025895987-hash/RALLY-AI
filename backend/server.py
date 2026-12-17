"""Local browser API. Run a single uvicorn process from the rally directory."""

import asyncio
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteError

from .highlight import Selection, download
from .store import MEDIA, Jobs


BASE = Path(__file__).resolve().parents[1]
# Cookies are shared across ports. Parallel instances with independent stores
# need separate names so that testing a new report cannot hide older sessions.
COOKIE = os.getenv("RALLY_SESSION_COOKIE", "rally_session")
VIDEO_FORMATS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}
THUMB_SLOTS = threading.BoundedSemaphore(2)
Side = Literal["near", "far"]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Patch(Body):
    side: Side | None = None
    title: str | None = Field(default=None, max_length=100)


class Calibration(Body):
    corners: list[tuple[FiniteFloat, FiniteFloat]] = Field(min_length=4, max_length=4)


class Edit(Body):
    id: str = Field(min_length=1, max_length=128)
    kind: Literal["hit", "bounce", "deleted"]
    side: Side | None = None
    court_uv: tuple[FiniteFloat, FiniteFloat] | None = None
    stroke: Literal["forehand", "backhand", "serve", "unknown"] | None = None
    verdict: Literal["in", "out", "net", "unknown"] | None = None
    frame: int | None = Field(default=None, ge=0, strict=True)


class Corrections(Body):
    edits: list[Edit] = Field(max_length=5000)
    expectedRevision: int | None = Field(default=None, ge=0, strict=True)


class Coach(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    venue: str = Field(min_length=1, max_length=150)
    tags: list[str] = Field(min_length=1, max_length=32)
    bio: str = Field(max_length=800)
    contact: str = Field(default="", max_length=200)


def addresses():
    private = [ipaddress.ip_network(s) for s in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        ips = []
    candidates = [ip for ip in dict.fromkeys(ips) if ip != "192.168.56.1"
                  and any(ipaddress.ip_address(ip) in net for net in private)]
    candidates.sort(key=lambda ip: (ip != "192.168.137.1", ip.endswith(".1")))
    bind = os.getenv("RALLY_BIND", "0.0.0.0")
    if bind != "0.0.0.0":
        candidates = [bind] if any(ipaddress.ip_address(bind) in net for net in private) else []
    port = int(os.getenv("RALLY_PORT", "8765"))
    return {"urls": [f"http://{ip}:{port}" for ip in candidates]}


def safe_title(value):
    return " ".join("".join(c for c in value if c.isprintable()).split())[:100]


def save_upload(jobs, owner, file, key, limit):
    if not isinstance(file, UploadFile) or not file.filename or not file.size:
        raise HTTPException(422, "请选择一段非空录像")
    name = Path(file.filename.replace("\\", "/").split("/")[-1])
    if name.suffix.lower() not in VIDEO_FORMATS:
        raise HTTPException(415, "请选择 MP4、MOV 等视频文件")
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{0,128}", key):
        raise HTTPException(422, "上传编号无效，请重新选择录像")
    if file.size > limit:
        raise HTTPException(413, f"录像过大，请选择 {limit // 1048576} MB 以内的视频")
    if shutil.disk_usage(jobs.root).free < file.size + 256 * 1048576:
        raise HTTPException(507, "存储空间不足，请稍后重试")
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=jobs.root, prefix="upload-", delete_on_close=False) as tmp:
        while data := file.file.read(1024 * 1024):
            if not key:
                digest.update(data)
            tmp.write(data)
        tmp.close()
        return jobs.enqueue(owner, key or "hash:" + digest.hexdigest(),
                            safe_title(name.stem) or "网球训练", Path(tmp.name))


def check_corners(corners):
    for i, (x, y) in enumerate(corners):
        a, b = corners[i - 1]
        c, d = corners[(i + 1) % 4]
        if not (0 <= x <= 640 and 0 <= y <= 360 and (x-a)*(d-y)-(y-b)*(c-x) > 1):
            raise HTTPException(422, "请按远左、远右、近右、近左标出球场四角")
    if corners[0][0] >= corners[1][0] or corners[2][0] <= corners[3][0] or (
            corners[0][1] + corners[1][1] >= corners[2][1] + corners[3][1]):
        raise HTTPException(422, "请检查球场四角的顺序")


@lru_cache(maxsize=96)
def thumbnail(folder, second):
    with THUMB_SLOTS:
        try:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-ss", str(second),
                 "-i", str(folder / "video.mp4"), "-vf", "scale=480:-2",
                 "-frames:v", "1", "-q:v", "4", "-c:v", "mjpeg", "-f", "image2pipe", "pipe:1"],
                capture_output=True, timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass
        return (folder / "cover.jpg").read_bytes()


def create_app(root=None, analyzer=None, *, dist=None):
    jobs = Jobs(Path(root or os.getenv("RALLY_DATA_DIR") or BASE / ".data").resolve(), analyzer)
    limit = int(os.getenv("RALLY_MAX_MB", "1024")) * 1048576

    @asynccontextmanager
    async def lifespan(_):
        jobs.start()
        try:
            yield
        finally:
            jobs.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def browser(request, call_next):
        path = request.url.path
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if (request.headers.get("sec-fetch-site") == "cross-site" or
                    origin and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()):
                return JSONResponse({"detail": "请从本机页面提交"}, status_code=403)
            upload = path.rstrip("/") == "/api/jobs" and request.method == "POST"
            max_body = limit + 65536 if upload else 2 * 1048576
            length = request.headers.get("content-length", "")
            if not length and path.endswith("/retry") and not request.headers.get("transfer-encoding"):
                length = "0"
            if not length.isdecimal() or len(length) > 14:
                return JSONResponse({"detail": "无法读取文件大小，请重新提交"}, status_code=411)
            if int(length) > max_body:
                message = f"请选择 {limit // 1048576} MB 以内的视频" if upload else "提交内容过多"
                return JSONResponse({"detail": message}, status_code=413)
        token = request.cookies.get(COOKIE, "")
        signature = hmac.digest(jobs.secret, token[:32].encode(), "sha256").hex()
        fresh = not (re.fullmatch("[0-9a-f]{96}", token) and hmac.compare_digest(token[32:], signature))
        if fresh:
            nonce = secrets.token_hex(16)
            token = nonce + hmac.digest(jobs.secret, nonce.encode(), "sha256").hex()
        request.state.owner = hashlib.sha256(token.encode()).hexdigest()
        response = await call_next(request)
        if fresh and path.rstrip("/") in ("", "/index.html", "/api/jobs"):
            response.set_cookie(COOKIE, token, max_age=365*24*3600, httponly=True, samesite="lax")
        if path.startswith("/api/") or path in ("/", "/index.html"):
            response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "提交内容有误，请检查后重试"}, status_code=422)

    @app.get("/api/health")
    def health():
        info = {"ok": True, "maxUploadMB": limit // 1048576}
        if analyzer is None:
            info.update(courtCalibration="auto-v1", vision="contact-review-mix", reportVersion=3)
        return info

    app.get("/api/connect")(addresses)

    @app.get("/api/coaches")
    def coaches():
        catalog = BASE / "local-coaches.json"
        if not catalog.is_file():
            return []
        try:
            entries = json.loads(catalog.read_text(encoding="utf-8-sig"))
            if not isinstance(entries, list):
                raise ValueError
            return [Coach.model_validate(entry).model_dump(exclude_unset=True) for entry in entries]
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "教练资料暂时不可用") from exc

    @app.get("/api/jobs")
    def history(request: Request):
        with jobs.db() as conn:
            rows = conn.execute("SELECT * FROM jobs WHERE owner=? ORDER BY createdAt DESC",
                                (request.state.owner,))
            return [jobs.public(row) for row in rows]

    @app.post("/api/jobs")
    async def upload(request: Request):
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            raise HTTPException(415, "请选择视频文件")
        try:
            async with asyncio.timeout(600):
                async with request.form(max_files=1, max_fields=1, max_part_size=1024) as form:
                    return await asyncio.to_thread(save_upload, jobs, request.state.owner,
                                                   form.get("file"), form.get("requestId", ""), limit)
        except StarletteError as exc:
            if exc.status_code == 400:
                raise HTTPException(400, "未收到完整录像，请重新上传") from exc
            raise
        except TimeoutError as exc:
            raise HTTPException(408, "上传超时，请检查网络后重试") from exc
        except OSError as exc:
            raise HTTPException(507, "录像保存失败，请检查可用空间") from exc

    @app.get("/api/jobs/{job_id}")
    def read(request: Request, job_id: str):
        with jobs.db() as conn:
            return jobs.public(jobs.owned(conn, request.state.owner, job_id))

    @app.get("/api/jobs/{job_id}/result")
    def result(request: Request, job_id: str):
        with jobs.db() as conn:
            report = jobs.result(jobs.owned(conn, request.state.owner, job_id, ready=True))
            if report.get("vision") == "contact-review-mix":
                report["canReviewOutcome"] = True
            return report

    @app.patch("/api/jobs/{job_id}")
    def patch(request: Request, job_id: str, body: Patch):
        title = safe_title(body.title) if body.title is not None else None
        if title == "" or (not title and not body.side):
            raise HTTPException(422, "请选择球员或填写训练名称")
        with jobs.db(write=True) as conn:
            jobs.owned(conn, request.state.owner, job_id, ready=bool(body.side))
            conn.execute("UPDATE jobs SET title=coalesce(?,title), side=coalesce(?,side) WHERE id=?",
                         (title, body.side, job_id))
            return jobs.public(jobs.owned(conn, request.state.owner, job_id))

    @app.post("/api/jobs/{job_id}/retry")
    def retry(request: Request, job_id: str):
        return jobs.requeue(request.state.owner, job_id)

    @app.post("/api/jobs/{job_id}/highlight")
    def make_highlight(request: Request, job_id: str, body: Selection):
        with jobs.db() as conn:
            job = jobs.owned(conn, request.state.owner, job_id, ready=True)
        source = jobs.root / job["id"] / "video.mp4"
        return download(source, body, jobs.root)

    @app.post("/api/jobs/{job_id}/calibrate")
    @app.patch("/api/jobs/{job_id}/calibrate")
    def calibrate(request: Request, job_id: str, body: Calibration):
        check_corners(body.corners)
        return jobs.requeue(request.state.owner, job_id, body.corners)

    @app.put("/api/jobs/{job_id}/edits")
    def edits(request: Request, job_id: str, body: Corrections):
        patches = [edit.model_dump(exclude_none=True, mode="json") for edit in body.edits]
        with jobs.db(write=True) as conn:
            row = jobs.owned(conn, request.state.owner, job_id, ready=True)
            if body.expectedRevision is not None and body.expectedRevision != row["revision"]:
                raise HTTPException(409, "报告已有更新，请刷新后再修改")
            report = jobs.result(row)
            known = {str(event["id"]) for event in report["events"]}
            additions = set()
            for edit in body.edits:
                if edit.verdict and (edit.kind != "hit" or report.get("vision") != "contact-review-mix"):
                    raise HTTPException(422, "只能为击球标记结果")
                if (edit.kind == "hit" and not edit.side) or (edit.kind != "hit" and edit.stroke):
                    raise HTTPException(422, "请检查击球方与类型")
                if edit.frame is not None:
                    if (edit.kind != "hit" or edit.frame >= len(report["positions"])
                            or edit.id != f"manual-{edit.frame}" or edit.id in additions or edit.id in known):
                        raise HTTPException(422, "请选择录像中的击球时间")
                    additions.add(edit.id)
                    continue
                if edit.id not in known:
                    raise HTTPException(422, "找不到对应的击球或落点")
                known.remove(edit.id)
            if patches != report["edits"]:
                conn.execute("UPDATE jobs SET edits=?, revision=revision+1 WHERE id=?",
                             (json.dumps(patches), job_id))
            return jobs.public(jobs.owned(conn, request.state.owner, job_id))

    @app.get("/api/jobs/{job_id}/media/{filename}")
    @app.head("/api/jobs/{job_id}/media/{filename}", include_in_schema=False)
    def media(request: Request, job_id: str, filename: str, t: FiniteFloat = 0):
        if filename not in MEDIA and filename != "thumb.jpg":
            raise HTTPException(404, "找不到该文件")
        with jobs.db() as conn:
            job = jobs.owned(conn, request.state.owner, job_id)
            if job["status"] != "ready" and not (filename == "cover.jpg" and jobs.can_calibrate(job)):
                raise HTTPException(409, "报告还未生成")
        folder = jobs.root / job_id
        if filename == "thumb.jpg":
            second = round(max(0, min(t, job["duration"] - 0.1)), 2)
            return Response(thumbnail(folder, second), media_type="image/jpeg")
        path = folder / filename
        if not path.is_file():
            raise HTTPException(410, "录像或预览图已不可用")
        return FileResponse(path, media_type="video/mp4" if filename == "video.mp4" else "image/jpeg")

    static = Path(dist) if dist is not None else BASE / "dist"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True))
    return app


app = create_app(dist=os.getenv("RALLY_WEB_DIR") or None)
