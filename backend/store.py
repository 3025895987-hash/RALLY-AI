"""Local durable queue. One inference worker runs in the uvicorn process."""

import json
import logging
import math
import secrets
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

from . import analysis_cache


MEDIA = {"video.mp4", "cover.jpg", "near.jpg", "far.jpg"}
EXPOSED = ("id", "title", "createdAt", "status", "stage", "progress", "error",
           "side", "duration", "revision")
log = logging.getLogger("uvicorn.error")


def provider():
    from .mix_upload import analyze
    return analyze


class Jobs:
    def __init__(self, root: Path, analyzer=None):
        self.root = root
        self.analyzer = analyzer
        self.work = threading.Event()
        self.stopping = threading.Event()

    @contextmanager
    def db(self, *, write=False):
        with closing(sqlite3.connect(self.root / "jobs.sqlite3", timeout=10)) as conn, conn:
            conn.row_factory = sqlite3.Row
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn

    def start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.db() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, token TEXT NOT NULL,
                    title TEXT NOT NULL, createdAt TEXT NOT NULL, queuedAt TEXT NOT NULL,
                    status TEXT NOT NULL, stage TEXT NOT NULL, progress INTEGER NOT NULL DEFAULT 0,
                    error TEXT, side TEXT, duration REAL, revision INTEGER NOT NULL DEFAULT 0,
                    corners TEXT, edits TEXT NOT NULL DEFAULT '[]',
                    pendingCorners TEXT, resultSlot INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(owner,token)
                );
                CREATE INDEX IF NOT EXISTS queued ON jobs(status,queuedAt);
                CREATE INDEX IF NOT EXISTS history ON jobs(owner,createdAt);
                CREATE TABLE IF NOT EXISTS analysis_cache (
                    job TEXT PRIMARY KEY, source TEXT NOT NULL, manifest TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS cached_source ON analysis_cache(source);
            """)
            columns = {col["name"] for col in conn.execute("PRAGMA table_info(jobs)")}
            if "pendingCorners" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN pendingCorners TEXT")
            if "resultSlot" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN resultSlot INTEGER NOT NULL DEFAULT 0")
            conn.execute("INSERT OR IGNORE INTO settings VALUES('key',?)", (secrets.token_bytes(32),))
            self.secret = conn.execute("SELECT value FROM settings WHERE key='key'").fetchone()[0]
            conn.execute("UPDATE jobs SET status='queued', stage='等待恢复', progress=0 WHERE status='running'")
        self.stopping.clear()
        self.work.set()
        self.thread = threading.Thread(target=self._worker, name="analysis", daemon=True)
        self.thread.start()

    def close(self):
        self.stopping.set()
        self.work.set()
        self.thread.join(timeout=10)

    def can_calibrate(self, row):
        folder = self.root / row["id"]
        return (row["status"] in ("ready", "failed") and (folder / "cover.jpg").is_file()
                and (folder / "input.bin").is_file())

    def public(self, row):
        data = {name: row[name] for name in EXPOSED}
        data["canCalibrate"] = self.can_calibrate(row)
        return data

    @staticmethod
    def owned(conn, owner, job_id, *, ready=False):
        row = conn.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
        if not row:
            raise HTTPException(404, "找不到这次训练")
        if ready and row["status"] != "ready":
            raise HTTPException(409, "报告还未生成")
        return row

    def enqueue(self, owner, token, title, temp):
        now = datetime.now(timezone.utc).isoformat()
        job_id = secrets.token_hex(16)
        with self.db(write=True) as conn:
            saved = conn.execute("SELECT * FROM jobs WHERE owner=? AND token=?", (owner, token)).fetchone()
            if saved:
                return self.public(saved)
            active = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if active >= 32:
                raise HTTPException(429, "分析队列已满，请稍后上传")
            conn.execute("""INSERT INTO jobs(id,owner,token,title,createdAt,queuedAt,status,stage)
                            VALUES(?,?,?,?,?,?,'queued','等待分析')""",
                         (job_id, owner, token, title, now, now))
            job = self.public(self.owned(conn, owner, job_id))
            folder = self.root / job_id
            folder.mkdir()
            temp.replace(folder / "input.bin")
        self.work.set()
        return job

    def requeue(self, owner, job_id, corners=None):
        with self.db(write=True) as conn:
            row = self.owned(conn, owner, job_id)
            calibrating = corners is not None
            pending = row["pendingCorners"] or row["corners"]
            geometry = json.dumps(corners) if calibrating else pending
            if row["status"] in ("queued", "running") and pending == geometry:
                return self.public(row)
            if calibrating and row["status"] == "ready" and row["corners"] == geometry:
                return self.public(row)
            if calibrating and not self.can_calibrate(row):
                raise HTTPException(409, "暂无可校准的球场画面")
            if not calibrating and row["status"] != "failed":
                raise HTTPException(409, "训练状态已变化，请刷新查看")
            if not (self.root / job_id / "input.bin").is_file():
                raise HTTPException(410, "原录像已不可用，请重新上传")
            conn.execute("""UPDATE jobs SET status='queued',stage=?,progress=0,error=NULL,
                            queuedAt=?,pendingCorners=? WHERE id=?""",
                         ("等待重新校准" if calibrating else "等待重试",
                          datetime.now(timezone.utc).isoformat(), geometry, job_id))
            job = self.public(self.owned(conn, owner, job_id))
        self.work.set()
        return job

    def result(self, row):
        try:
            filename = "result-alt.json" if row["resultSlot"] else "result.json"
            result = json.loads((self.root / row["id"] / filename).read_bytes())
        except (OSError, ValueError) as error:
            raise HTTPException(410, "报告已不可用，请重新上传") from error
        result["edits"] = json.loads(row["edits"])
        return result

    def _worker(self):
        while not self.stopping.is_set():
            self.work.wait(timeout=15)
            self.work.clear()
            while not self.stopping.is_set():
                try:
                    with self.db(write=True) as conn:
                        row = conn.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY queuedAt LIMIT 1").fetchone()
                        if not row:
                            break
                        conn.execute("UPDATE jobs SET status='running',stage='准备录像' WHERE id=?", (row["id"],))
                    self._process(row)
                except Exception:
                    log.exception("Could not update analysis queue")
                    if self.stopping.wait(2):
                        return

    def _process(self, row):
        job_id = row["id"]
        folder = self.root / job_id
        last = None

        def progress(percent, stage):
            nonlocal last
            state = (max(0, min(99, int(percent))), str(stage)[:80])
            if state != last:
                with self.db() as conn:
                    conn.execute("UPDATE jobs SET progress=max(progress,?),stage=? WHERE id=?", (*state, job_id))
                last = state

        progress.stopping = self.stopping
        try:
            geometry = row["pendingCorners"] or row["corners"]
            corners = json.loads(geometry) if geometry else None
            self.analyzer = self.analyzer or provider()
            with analysis_cache.for_job(self, row, folder, corners) as (cache, result):
                if result is None:
                    result = self.analyzer(folder, progress, corners)
                else:
                    progress(98, "读取已有分析结果")
            duration = float(result["duration"])
            if not math.isfinite(duration) or duration <= 0 or not isinstance(result.get("events"), list):
                raise ValueError("无法读取分析结果，请重试")
            if not all((folder / f).is_file() and (folder / f).stat().st_size for f in MEDIA):
                raise ValueError("录像或预览图未生成，请重试")
            draft = folder / "result.tmp"
            draft.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            # Publish the report, geometry and cleared edits in one SQLite transaction.
            # Until it commits, the last successfully published file stays untouched.
            slot = 1 - row["resultSlot"] if row["duration"] is not None else 0
            published = draft.replace(folder / ("result-alt.json" if slot else "result.json"))
            manifest = cache.manifest(published, result) if cache else None
            with self.db() as conn:
                conn.execute("DELETE FROM analysis_cache WHERE job=?", (job_id,))
                if manifest:
                    conn.execute("INSERT INTO analysis_cache(job,source,manifest) VALUES(?,?,?)",
                                 (job_id, cache.source, manifest))
                conn.execute("""UPDATE jobs SET status='ready',stage='分析完成',progress=100,
                                edits='[]',duration=?,revision=revision+1,corners=?,pendingCorners=NULL,
                                resultSlot=?,error=NULL WHERE id=?""", (duration, geometry, slot, job_id))
        except Exception as e:
            if isinstance(e, InterruptedError) and self.stopping.is_set():
                with self.db() as conn:
                    conn.execute("""UPDATE jobs SET status='queued',stage='等待恢复',progress=0,error=NULL
                                    WHERE id=?""", (job_id,))
                return
            if isinstance(e, ValueError) and any("\u4e00" <= c <= "\u9fff" for c in str(e)):
                reason = str(e)[:120]
            else:
                log.exception("Analysis failed for %s", job_id)
                reason = "分析遇到问题，请重试或换一段录像"
            with self.db() as conn:
                if row["duration"] is not None:
                    conn.execute("""UPDATE jobs SET status='ready',stage='已保留原报告',progress=100,
                                    pendingCorners=NULL,error=? WHERE id=?""",
                                 ("重新校准失败，已保留原报告和修正记录。" + reason, job_id))
                else:
                    conn.execute("UPDATE jobs SET status='failed',stage='分析失败',error=? WHERE id=?", (reason, job_id))
