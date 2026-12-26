"""Local analysis API.

Run: uvicorn groovemirror_ml.phase5_api:create_app --factory --host 127.0.0.1 --no-proxy-headers
"""

import logging
import math
import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .phase5_upload import MAX_REQUEST_BYTES, UploadError, save_wav, validate_wav
from .rhythm_patterns import load_pattern
from .rhythm_scoring import load_scoring_config

if TYPE_CHECKING:
    from .phase5_settings import Settings

_LOG = logging.getLogger(__name__)
_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?", re.ASCII)
_HEX = re.compile(r"[0-9a-f]{64}", re.ASCII)
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", re.ASCII)
_MODEL_VERSION = re.compile(r"(?:classical|cnn)-sha256:[0-9a-f]{64}", re.ASCII)
_PUBLIC_ERRORS = {
    "queue_unavailable": "Analysis could not be queued.",
    "audio_unavailable": "The recording is unavailable.",
    "invalid_audio": "The recording could not be analyzed.",
    "model_unavailable": "The selected analysis model is unavailable.",
    "model_pin_mismatch": "The selected analysis model changed.",
    "invalid_scoring_inputs": "The recording could not be scored against this pattern.",
    "analysis_failed": "Analysis failed.",
    "worker_timeout": "Analysis took too long.",
    "worker_failure": "Analysis failed in the worker.",
    "transient_failure": "Analysis failed due to a temporary service problem.",
}
_HASH_FIELDS = ("freeze_sha256", "artifact_sha256", "audio_sha256", "pattern_sha256",
                "scoring_config_sha256")
_VERSION_FIELDS = ("preprocessing_version", "model_kind")


def _message(code: str, message: str) -> dict:
    return {"code": code, "message": message}


def _http_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=_message(code, message))


class _LocalRequestBoundary:
    """Check Host/Origin and buffer at most one bounded body before multipart I/O."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def reject(status: int, code: str, message: str) -> None:
            response = JSONResponse({"detail": _message(code, message)}, status_code=status)
            await response(scope, receive, send)

        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        host = hosts[0].lower() if len(hosts) == 1 else ""
        match = _HOST.fullmatch(host)
        if match is None or (match[1] and not 1 <= int(match[1]) <= 65535):
            await reject(400, "invalid_host", "Use a loopback host.")
            return
        if scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        origins = headers.getlist("origin")
        if ((origins and origins != [f"{scope['scheme']}://{host}"])
                or headers.get("sec-fetch-site") == "cross-site"):
            await reject(403, "invalid_origin", "Submit the recording from the same origin.")
            return
        if scope["path"] != "/analyses":
            await self.app(scope, receive, send)
            return

        lengths = headers.getlist("content-length")
        declared = None
        if lengths:
            if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0], re.ASCII):
                await reject(400, "invalid_length", "Invalid Content-Length.")
                return
            digits = lengths[0].lstrip("0") or "0"
            if len(digits) <= len(str(MAX_REQUEST_BYTES)):
                declared = int(digits)
            if declared is None or declared > MAX_REQUEST_BYTES:
                await reject(413, "request_too_large", "Multipart request exceeds the upload limit.")
                return

        buffer = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(buffer) + len(chunk) > MAX_REQUEST_BYTES:
                await reject(413, "request_too_large", "Multipart request exceeds the upload limit.")
                return
            buffer.extend(chunk)
            if not event.get("more_body", False):
                break
        if declared is not None and len(buffer) != declared:
            await reject(400, "invalid_length", "Invalid Content-Length.")
            return

        position = 0

        async def replay() -> dict:
            nonlocal position
            if position > len(buffer):
                return await receive()
            end = min(len(buffer), position + 64 * 1024)
            body = bytes(buffer[position:end])
            more = end < len(buffer)
            position = end if more else end + 1
            return {"type": "http.request", "body": body, "more_body": more}

        await self.app(scope, replay, send)


def _patterns(directory: Path) -> dict:
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Pattern directory is unavailable")
    result = {}
    for path in sorted(directory.glob("*.json")):
        pattern = load_pattern(path)
        pattern_id = pattern["pattern_id"]
        if pattern_id in result:
            raise ValueError("Duplicate pattern ID")
        result[pattern_id] = pattern
    return result


def _public_lineage(lineage: dict | None) -> dict | None:
    if lineage is None:
        return None
    result = {}
    for fields, rule in ((("model_version",), _MODEL_VERSION),
                         (_VERSION_FIELDS, _VERSION), (_HASH_FIELDS, _HEX)):
        for name in fields:
            value = lineage.get(name)
            if isinstance(value, str) and rule.fullmatch(value):
                result[name] = value
    offset = lineage.get("recording_offset_seconds")
    if type(offset) in {int, float} and math.isfinite(offset):
        result["recording_offset_seconds"] = offset
    return result


def _summary(pattern: dict) -> dict:
    return {"pattern_id": pattern["pattern_id"], "bpm": pattern["bpm"]}


def _dependency_ok(ping) -> bool:
    try:
        return ping() is not False
    except Exception:
        return False


def create_app(settings: "Settings | None" = None, *, store=None, queue=None) -> FastAPI:
    """Build a local app, deferring optional service dependencies until needed."""
    if settings is None:
        from .phase5_settings import Settings

        settings = Settings.from_env()
    if store is None:
        from .phase5_store import AnalysisStore

        store = AnalysisStore(settings.database_url)
    if queue is None:
        from .phase5_queue import AnalysisQueue

        queue = AnalysisQueue(settings.redis_url)

    initialized = False
    initialize_lock = Lock()

    def initialize() -> bool:
        nonlocal initialized
        with initialize_lock:
            if not initialized:
                try:
                    store.initialize()
                except Exception:
                    return False
                initialized = True
            return True

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Keep /health reachable when PostgreSQL is down; retry on demand.
        await run_in_threadpool(initialize)
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
                  redirect_slashes=False)
    app.add_middleware(_LocalRequestBoundary)

    @app.get("/health")
    def health():
        database = initialize() and _dependency_ok(store.ping)
        redis = _dependency_ok(queue.ping)
        ok = database and redis
        return JSONResponse({"status": "ok" if ok else "unavailable", "dependencies": {
            "database": "ok" if database else "unavailable",
            "redis": "ok" if redis else "unavailable",
        }}, status_code=200 if ok else 503)

    def load_patterns() -> dict:
        try:
            return _patterns(settings.patterns_dir)
        except (OSError, ValueError):
            raise _http_error(503, "patterns_unavailable", "Patterns are unavailable.") from None

    @app.get("/patterns")
    def patterns():
        available = load_patterns()
        return {"patterns": [_summary(available[key]) for key in sorted(available)]}

    def submit(audio: UploadFile, pattern_id: str) -> dict:
        pattern = load_patterns().get(pattern_id)
        if pattern is None:
            raise _http_error(422, "unknown_pattern", "Select an available pattern.")
        try:
            validate_wav(audio.file, filename=audio.filename, content_type=audio.content_type)
        except UploadError as exc:
            raise _http_error(exc.status_code, exc.code, str(exc)) from None
        try:
            from .phase5_model import pin_model

            model_pin = pin_model(settings.model_run_dir, settings.model_freeze_sha256)
            scoring_config = asdict(load_scoring_config(settings.scoring_config_path))
        except Exception:
            _LOG.warning("Analysis input configuration unavailable")
            raise _http_error(503, "configuration_unavailable",
                              "Analysis configuration is unavailable.") from None
        if not initialize() or not _dependency_ok(store.ping):
            raise _http_error(503, "storage_unavailable", "Analysis storage is unavailable.")
        if not _dependency_ok(queue.ping):
            raise _http_error(503, "queue_unavailable", "Analysis queue is unavailable.")

        analysis_id = uuid4()
        try:
            audio_key = save_wav(audio.file, settings.audio_root, analysis_id)
        except OSError:
            _LOG.warning("Could not save private audio for %s", analysis_id)
            raise _http_error(503, "storage_unavailable", "Recording storage is unavailable.") from None
        try:
            row = store.create(analysis_id, pattern=pattern, audio_key=audio_key,
                               model_pin=model_pin, scoring_config=scoring_config,
                               recording_offset_seconds=settings.recording_offset_seconds)
            if not store.mark_queued(analysis_id):
                raise RuntimeError("Analysis could not enter queued state")
        except Exception:
            fail(analysis_id, "analysis_failed")
            raise _http_error(503, "storage_unavailable", "Analysis storage is unavailable.") from None
        try:
            queue.enqueue(str(analysis_id))
        except Exception:
            # Redis may have accepted the job before an enqueue reply was lost. Record
            # failure best-effort and retain the audio in case a worker has already claimed it.
            fail(analysis_id, "queue_unavailable")
            raise _http_error(503, "queue_unavailable", "Analysis could not be queued.") from None
        return {"analysis_id": str(analysis_id), "status": "queued", "created_at": row["created_at"]}

    def fail(analysis_id: UUID, code: str) -> None:
        try:
            store.fail(analysis_id, code=code, message=_PUBLIC_ERRORS[code])
        except Exception:
            _LOG.warning("Could not mark failed analysis %s", analysis_id)

    @app.post("/analyses", status_code=202)
    async def create_analysis(request: Request):
        media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media_type != "multipart/form-data":
            raise _http_error(415, "invalid_content_type", "Use multipart/form-data.")
        try:
            async with request.form(max_files=1, max_fields=1, max_part_size=1024) as form:
                audio = form.get("audio")
                pattern_id = form.get("pattern_id")
                if (set(form) != {"audio", "pattern_id"} or not isinstance(audio, UploadFile)
                        or not isinstance(pattern_id, str) or not pattern_id):
                    raise _http_error(422, "invalid_form", "Provide audio and pattern_id.")
                return await run_in_threadpool(submit, audio, pattern_id)
        except HTTPException:
            raise
        except (StarletteHTTPException, MultipartParseError):
            raise _http_error(400, "invalid_form", "Invalid multipart upload.") from None

    @app.get("/analyses/{analysis_id}")
    def get_analysis(analysis_id: UUID):
        try:
            if not initialize():
                raise RuntimeError("Analysis store unavailable")
            row = store.get(analysis_id)
        except Exception:
            raise _http_error(503, "storage_unavailable", "Analysis storage is unavailable.") from None
        if row is None:
            raise _http_error(404, "analysis_not_found", "Analysis not found.")
        status = row["status"]
        success = status == "succeeded"
        error = None
        if status == "failed":
            code = (row.get("error") or {}).get("code")
            if code not in _PUBLIC_ERRORS:
                code = "analysis_failed"
            error = _message(code, _PUBLIC_ERRORS[code])
        return {"analysis_id": str(analysis_id), "status": status, "created_at": row["created_at"],
                "pattern": _summary(row["pattern"]),
                "predictions": row["predictions"] if success else None,
                "report": row["report"] if success else None,
                "lineage": _public_lineage(row["lineage"]) if success else None, "error": error}

    return app
