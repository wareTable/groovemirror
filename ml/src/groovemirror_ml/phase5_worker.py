"""Run in a separate foreground process: python -m groovemirror_ml.phase5_worker.

PostgreSQL is authoritative. RQ callbacks reconcile timeout, stop and abandoned
jobs when Redis/PostgreSQL are reachable. Killing the whole worker requires
worker restart and RQ maintenance; a database/queue outage can still leave an
unfinished row requiring operator review. Windows uses the SimpleWorker timer:
native code that holds Python's interpreter may delay timeout delivery.
"""

from dataclasses import asdict
import errno
from hashlib import file_digest, sha256
import json
import logging
import os
from pathlib import Path
import stat
from uuid import UUID

from rq import SimpleWorker, Worker
from rq.job import Retry
from rq.serializers import JSONSerializer
from rq.timeouts import JobTimeoutException

from .phase5_model import load_pinned_model
from .phase5_queue import QUEUE_NAME, AnalysisQueue, analysis_uuid
from .phase5_settings import Settings
from .phase5_store import AnalysisStore
from .rhythm_patterns import validate_pattern
from .rhythm_scoring import ScoringConfig, score_rhythm

_LOG = logging.getLogger(__name__)
_MAX_AUDIO_BYTES = 10 * 1024 * 1024
_MESSAGES = {
    "audio_unavailable": "The private recording is unavailable.",
    "invalid_audio": "The recording could not be processed as WAV audio.",
    "model_unavailable": "The approved model could not be loaded.",
    "model_pin_mismatch": "The approved model does not match the saved pin.",
    "invalid_scoring_inputs": "The saved scoring inputs are invalid.",
    "analysis_failed": "The analysis did not complete.",
    "worker_timeout": "The analysis timed out.",
    "worker_failure": "The analysis worker stopped before completing the job.",
    "transient_failure": "A temporary analysis dependency failed.",
}


class _AnalysisError(Exception):
    """Store only a fixed error code and its vetted message, never an exception detail."""


def _is_transient(exc: Exception) -> bool:
    from psycopg import OperationalError

    if isinstance(exc, OSError):
        return exc.errno in {errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETIMEDOUT} or (
            getattr(exc, "winerror", None) in {32, 33}
        )
    if isinstance(exc, OperationalError):
        state = exc.sqlstate or ""
        return state in {"08003", "08006", "40001", "40P01", "55P03", "57P01", "57P02", "57P03"}
    return False


def _private_wav(root: Path, analysis_id: UUID, key: str) -> Path:
    if key != f"{analysis_id}.wav":
        raise _AnalysisError("audio_unavailable")
    path = root.resolve() / key
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
            raise _AnalysisError("audio_unavailable")
        if not 0 < info.st_size <= _MAX_AUDIO_BYTES:
            raise _AnalysisError("invalid_audio")
    except (FileNotFoundError, PermissionError) as exc:
        raise _AnalysisError("audio_unavailable") from exc
    return path


def _file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _config_sha(document: dict) -> str:
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _analyze(settings: Settings, analysis_id: UUID, row: dict) -> tuple[dict, dict, dict]:
    from .features.audio import AudioValidationError, detect_onsets, load_audio
    from .features.patches import event_patches
    from .phase2 import event_prediction

    path = _private_wav(settings.audio_root, analysis_id, row["audio_key"])
    try:
        pin, thresholds, model, audio_config, patch_config = load_pinned_model(
            settings.model_run_dir, settings.model_freeze_sha256, row["model_pin"],
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise _AnalysisError("model_pin_mismatch") from exc
    except (FileNotFoundError, PermissionError, RuntimeError) as exc:
        if _is_transient(exc):
            raise
        raise _AnalysisError("model_unavailable") from exc
    try:
        pattern = validate_pattern(row["pattern"])
        config = ScoringConfig(**row["scoring_config"])
        offset = row["recording_offset_seconds"]
    except (KeyError, TypeError, ValueError) as exc:
        raise _AnalysisError("invalid_scoring_inputs") from exc

    try:
        audio_digest = _file_sha(path)
        audio = load_audio(path, audio_config)
        if _file_sha(_private_wav(settings.audio_root, analysis_id, row["audio_key"])) != audio_digest:
            raise _AnalysisError("audio_unavailable")
    except AudioValidationError as exc:
        if isinstance(exc.__cause__, OSError) and _is_transient(exc.__cause__):
            raise exc.__cause__ from None
        raise _AnalysisError("invalid_audio") from exc
    except (FileNotFoundError, PermissionError) as exc:
        if _is_transient(exc):
            raise
        raise _AnalysisError("audio_unavailable") from exc

    times = detect_onsets(audio, audio_config).times_seconds
    predictions = event_prediction(
        model, times, event_patches(audio, times, patch_config), thresholds,
        pin["model_version"], pin["preprocessing_version"],
    )
    try:
        report = score_rhythm(pattern, predictions, config=config, recording_offset_seconds=offset)
    except (ValueError, TypeError) as exc:
        raise _AnalysisError("invalid_scoring_inputs") from exc
    lineage = {
        **pin,
        "audio_sha256": audio_digest,
        "pattern_sha256": _config_sha(pattern),
        "scoring_config_sha256": _config_sha(asdict(config)),
        "recording_offset_seconds": offset,
    }
    return predictions, report, lineage


def process_analysis(analysis_id: str) -> Retry | None:
    """Claim once, then persist immutable results or one bounded transient retry."""
    try:
        key = analysis_uuid(analysis_id)
        settings = Settings.from_env()
        store = AnalysisStore(settings.database_url)
        row = store.claim(key)
    except JobTimeoutException:
        raise
    except Exception:
        # A failed claim can have an unknown commit outcome. Reconcile, don't
        # attempt inference or retry a job we might not own.
        raise RuntimeError(_MESSAGES["worker_failure"]) from None
    if row is None:
        return None  # duplicate delivery, missing row, or already terminal

    try:
        predictions, report, lineage = _analyze(settings, key, row)
        store.succeed(key, predictions=predictions, report=report, lineage=lineage)
    except JobTimeoutException:
        raise
    except Exception as exc:
        if isinstance(exc, _AnalysisError):
            code = str(exc)
        elif _is_transient(exc):
            code = "transient_failure"
        else:
            code = "analysis_failed"
        try:
            if code == "transient_failure" and store.retry(key, code=code, message=_MESSAGES[code]):
                # RQ return-value retries are explicit; generic failures and
                # timeouts carry no automatic retry metadata on the queue.
                return Retry(max=2)
            store.fail(key, code=code, message=_MESSAGES[code])
        except JobTimeoutException:
            raise
        except Exception:
            raise RuntimeError(_MESSAGES["worker_failure"]) from None
    return None


def _reconcile(job, code: str) -> None:
    if job.origin != QUEUE_NAME:
        return
    try:
        key = analysis_uuid(job.id)
        store = AnalysisStore(Settings.from_env().database_url)
        store.fail(key, code=code, message=_MESSAGES[code])
    except Exception:
        _LOG.warning("Could not reconcile an interrupted analysis in PostgreSQL")


def record_rq_failure(job, _connection, exception_type, _exception, _traceback) -> None:
    code = "worker_timeout" if issubclass(exception_type, JobTimeoutException) else "worker_failure"
    _reconcile(job, code)


def record_rq_stop(job, _connection) -> None:
    _reconcile(job, "worker_failure")


def _record_child_failure(job, _pid, _status, _rusage) -> None:
    _reconcile(job, "worker_failure")


def main() -> int:
    try:
        settings = Settings.from_env()
        transport = AnalysisQueue(settings.redis_url)
        worker_class = SimpleWorker if os.name == "nt" else Worker
        worker = worker_class(
            [transport.queue], connection=transport.connection, serializer=JSONSerializer,
            work_horse_killed_handler=_record_child_failure,
        )
        worker.work()
        return 0
    except Exception:
        _LOG.error("Could not start or continue the local analysis worker")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
