"""Local-queue, model and worker checks using synthetic fixtures only."""

from argparse import Namespace
from dataclasses import asdict
import errno
from importlib import import_module
import json
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import soundfile as sf

from groovemirror_ml import phase2
from groovemirror_ml.instrument_models import ClassicalModel, save_model
from groovemirror_ml.rhythm_scoring import ScoringConfig, score_rhythm

pytest.importorskip("psycopg")
rq_job = pytest.importorskip("rq.job")
rq_timeouts = pytest.importorskip("rq.timeouts")
queue_module = import_module("groovemirror_ml.phase5_queue")
worker = import_module("groovemirror_ml.phase5_worker")
model_module = import_module("groovemirror_ml.phase5_model")


@pytest.fixture
def local_run(tmp_path):
    directory = tmp_path / "synthetic-model"
    directory.mkdir()
    audio = phase2.AudioConfig()
    patch = phase2.PatchConfig()
    dimension = 2 + 2 * sum(patch.shape)
    model = ClassicalModel(
        patch.shape, np.array([1, 1, 0], dtype=np.int8), np.zeros(dimension),
        np.ones(dimension), np.zeros((3, dimension)), np.zeros(3),
    )
    artifact = directory / "classical.npz"
    save_model(model, artifact)
    digest = phase2.sha256(artifact)
    freeze = directory / "frozen.json"
    phase2.write_json(freeze, {
        "schema_version": phase2.RUN_SCHEMA,
        "selection_split": "val",
        "selected_model": "classical",
        "instruments": list(phase2.INSTRUMENTS),
        "audio_config": audio.to_dict(),
        "patch_config": patch.to_dict(),
        "preprocessing_version": phase2.config_version(audio.to_dict(), patch.to_dict()),
        "models": {"classical": {
            "artifact_sha256": digest, "model_version": f"classical-sha256:{digest}",
            "thresholds": [0.5, 0.5, 0.5],
        }},
        "private_extra": str(tmp_path / "training-only"),
    })
    freeze_digest = phase2.sha256(freeze)
    (directory / "frozen.sha256").write_text(freeze_digest + "\n", encoding="ascii")
    return directory, freeze_digest


@pytest.fixture
def job(tmp_path, local_run):
    analysis_id = uuid4()
    run, expected = local_run
    audio_root = tmp_path / "private"
    audio_root.mkdir()
    path = audio_root / f"{analysis_id}.wav"
    # Short synthetic pulse, not drawn from training/validation/holdout recordings.
    signal = np.zeros(22050)
    signal[4500:4800] = np.sin(np.linspace(0, 20, 300)) * 0.5
    sf.write(path, signal, 22050, subtype="PCM_16")
    settings = worker.Settings(
        "postgresql://127.0.0.1/mock", "redis://127.0.0.1/0", audio_root,
        tmp_path / "unused-patterns", tmp_path / "unused-scoring", run, expected,
    )
    pattern = {
        "schema_version": 1, "pattern_id": "synthetic", "bpm": 120.0,
        "events": [{"time_seconds": 0.2, "instrument": label} for label in ("kick", "snare")],
    }
    stored = {
        "analysis_id": str(analysis_id), "status": "queued", "attempts": 0,
        "audio_key": path.name, "model_pin": model_module.pin_model(run, expected),
        "pattern": pattern, "scoring_config": asdict(ScoringConfig(on_time_tolerance_seconds=0.03)),
        "recording_offset_seconds": 0.01,
    }
    return settings, analysis_id, path, stored


class _FakeStore:
    def __init__(self, row):
        self.row = row

    def claim(self, analysis_id):
        assert str(analysis_id) == self.row["analysis_id"]
        if self.row["status"] != "queued":
            return None
        self.row.update(status="running", attempts=self.row["attempts"] + 1)
        return self.row.copy()

    def retry(self, _analysis_id, **error):
        if self.row["status"] != "running" or self.row["attempts"] >= 3:
            return False
        self.row.update(status="queued", error=error)
        return True

    def succeed(self, _analysis_id, **result):
        assert self.row["status"] == "running"
        self.row.update(status="succeeded", **result)
        return True

    def fail(self, _analysis_id, **error):
        if self.row["status"] == "succeeded":
            return False
        self.row.update(status="failed", error=error)
        return True


def _inject(monkeypatch, settings, row):
    store = _FakeStore(row)
    monkeypatch.setattr(worker.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(worker, "AnalysisStore", lambda url: store)


@pytest.mark.parametrize("changed", ["missing", "wrong", "sidecar", "artifact", "freeze-and-sidecar"])
def test_pin_requires_explicit_independent_digest(local_run, changed):
    run, expected = local_run
    pin = model_module.pin_model(run, expected)
    assert pin["freeze_sha256"] == expected
    assert pin["model_kind"] == "classical"
    assert "private" not in json.dumps(pin)
    if changed == "missing":
        expected = None
    elif changed == "wrong":
        expected = "0" * 64
    elif changed == "sidecar":
        (run / "frozen.sha256").write_text("0" * 64, encoding="ascii")
    elif changed == "artifact":
        (run / "classical.npz").write_bytes(b"changed")
    else:
        with (run / "frozen.json").open("ab") as stream:
            stream.write(b" ")
        (run / "frozen.sha256").write_text(phase2.sha256(run / "frozen.json"), encoding="ascii")
    with pytest.raises(ValueError):
        model_module.pin_model(run, expected)


def test_weights_are_not_loaded_by_pinning_or_on_pin_drift(local_run, monkeypatch):
    run, expected = local_run

    def unexpected_load(_):
        pytest.fail("Inference weights must not be opened on API pin or worker pin mismatch")

    monkeypatch.setattr("groovemirror_ml.instrument_models.load_model", unexpected_load)
    monkeypatch.setattr(phase2, "load_model", unexpected_load)
    pin = model_module.pin_model(run, expected)
    pin["model_kind"] = "cnn"
    with pytest.raises(ValueError, match="saved model pin"):
        model_module.load_pinned_model(run, expected, pin)


def test_queue_only_serializes_an_analysis_uuid(monkeypatch):
    transport = queue_module.AnalysisQueue("redis://127.0.0.1:6379/0")
    analysis_id = str(uuid4())
    monkeypatch.setattr(transport.connection, "ping", lambda: True)
    assert transport.ping()
    monkeypatch.setattr(transport.queue, "enqueue_job", lambda job, **kwargs: job)
    queued = transport.enqueue(analysis_id)
    assert queued.id == analysis_id
    assert queued.origin == "groovemirror"
    assert queued.timeout == 120 and not queued.should_retry
    assert json.loads(queued.data) == ["groovemirror_ml.phase5_worker.process_analysis", None, [analysis_id], {}]
    assert queued.failure_callback is worker.record_rq_failure
    assert queued.stopped_callback is worker.record_rq_stop
    with pytest.raises(ValueError, match="analysis UUID"):
        transport.enqueue("../private.wav")


@pytest.mark.parametrize("url", ["redis://192.0.2.1/0", "unix:///tmp/redis", "redis://127.0.0.1/0?host=remote"])
def test_queue_rejects_nonlocal_or_overridden_connections(url):
    with pytest.raises(ValueError, match="loopback"):
        queue_module.AnalysisQueue(url)


def test_success_matches_shared_cli_and_is_immutable(job, tmp_path, monkeypatch):
    settings, analysis_id, path, row = job
    _inject(monkeypatch, settings, row)
    assert worker.process_analysis(str(analysis_id)) is None
    assert row["status"] == "succeeded"
    cli_path = tmp_path / "cli.json"
    phase2.predict(Namespace(run=settings.model_run_dir, wav=path, output=cli_path))
    assert row["predictions"] == json.loads(cli_path.read_text(encoding="utf-8"))
    assert row["predictions"]["events"]
    assert row["report"] == score_rhythm(
        row["pattern"], row["predictions"], config=ScoringConfig(**row["scoring_config"]),
        recording_offset_seconds=row["recording_offset_seconds"],
    )
    assert row["lineage"] == {
        **row["model_pin"], "audio_sha256": phase2.sha256(path),
        "pattern_sha256": worker._config_sha(row["pattern"]),
        "scoring_config_sha256": worker._config_sha(row["scoring_config"]),
        "recording_offset_seconds": 0.01,
    }
    assert str(tmp_path) not in json.dumps(row["lineage"])
    assert worker.process_analysis(str(analysis_id)) is None
    worker.record_rq_stop(SimpleNamespace(id=str(analysis_id), origin="groovemirror"), None)
    assert row["status"] == "succeeded" and row["attempts"] == 1


@pytest.mark.parametrize("changed, code", [
    ("path", "audio_unavailable"), ("hardlink", "audio_unavailable"),
    ("bad-wav", "invalid_audio"), ("pin", "model_pin_mismatch"),
    ("config", "invalid_scoring_inputs"),
])
def test_terminal_errors_never_retry(job, tmp_path, monkeypatch, changed, code):
    settings, analysis_id, path, row = job
    if changed == "path":
        row["audio_key"] = "../elsewhere.wav"
    elif changed == "hardlink":
        outside = tmp_path / "outside.wav"
        path.rename(outside)
        path.hardlink_to(outside)
    elif changed == "bad-wav":
        path.write_bytes(b"not a WAV")
    elif changed == "pin":
        row["model_pin"]["artifact_sha256"] = "0" * 64
    elif changed == "config":
        row["scoring_config"]["on_time_tolerance_seconds"] = 9999
    _inject(monkeypatch, settings, row)
    assert worker.process_analysis(str(analysis_id)) is None
    assert row["status"] == "failed" and row["attempts"] == 1
    assert row["error"]["code"] == code
    assert str(tmp_path) not in row["error"]["message"]


def test_transient_only_retry_cutoff(job, monkeypatch):
    settings, analysis_id, _, row = job
    _inject(monkeypatch, settings, row)

    def busy(*_):
        raise OSError(errno.EBUSY, "synthetic private details")

    monkeypatch.setattr(worker, "_analyze", busy)
    for attempt in range(1, 3):
        retry = worker.process_analysis(str(analysis_id))
        assert isinstance(retry, rq_job.Retry) and retry.max == 2
        assert row["status"] == "queued" and row["attempts"] == attempt
    assert worker.process_analysis(str(analysis_id)) is None
    assert row["status"] == "failed" and row["attempts"] == 3
    assert row["error"]["code"] == "transient_failure"
    assert "private details" not in row["error"]["message"]


@pytest.mark.parametrize("failure, code", [
    (rq_timeouts.JobTimeoutException, "worker_timeout"), (SystemExit, "worker_failure"),
])
def test_rq_failure_callback_reconciles_hard_failure(job, monkeypatch, failure, code):
    settings, analysis_id, _, row = job
    _inject(monkeypatch, settings, row)

    def die(*_):
        raise failure("synthetic private details")

    monkeypatch.setattr(worker, "_analyze", die)
    with pytest.raises(failure) as captured:
        worker.process_analysis(str(analysis_id))
    assert row["status"] == "running"
    worker.record_rq_failure(
        SimpleNamespace(id=str(analysis_id), origin="groovemirror"), None, failure, captured.value, None,
    )
    assert row["status"] == "failed" and row["attempts"] == 1
    assert row["error"]["code"] == code
    assert "private details" not in row["error"]["message"]
