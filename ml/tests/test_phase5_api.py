"""Local ASGI contract tests using in-memory store/queue and synthetic PCM."""

import asyncio
import io
import json
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("python_multipart")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from groovemirror_ml import phase5_api as api  # noqa: E402

PRIVATE = "C:/local-secret/input.wav"
PATTERN_ID = "synthetic-rock-120"
REMOTE = "http://127.0.0.1:8000"
HOST = "127.0.0.1:8000"
PATTERN_ROOT = Path(__file__).resolve().parents[2] / "examples/rhythm/patterns"
SCORING_CONFIG = Path(__file__).resolve().parents[2] / "configs/rhythm_scoring.yaml"


class Store:
    def __init__(self):
        self.rows = {}
        self.online = True
        self.initialized = False

    def ping(self):
        if not self.online:
            raise RuntimeError(PRIVATE)

    def initialize(self):
        self.ping()
        self.initialized = True

    def create(self, key, **fields):
        assert isinstance(key, UUID)
        assert self.initialized
        row = dict(fields, status="pending", created_at=datetime.now(timezone.utc),
                   predictions=None, report=None, lineage=None, error=None)
        self.rows[key] = row
        return row

    def mark_queued(self, key):
        assert self.rows[key]["status"] == "pending"
        self.rows[key]["status"] = "queued"
        return True

    def get(self, key):
        self.ping()
        return self.rows.get(key)

    def fail(self, key, *, code, message):
        if key not in self.rows:
            return False
        self.rows[key].update(status="failed", error={"code": code, "message": message})
        return True


class Queue:
    def __init__(self, store):
        self.store = store
        self.enqueued = []
        self.online = True
        self.send_fails = False

    def ping(self):
        return self.online

    def enqueue(self, key):
        assert isinstance(key, str)
        assert self.store.rows[UUID(key)]["status"] == "queued"
        if self.send_fails:
            raise RuntimeError(PRIVATE)
        self.enqueued.append(key)


@pytest.fixture
def services(tmp_path, monkeypatch):
    settings = SimpleNamespace(audio_root=tmp_path / "private", patterns_dir=PATTERN_ROOT,
                               scoring_config_path=SCORING_CONFIG, model_run_dir=tmp_path / "model",
                               model_freeze_sha256="a" * 64, recording_offset_seconds=0.08)
    store = Store()
    queue = Queue(store)
    pins = []

    def pin_model(path, expected):
        assert path == settings.model_run_dir
        if expected != "a" * 64:
            raise ValueError(PRIVATE)
        pin = {"model_version": f"synthetic-{len(pins) + 1}", "private_path": PRIVATE}
        pins.append(pin)
        return pin

    monkeypatch.setitem(sys.modules, "groovemirror_ml.phase5_model", SimpleNamespace(pin_model=pin_model))
    app = api.create_app(settings, store=store, queue=queue)
    return SimpleNamespace(app=app, store=store, queue=queue, settings=settings, pins=pins)


def _wav():
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x01\x01" * 200)
    return output.getvalue()


def _send(client, *, filename="../traversal.wav", wav=None, mime="audio/wav", pattern=PATTERN_ID,
          **kwargs):
    return client.post("/analyses", data={"pattern_id": pattern},
                       files={"audio": (filename, _wav() if wav is None else wav, mime)}, **kwargs)


def test_health_checks_dependencies_independently_and_recovers_init(services):
    services.store.online = False
    with TestClient(services.app, base_url=REMOTE) as client:
        assert not services.store.initialized
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable", "dependencies": {
            "database": "unavailable", "redis": "ok",
        }}
        services.store.online = True
        services.queue.online = False
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json()["dependencies"] == {"database": "ok", "redis": "unavailable"}
        services.queue.online = True
        assert client.get("/health").status_code == 200


def test_list_patterns_validates_files_and_does_not_disclose_paths(services, tmp_path):
    with TestClient(services.app, base_url=REMOTE) as client:
        assert client.get("/patterns").json() == {"patterns": [
            {"pattern_id": "synthetic-offbeat-96", "bpm": 96},
            {"pattern_id": PATTERN_ID, "bpm": 120},
        ]}
        services.settings.patterns_dir = tmp_path
        (tmp_path / "secret-invalid-name.json").write_text("not JSON", encoding="utf-8")
        response = client.get("/patterns")
        assert response.status_code == 503
        assert "secret-invalid-name" not in response.text


def test_submit_pins_every_job_and_get_only_exposes_public_fields(services):
    with TestClient(services.app, base_url=REMOTE) as client:
        assert services.store.initialized
        response = _send(client, headers={"Origin": REMOTE})
        assert response.status_code == 202, response.text
        created = response.json()
        assert set(created) == {"analysis_id", "created_at", "status"}
        key = UUID(created["analysis_id"])
        assert key.version == 4
        assert services.queue.enqueued == [str(key)]
        assert created["status"] == "queued"
        row = services.store.rows[key]
        assert row["recording_offset_seconds"] == 0.08
        assert row["scoring_config"]["schema_version"] == 1
        assert row["pattern"]["events"]
        assert row["audio_key"] == f"{key}.wav"
        assert (services.settings.audio_root / row["audio_key"]).read_bytes() == _wav()
        assert _send(client).status_code == 202
        assert [pin["model_version"] for pin in services.pins] == ["synthetic-1", "synthetic-2"]

        row.update(predictions={"internal": PRIVATE}, report={"partial": PRIVATE},
                   lineage={"private_path": PRIVATE})
        for status in ("pending", "queued", "running"):
            row["status"] = status
            assert client.get(f"/analyses/{key}").json() == dict(created, status=status,
                pattern={"pattern_id": PATTERN_ID, "bpm": 120}, predictions=None, report=None,
                lineage=None, error=None)

        model_version = "classical-sha256:" + "a" * 64
        row.update(status="succeeded", predictions={"events": []}, report={"timeline": []},
                   lineage={"artifact_sha256": "a" * 64, "model_version": model_version,
                            "recording_offset_seconds": 0.08, "private_path": PRIVATE,
                            "model_kind": PRIVATE})
        result = client.get(f"/analyses/{key}")
        assert PRIVATE not in result.text
        assert result.json()["predictions"] == {"events": []}
        assert result.json()["report"] == {"timeline": []}
        assert result.json()["lineage"] == {"artifact_sha256": "a" * 64,
                                             "model_version": model_version,
                                             "recording_offset_seconds": 0.08}
        assert client.get(f"/analyses/{uuid4()}").status_code == 404
        assert client.get("/analyses/notaUUID").status_code == 422


@pytest.mark.parametrize("params,status", [({"filename": "x.mp3"}, 415),
    ({"mime": "audio/mp3"}, 415), ({"wav": b"non-WAV"}, 422), ({"pattern": "../unknown"}, 422),
    ({"wav": b"0" * (10 * 1024**2 + 1)}, 413)])
def test_rejected_uploads_have_no_persistent_effect(services, params, status):
    with TestClient(services.app, base_url=REMOTE) as client:
        response = _send(client, **params)
        assert response.status_code == status, response.text
        assert not services.settings.audio_root.exists()
        assert not services.store.rows
        assert not services.pins


def test_queue_failure_is_persisted_and_safe(services):
    services.queue.send_fails = True
    with TestClient(services.app, base_url=REMOTE) as client:
        response = _send(client)
        assert response.status_code == 503
        assert PRIVATE not in response.text
        key, row = next(iter(services.store.rows.items()))
        assert row["status"] == "failed"
        assert client.get(f"/analyses/{key}").json()["error"]["code"] == "queue_unavailable"
        for private_code, public_code in [("invalid_audio", "invalid_audio"),
                                          (PRIVATE, "analysis_failed")]:
            row["error"] = {"code": private_code, "message": PRIVATE}
            failed = client.get(f"/analyses/{key}")
            assert failed.json()["error"]["code"] == public_code
            assert failed.json()["report"] is None
            assert PRIVATE not in failed.text


def test_bad_pin_does_not_persist_or_enqueue(services):
    services.settings.model_freeze_sha256 = "invalid"
    with TestClient(services.app, base_url=REMOTE) as client:
        response = _send(client)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "configuration_unavailable"
    assert PRIVATE not in response.text
    assert not services.settings.audio_root.exists()
    assert not services.store.rows
    assert not services.queue.enqueued


@pytest.mark.parametrize("headers,status", [({"Host": "untrusted.test"}, 400),
    ({"Host": "localhost.evil.test"}, 400), ({"Origin": "https://untrusted.test"}, 403),
    ({"Origin": "null"}, 403), ({"Origin": "http://127.0.0.1:1111"}, 403),
    ({"Sec-Fetch-Site": "cross-site"}, 403), ({"Origin": REMOTE}, 202)])
def test_exact_loopback_host_and_same_origin_when_present(services, headers, status):
    with TestClient(services.app, base_url=REMOTE) as client:
        response = _send(client, headers=headers)
        assert response.status_code == status, response.text
        assert "Access-Control-Allow-Origin" not in response.headers
        assert len(services.queue.enqueued) == (status == 202)


def test_bad_multipart_is_sanitized(services):
    with TestClient(services.app, base_url=REMOTE) as client:
        assert client.post("/analyses", json={"pattern_id": PATTERN_ID}).status_code == 415
        bad = client.post("/analyses", content=b"bad boundary",
                          headers={"content-type": "multipart/form-data; boundary=x"})
        assert bad.status_code == 400
        assert bad.json()["detail"]["code"] == "invalid_form"
        assert not services.settings.audio_root.exists()


@pytest.mark.parametrize("declared,reads,status", [(None, 2, 413), ("150", 0, 413),
    ("5", 2, 413), ("-10", 0, 400), ("3", 2, 400)])
def test_body_limit_runs_before_multipart_parser(monkeypatch, declared, reads, status):
    monkeypatch.setattr(api, "MAX_REQUEST_BYTES", 10)
    sent = []
    received = []

    async def never_parse(*args):
        pytest.fail("Oversized or malformed requests must not reach the multipart parser")

    chunks = [b"0" * 6, b"1" * (1 if declared == "3" else 6)]

    async def receive():
        received.append(None)
        return {"type": "http.request", "body": chunks.pop(0), "more_body": bool(chunks)}

    async def send(event):
        sent.append(event)

    headers = [(b"host", HOST.encode()), (b"content-type", b"multipart/form-data; boundary=test")]
    if declared is not None:
        headers.append((b"content-length", declared.encode()))
    asyncio.run(api._LocalRequestBoundary(never_parse)({"type": "http", "method": "POST",
        "scheme": "http", "path": "/analyses", "headers": headers}, receive, send))
    assert len(received) == reads
    assert sent[0]["status"] == status
    assert json.loads(sent[1]["body"])["detail"]["code"] == (
        "request_too_large" if status == 413 else "invalid_length")
