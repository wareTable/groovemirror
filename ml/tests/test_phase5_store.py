"""Synthetic persistence tests; set GROOVEMIRROR_TEST_DATABASE_URL for PostgreSQL."""

import builtins
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import os
from threading import Barrier
from uuid import uuid4

import pytest

from groovemirror_ml import phase5_store
from groovemirror_ml.phase5_store import AnalysisStore


@pytest.fixture
def store():
    dsn = os.environ.get("GROOVEMIRROR_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set GROOVEMIRROR_TEST_DATABASE_URL to run PostgreSQL storage tests")
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    # Use a new schema per test, never a shared table or a production DSN fallback.
    schema = f"gm_test_{uuid4().hex}"
    identifier = sql.Identifier(schema)
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        try:
            isolated = AnalysisStore(make_conninfo(dsn, options=f"-c search_path={schema}"))
            isolated.initialize()
            yield isolated
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


@pytest.fixture
def job_inputs():
    return {
        "pattern": {
            "schema_version": 1,
            "pattern_id": "synthetic-pattern",
            "bpm": 100,
            "events": [{"instrument": "kick", "time_seconds": 0.0}],
        },
        "audio_key": "synthetic/sample.wav",
        "model_pin": {"version": "synthetic-model-v1"},
        "scoring_config": {"tolerance_ms": 50},
    }


def test_store_can_import_and_construct_without_psycopg(monkeypatch):
    original_import = builtins.__import__

    def without_psycopg(name, *args, **kwargs):
        if name.split(".")[0] == "psycopg":
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_psycopg)
    spec = spec_from_file_location("_storage_without_psycopg", phase5_store.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    storage = module.AnalysisStore("unused")
    with pytest.raises(ModuleNotFoundError, match="psycopg"):
        storage.ping()


def test_create_round_trips_snapshot_and_duplicate_cannot_replace_it(store, job_inputs):
    from psycopg.errors import UniqueViolation

    store.initialize()
    assert store.ping() is None
    analysis_id = uuid4()
    assert store.get(analysis_id) is None
    created = store.create(analysis_id, **job_inputs, recording_offset_seconds=-0.125)
    assert created["created_at"].utcoffset() is not None
    assert created == {
        **job_inputs,
        "analysis_id": str(analysis_id),
        "created_at": created["created_at"],
        "status": "pending",
        "recording_offset_seconds": -0.125,
        "attempts": 0,
        "predictions": None,
        "report": None,
        "lineage": None,
        "error": None,
    }
    job_inputs["pattern"]["events"][0]["instrument"] = "snare"
    job_inputs["model_pin"]["version"] = "changed"
    job_inputs["scoring_config"]["tolerance_ms"] = 100
    with pytest.raises(UniqueViolation):
        store.create(analysis_id, **job_inputs)
    assert store.get(analysis_id) == created


def test_duplicate_delivery_has_one_concurrent_claim(store, job_inputs):
    analysis_id = uuid4()
    assert store.create(analysis_id, **job_inputs)["recording_offset_seconds"] == 0.0
    assert store.claim(analysis_id) is None
    assert store.mark_queued(analysis_id)
    assert not store.mark_queued(analysis_id)
    start = Barrier(2)

    def claim():
        start.wait(timeout=10)
        return store.claim(analysis_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(claim), pool.submit(claim)
        winners = [row for row in (first.result(), second.result()) if row is not None]
    assert len(winners) == 1
    assert winners[0]["status"] == "running"
    assert winners[0]["attempts"] == 1
    assert store.get(analysis_id) == winners[0]
    assert store.claim(analysis_id) is None


def test_retry_persists_diagnostics_and_caps_attempts(store, job_inputs):
    analysis_id = uuid4()
    diagnostic = {"code": "temporary", "message": "synthetic diagnostic"}
    store.create(analysis_id, **job_inputs)
    assert not store.retry(analysis_id, **diagnostic)
    assert store.mark_queued(analysis_id)
    for attempt in (1, 2, 3):
        claimed = store.claim(analysis_id)
        assert claimed["status"] == "running"
        assert claimed["attempts"] == attempt
        assert claimed["error"] is None
        if attempt < 3:
            assert store.retry(analysis_id, **diagnostic)
            queued = store.get(analysis_id)
            assert queued["status"] == "queued"
            assert queued["attempts"] == attempt
            assert queued["error"] == diagnostic
            assert not store.retry(analysis_id, **diagnostic)
    assert not store.retry(analysis_id, **diagnostic)
    assert store.claim(analysis_id) is None
    assert store.get(analysis_id) == claimed
    assert store.fail(analysis_id, code="exhausted", message="third attempt failed")
    assert store.get(analysis_id)["attempts"] == 3


def test_succeed_publishes_all_fields_atomically_and_keeps_result(store, job_inputs):
    from psycopg.errors import CheckViolation

    analysis_id = uuid4()
    result = {
        "predictions": {"events": []},
        "report": {"score": 0},
        "lineage": {"model": "synthetic-model-v1"},
    }
    diagnostic = {"code": "late_failure", "message": "synthetic diagnostic"}
    store.create(analysis_id, **job_inputs)
    assert not store.succeed(analysis_id, **result)
    assert store.mark_queued(analysis_id)
    assert not store.succeed(analysis_id, **result)
    claimed = store.claim(analysis_id)
    with pytest.raises(CheckViolation):
        store.succeed(analysis_id, **{**result, "lineage": []})
    assert store.get(analysis_id) == claimed
    assert store.succeed(analysis_id, **result)
    succeeded = {**claimed, **result, "status": "succeeded"}
    assert store.get(analysis_id) == succeeded
    assert not store.succeed(analysis_id, predictions={}, report={}, lineage={})
    assert not store.fail(analysis_id, **diagnostic)
    assert not store.retry(analysis_id, **diagnostic)
    assert not store.mark_queued(analysis_id)
    assert store.claim(analysis_id) is None
    assert store.get(analysis_id) == succeeded


@pytest.mark.parametrize("status", ["pending", "queued", "running"])
def test_fail_is_terminal_from_each_nonterminal_status(store, job_inputs, status):
    analysis_id = uuid4()
    diagnostic = {"code": "failure", "message": "synthetic diagnostic"}
    store.create(analysis_id, **job_inputs)
    if status != "pending":
        assert store.mark_queued(analysis_id)
    if status == "running":
        assert store.claim(analysis_id) is not None
    prior = store.get(analysis_id)
    assert prior["status"] == status
    assert store.fail(analysis_id, **diagnostic)
    failed = {**prior, "status": "failed", "error": diagnostic}
    assert store.get(analysis_id) == failed
    assert not store.fail(analysis_id, code="replacement", message="ignored")
    assert not store.succeed(analysis_id, predictions={}, report={}, lineage={})
    assert not store.retry(analysis_id, **diagnostic)
    assert not store.mark_queued(analysis_id)
    assert store.claim(analysis_id) is None
    assert store.get(analysis_id) == failed


def test_missing_job_transitions_are_noops(store):
    analysis_id = uuid4()
    diagnostic = {"code": "missing", "message": "synthetic diagnostic"}
    assert not store.mark_queued(analysis_id)
    assert store.claim(analysis_id) is None
    assert not store.retry(analysis_id, **diagnostic)
    assert not store.succeed(analysis_id, predictions={}, report={}, lineage={})
    assert not store.fail(analysis_id, **diagnostic)
    assert store.get(analysis_id) is None
