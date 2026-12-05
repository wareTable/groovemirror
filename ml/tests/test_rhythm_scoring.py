"""Synthetic fixtures for deterministic musical scoring, not model quality."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from groovemirror_ml.evaluation.instruments import INSTRUMENTS, prediction_document
from groovemirror_ml.rhythm_scoring import ScoringConfig, load_scoring_config, score_rhythm


DEFAULT = ScoringConfig()


def _pattern(*events):
    return {"schema_version": 1, "pattern_id": "synthetic", "bpm": 120,
            "events": [{"time_seconds": time, "instrument": label} for time, label in events]}


def _prediction(*events):
    times = [time for time, _ in events]
    probabilities = [[0.9 if label in labels else 0.1 for label in INSTRUMENTS]
                     for _, labels in events]
    if times:
        return prediction_document(times, probabilities, [0.5] * len(INSTRUMENTS),
                                   model_version="test-model", preprocessing_version="test-prep")
    return {"schema_version": 1, "model_version": "test-model", "preprocessing_version": "test-prep",
            "events": []}


def test_timeline_source_indices_simultaneity_duplicate_and_metrics():
    pattern = _pattern((3, "kick"), (1, "snare"), (1, "kick"), (4, "hihat"), (2, "kick"))
    prediction = _prediction((1, ("kick", "snare")), (3.08, ("kick",)), (1, ("kick",)),
                             (1.92, ("kick",)), (4, ()), (4, ("snare",)))
    originals = deepcopy((pattern, prediction))
    report = score_rhythm(pattern, prediction, config=DEFAULT)
    assert report == score_rhythm(pattern, prediction, config=DEFAULT)
    assert (pattern, prediction) == originals
    json.dumps(report, allow_nan=False)
    assert {key: report[key] for key in ("schema_version", "pattern_id", "bpm", "model_version",
                                         "preprocessing_version", "config", "recording_offset_seconds")} == {
        "schema_version": 1, "pattern_id": "synthetic", "bpm": 120,
        "model_version": "test-model", "preprocessing_version": "test-prep",
        "config": asdict(DEFAULT), "recording_offset_seconds": 0.0,
    }
    assert [(entry["instrument"], entry["status"], entry["reference_index"], entry["prediction_index"])
            for entry in report["timeline"]] == [
        ("kick", "extra", None, 2), ("kick", "on_time", 2, 0), ("snare", "on_time", 1, 0),
        ("kick", "early", 4, 3), ("kick", "late", 0, 1),
        ("snare", "extra", None, 5), ("hihat", "missed", 3, None),
    ]
    overall = report["overall"]
    assert [overall[key] for key in ("tp", "fp", "fn", "reference_count", "prediction_count",
                                    "on_time", "early", "late", "missed", "extra")] == [4, 2, 1, 5, 6, 2, 1, 1, 1, 2]
    assert [overall[key] for key in ("precision", "recall", "f1")] == pytest.approx([4/6, 4/5, 8/11])
    assert overall["raw_timing"] == overall["adjusted_timing"] == pytest.approx({
        "mean_signed_error_seconds": 0, "mean_absolute_error_seconds": 0.04,
        "median_absolute_error_seconds": 0.04, "stddev_signed_error_seconds": 0.08 / 2**0.5,
    })
    assert report["per_class"]["kick"]["f1"] == pytest.approx(6/7)
    assert report["per_class"]["snare"]["f1"] == pytest.approx(2/3)
    assert report["per_class"]["hihat"]["f1"] == 0
    assert all(value is None for value in report["per_class"]["hihat"]["raw_timing"].values())
    extra, _, _, early, _, _, missed = report["timeline"]
    assert extra["reference_time_seconds"] is None
    assert missed["raw_prediction_time_seconds"] is None and missed["raw_error_seconds"] is None
    assert early["raw_error_seconds"] == pytest.approx(-0.08)


@pytest.mark.parametrize(("error", "statuses"), [
    (0, ["on_time"]), (-0.05, ["on_time"]), (0.05, ["on_time"]),
    (-0.05000001, ["early"]), (0.05000001, ["late"]), (-0.12, ["early"]), (0.12, ["late"]),
    (-0.12000001, ["extra", "missed"]), (0.12000001, ["missed", "extra"]),
])
def test_inclusive_thresholds_and_cutoff(error, statuses):
    report = score_rhythm(_pattern((1, "kick")), _prediction((1 + error, ("kick",))), config=DEFAULT)
    assert [entry["status"] for entry in report["timeline"]] == statuses


def test_zero_windows_are_exact():
    config = ScoringConfig(on_time_tolerance_seconds=0, max_matching_window_seconds=0)
    result = score_rhythm(_pattern((0, "kick")), _prediction((1e-13, ("kick",))), config=config)
    assert result["overall"]["tp"] == 0


def test_fixed_offset_keeps_negative_adjusted_time_and_raw_signed_error():
    pattern = _pattern((0, "kick"), (1, "snare"), (2, "kick"))
    prediction = _prediction((0.03, ("kick",)), (1.2, ("snare",)), (2.1, ("kick",)))
    uncorrected = score_rhythm(pattern, prediction, config=DEFAULT)
    assert uncorrected["overall"]["tp"] == 2
    corrected = score_rhythm(pattern, prediction, config=DEFAULT, recording_offset_seconds=0.1)
    assert [row["status"] for row in corrected["timeline"]] == ["early", "late", "on_time"]
    assert corrected["recording_offset_seconds"] == 0.1
    first = corrected["timeline"][0]
    assert first["reference_time_seconds"] == 0
    assert first["raw_error_seconds"] == first["raw_prediction_time_seconds"] == pytest.approx(0.03)
    assert first["adjusted_error_seconds"] == first["adjusted_prediction_time_seconds"] == pytest.approx(-0.07)
    assert corrected["overall"]["raw_timing"]["mean_signed_error_seconds"] == pytest.approx(0.11)
    assert corrected["overall"]["adjusted_timing"]["mean_signed_error_seconds"] == pytest.approx(0.01)


def test_negative_adjusted_prediction_past_cutoff_is_extra_not_clipped_to_zero():
    report = score_rhythm(_pattern((0, "kick")), _prediction((0.01, ("kick",)), (0.2, ("kick",))),
                          config=DEFAULT, recording_offset_seconds=0.2)
    extra, match = report["timeline"]
    assert extra["status"] == "extra" and extra["prediction_index"] == 0
    assert extra["adjusted_prediction_time_seconds"] == pytest.approx(-0.19)
    assert match["status"] == "on_time" and match["prediction_index"] == 1


def test_maximizes_matches_before_greedily_picking_nearest():
    pattern = _pattern((1.12, "kick"), (1, "kick"))
    prediction = _prediction((1.03, ("kick",)), (0.89, ("kick",)))
    report = score_rhythm(pattern, prediction, config=DEFAULT)
    assert [(row["reference_index"], row["prediction_index"]) for row in report["timeline"]] == [(1, 1), (0, 0)]


def test_minimizes_absolute_error_after_maximum_cardinality():
    pattern = _pattern((1, "kick"), (1.12, "kick"))
    prediction = _prediction((1.03, ("kick",)), (0.89, ("kick",)), (1.12, ("kick",)))
    report = score_rhythm(pattern, prediction, config=DEFAULT)
    assert [(row["reference_index"], row["prediction_index"]) for row in report["timeline"]
            if row["status"] != "extra"] == [(0, 0), (1, 2)]


def test_empty_uses_zero_ratios_and_null_timing_and_still_validates_no_label_rows():
    report = score_rhythm(_pattern(), _prediction((0, ())), config=DEFAULT)
    assert report["timeline"] == []
    for row in [report["overall"], *report["per_class"].values()]:
        assert [row[key] for key in ("precision", "recall", "f1")] == [0, 0, 0]
        assert all(value is None for value in row["raw_timing"].values())
        assert all(value is None for value in row["adjusted_timing"].values())
    prediction = _prediction((0, ()))
    prediction["events"][0]["probabilities"]["kick"] = 2
    with pytest.raises(ValueError, match="probabilities"):
        score_rhythm(_pattern(), prediction, config=DEFAULT)


def test_duplicate_same_class_reference_is_invalid():
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        score_rhythm(_pattern((0, "kick"), (0.0, "kick")), _prediction(), config=DEFAULT)


@pytest.mark.parametrize(("key", "value"), [
    ("schema_version", True), ("schema_version", 2), ("model_version", " "),
    ("preprocessing_version", 2), ("events", ()), ("other", 0),
])
def test_prediction_document_rejects_malformed_metadata(key, value):
    with pytest.raises(ValueError, match="Prediction|prediction"):
        score_rhythm(_pattern(), _prediction() | {key: value}, config=DEFAULT)


@pytest.mark.parametrize(("key", "value"), [
    ("time_seconds", -0.1), ("time_seconds", True), ("time_seconds", float("inf")),
    ("time_seconds", 10**400), ("probabilities", {"kick": 0.8}),
    ("probabilities", dict(zip(INSTRUMENTS, (True, 0.2, 0.3)))),
    ("probabilities", dict(zip(INSTRUMENTS, (float("nan"), 0.2, 0.3)))),
    ("labels", ["kick", "kick"]), ("labels", ["snare", "kick"]), ("labels", ["tom"]),
    ("labels", "kick"), ("other", 0),
])
def test_prediction_document_rejects_malformed_events(key, value):
    prediction = _prediction((0, ("kick",)))
    prediction["events"][0][key] = value
    with pytest.raises(ValueError, match=r"Prediction events\[0\]"):
        score_rhythm(_pattern(), prediction, config=DEFAULT)


@pytest.mark.parametrize("offset", [True, float("nan"), float("inf"), "0.1"])
def test_rejects_invalid_offset(offset):
    with pytest.raises(ValueError, match="recording_offset_seconds"):
        score_rhythm(_pattern(), _prediction(), config=DEFAULT, recording_offset_seconds=offset)


@pytest.mark.parametrize("kwargs", [
    {"schema_version": True}, {"schema_version": 2}, {"on_time_tolerance_seconds": -0.01},
    {"on_time_tolerance_seconds": 0.2}, {"on_time_tolerance_seconds": "0.05"},
    {"max_matching_window_seconds": False}, {"max_matching_window_seconds": float("inf")},
])
def test_rejects_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ScoringConfig(**kwargs)


def test_loads_checked_in_config():
    path = Path(__file__).resolve().parents[2] / "configs" / "rhythm_scoring.yaml"
    assert load_scoring_config(path) == DEFAULT


@pytest.mark.parametrize("content", [
    "schema_version: 1", "[]", "[bad", "schema_version: 1\nschema_version: 1",
    "schema_version: 1\non_time_tolerance_seconds: 0.04\nmax_matching_window_seconds: 0.1\nextra: 1",
])
def test_rejects_invalid_config_documents(tmp_path, content):
    path = tmp_path / "scoring.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="scoring.yaml"):
        load_scoring_config(path)
