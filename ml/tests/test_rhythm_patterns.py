"""Tests for the reference JSON contract and original synthetic examples."""

import json
from pathlib import Path

import pytest

from groovemirror_ml.rhythm_patterns import load_pattern, validate_pattern


def pattern(**changes):
    return {"schema_version": 1, "pattern_id": "test-120", "bpm": 120, "events": [], **changes}


def event(time, instrument="kick"):
    return {"time_seconds": time, "instrument": instrument}


def test_order_simultaneity_close_times_and_fresh_containers():
    document = pattern(events=[event(1), event(0, "snare"), event(0), event(1.00000000001)])
    validated = validate_pattern(document)
    assert validated == document
    assert validated is not document
    assert validated["events"] is not document["events"]
    assert validated["events"][0] is not document["events"][0]
    assert type(validated["bpm"]) is float
    assert all(type(hit["time_seconds"]) is float for hit in validated["events"])
    assert json.loads(json.dumps(validated, allow_nan=False)) == validated


def test_empty_pattern():
    assert validate_pattern(pattern())["events"] == []


def test_duplicate_nonadjacent_same_instrument():
    with pytest.raises(ValueError, match=r"Duplicate.*events\[2\]"):
        validate_pattern(pattern(events=[event(0), event(0, "snare"), event(-0.0)]))


@pytest.mark.parametrize("document", [None, [], {}, pattern(extra=True)])
def test_exact_root_fields(document):
    with pytest.raises(ValueError, match="exactly"):
        validate_pattern(document)


@pytest.mark.parametrize("version", [True, 1.0, "1", 2])
def test_invalid_version(version):
    with pytest.raises(ValueError, match="schema_version"):
        validate_pattern(pattern(schema_version=version))


@pytest.mark.parametrize("slug", [None, "", "A", "a/b", " a", "a\n", "a--b", "x" * 65])
def test_invalid_slug(slug):
    with pytest.raises(ValueError, match="pattern_id"):
        validate_pattern(pattern(pattern_id=slug))


@pytest.mark.parametrize("value", [True, "1", None, -1, float("nan"), float("inf"), 10**400])
def test_invalid_numbers(value):
    with pytest.raises(ValueError, match="bpm"):
        validate_pattern(pattern(bpm=value))
    with pytest.raises(ValueError, match="time_seconds"):
        validate_pattern(pattern(events=[event(value)]))


def test_zero_bpm():
    with pytest.raises(ValueError, match="positive"):
        validate_pattern(pattern(bpm=0))


@pytest.mark.parametrize("events", [(), None, [None], [{"instrument": "kick"}],
                                     [dict(event(0), extra=True)]])
def test_invalid_event_shapes(events):
    with pytest.raises(ValueError, match="events"):
        validate_pattern(pattern(events=events))


@pytest.mark.parametrize("instrument", [None, [], "tom", "hi-hat", "Kick"])
def test_invalid_instrument(instrument):
    with pytest.raises(ValueError, match="instrument"):
        validate_pattern(pattern(events=[event(0, instrument)]))


@pytest.mark.parametrize("payload, message", [
    ("{not-json", "Expecting"),
    ('{"bpm": 120, "bpm": 96}', "Duplicate JSON key"),
    ('{"events": [{"instrument": "kick", "instrument": "snare"}]}', "Duplicate JSON key"),
    ('{"bpm": NaN}', "Nonstandard JSON"),
    ('{"bpm": Infinity}', "Nonstandard JSON"),
    (json.dumps(pattern(bpm="placeholder")).replace('"placeholder"', '1e999'), "finite"),
])
def test_invalid_json(tmp_path, payload, message):
    path = tmp_path / "pattern.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_pattern(path)


@pytest.mark.parametrize("slug,bpm,by_instrument", [
    ("synthetic-rock-120", 120, {"kick": [0, 4], "snare": [2, 6], "hihat": list(range(8))}),
    ("synthetic-offbeat-96", 96, {"kick": [0, 3], "snare": [2, 6], "hihat": [1, 3, 5, 7]}),
])
def test_examples_have_exact_eighth_note_grid(slug, bpm, by_instrument):
    root = Path(__file__).resolve().parents[2]
    path = root / "examples" / "rhythm" / "patterns" / f"{slug}.json"
    document = load_pattern(path)
    assert document == load_pattern(str(path))
    assert document["pattern_id"] == slug
    assert document["bpm"] == float(bpm)
    times = document["events"]
    assert len(times) == sum(map(len, by_instrument.values()))
    assert times == sorted(times, key=lambda hit: hit["time_seconds"])
    for instrument, steps in by_instrument.items():
        assert [hit["time_seconds"] for hit in times if hit["instrument"] == instrument] == [
            step * (30 / bpm) for step in steps
        ]
