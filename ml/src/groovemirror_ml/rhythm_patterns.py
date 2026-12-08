"""Strict JSON v1 reference patterns for deterministic rhythm scoring."""

import json
import math
from pathlib import Path
import re

from groovemirror_ml.data import INSTRUMENTS

_PATTERN_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def validate_pattern(document: object) -> dict:
    """Return fresh JSON-ready containers, preserving event order and using float times/BPM.

    IDs are 1–64 ASCII characters: lowercase letters and digits, with optional
    single hyphens between groups. Invalid documents raise ValueError.
    """
    if not isinstance(document, dict) or document.keys() != {
        "schema_version", "pattern_id", "bpm", "events"
    }:
        raise ValueError("Pattern requires exactly schema_version, pattern_id, bpm and events")
    version = document["schema_version"]
    if type(version) is not int or version != 1:
        raise ValueError("schema_version must be the integer 1")
    pattern_id = document["pattern_id"]
    if not isinstance(pattern_id, str) or len(pattern_id) > 64 or not _PATTERN_ID.fullmatch(pattern_id):
        raise ValueError("pattern_id must be a lowercase ASCII slug of 1–64 characters")
    bpm = _finite_number(document["bpm"], "bpm")
    if bpm <= 0:
        raise ValueError("bpm must be positive")
    if not isinstance(document["events"], list):
        raise ValueError("events must be a list")

    events = []
    seen = set()
    for index, event in enumerate(document["events"]):
        field = f"events[{index}]"
        if not isinstance(event, dict) or event.keys() != {"time_seconds", "instrument"}:
            raise ValueError(f"{field} requires exactly time_seconds and instrument")
        time = _finite_number(event["time_seconds"], f"{field}.time_seconds")
        if time < 0:
            raise ValueError(f"{field}.time_seconds must be nonnegative")
        instrument = event["instrument"]
        if not isinstance(instrument, str) or instrument not in INSTRUMENTS:
            raise ValueError(f"{field}.instrument must be kick, snare or hihat")
        pair = (time, instrument)
        if pair in seen:
            raise ValueError(f"Duplicate time_seconds and instrument at {field}")
        seen.add(pair)
        events.append({"time_seconds": time, "instrument": instrument})
    return {"schema_version": 1, "pattern_id": pattern_id, "bpm": bpm, "events": events}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(token: str) -> object:
    raise ValueError(f"Nonstandard JSON constant: {token}")


def read_rhythm_json(path: str | Path) -> object:
    """Read UTF-8 JSON without accepting duplicate keys or nonstandard constants."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def load_pattern(path: str | Path) -> dict:
    """Load a UTF-8 JSON pattern; I/O errors propagate, invalid content raises ValueError."""
    return validate_pattern(read_rhythm_json(path))
