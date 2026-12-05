"""Deterministic scoring of Phase 2 predicted hits against a rhythm pattern."""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
from statistics import mean, median_high, median_low, pstdev

import yaml

from .evaluation.instruments import INSTRUMENTS, SCHEMA_VERSION as PREDICTION_SCHEMA_VERSION
from .evaluation.onsets import BOUNDARY_EPSILON_SECONDS, EvaluationConfig, evaluate_onsets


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


@dataclass(frozen=True)
class ScoringConfig:
    schema_version: int = 1
    on_time_tolerance_seconds: float = 0.05
    max_matching_window_seconds: float = 0.12

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Scoring config schema_version must be the integer 1")
        tolerance = _finite_number(self.on_time_tolerance_seconds, "on_time_tolerance_seconds")
        window = _finite_number(self.max_matching_window_seconds, "max_matching_window_seconds")
        if not 0 <= tolerance <= window:
            raise ValueError("Scoring config requires 0 <= on_time_tolerance_seconds <= "
                             "max_matching_window_seconds")
        object.__setattr__(self, "on_time_tolerance_seconds", tolerance)
        object.__setattr__(self, "max_matching_window_seconds", window)


class _ScoringConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError(f"Expected a unique YAML string key, got {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_scoring_config(path: str | Path) -> ScoringConfig:
    """Load the complete v1 YAML config. Invalid content raises ValueError."""
    try:
        values = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_ScoringConfigLoader)
        if not isinstance(values, dict) or values.keys() != {f.name for f in fields(ScoringConfig)}:
            raise ValueError("Expected exactly schema_version, on_time_tolerance_seconds and "
                             "max_matching_window_seconds")
        return ScoringConfig(**values)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class _Reference:
    index: int
    time: float


@dataclass(frozen=True)
class _Prediction:
    index: int
    raw_time: float
    adjusted_time: float


def _predictions(document: dict, offset: float) -> dict[str, list[_Prediction]]:
    if not isinstance(document, dict) or document.keys() != {
        "schema_version", "model_version", "preprocessing_version", "events"
    }:
        raise ValueError("Prediction requires exactly schema_version, model_version, "
                         "preprocessing_version and events")
    version = document["schema_version"]
    if type(version) is not int or version != PREDICTION_SCHEMA_VERSION:
        raise ValueError("Unsupported prediction schema_version")
    for key in ("model_version", "preprocessing_version"):
        if not isinstance(document[key], str) or not document[key].strip():
            raise ValueError(f"Prediction {key} must be a nonempty string")
    if not isinstance(document["events"], list):
        raise ValueError("Prediction events must be a list")

    result = {instrument: [] for instrument in INSTRUMENTS}
    for index, event in enumerate(document["events"]):
        field = f"Prediction events[{index}]"
        if not isinstance(event, dict) or event.keys() != {"time_seconds", "probabilities", "labels"}:
            raise ValueError(f"{field} requires exactly time_seconds, probabilities and labels")
        raw = _finite_number(event["time_seconds"], f"{field}.time_seconds")
        if raw < 0:
            raise ValueError(f"{field}.time_seconds must be nonnegative")
        probabilities = event["probabilities"]
        if not isinstance(probabilities, dict) or probabilities.keys() != set(INSTRUMENTS):
            raise ValueError(f"{field}.probabilities must have exactly the canonical instrument keys")
        for instrument, value in probabilities.items():
            if not 0 <= _finite_number(value, f"{field}.probabilities.{instrument}") <= 1:
                raise ValueError(f"{field}.probabilities.{instrument} must be in [0, 1]")
        labels = event["labels"]
        if (not isinstance(labels, list) or any(not isinstance(label, str) for label in labels)
                or labels != [instrument for instrument in INSTRUMENTS if instrument in labels]):
            raise ValueError(f"{field}.labels must be unique canonical instruments in canonical order")
        if not labels:
            continue
        adjusted = raw - offset
        if not math.isfinite(adjusted):
            raise ValueError(f"{field} has a nonfinite adjusted timestamp after offset correction")
        for instrument in labels:
            result[instrument].append(_Prediction(index, raw, adjusted))
    return result


def _slack(tolerance: float) -> float:
    # Match the shared onset evaluator's inclusive-boundary arithmetic policy.
    return BOUNDARY_EPSILON_SECONDS if tolerance > 0 else 0.0


def _entry(instrument: str, reference: _Reference | None, prediction: _Prediction | None,
           tolerance: float) -> dict:
    raw_error = adjusted_error = None
    if reference is None:
        status = "extra"
    elif prediction is None:
        status = "missed"
    else:
        raw_error = prediction.raw_time - reference.time
        adjusted_error = prediction.adjusted_time - reference.time
        if abs(adjusted_error) <= tolerance + _slack(tolerance):
            status = "on_time"
        else:
            status = "early" if adjusted_error < 0 else "late"
    return {
        "instrument": instrument, "status": status,
        "reference_index": reference.index if reference else None,
        "prediction_index": prediction.index if prediction else None,
        "reference_time_seconds": reference.time if reference else None,
        "raw_prediction_time_seconds": prediction.raw_time if prediction else None,
        "adjusted_prediction_time_seconds": prediction.adjusted_time if prediction else None,
        "raw_error_seconds": raw_error, "adjusted_error_seconds": adjusted_error,
    }


def _match_instrument(instrument: str, references: list[_Reference],
                      predictions: list[_Prediction], config: ScoringConfig) -> list[dict]:
    window = config.max_matching_window_seconds
    minimum = -window - _slack(window)
    eligible = []
    timeline = []
    for prediction in predictions:
        if prediction.adjusted_time < minimum:
            # Even a reference at zero is out of reach. Keep the extra; avoid
            # shifting every time by a large, irrelevant negative timestamp.
            timeline.append(_entry(instrument, None, prediction, config.on_time_tolerance_seconds))
        else:
            eligible.append(prediction)

    shift = -min(0.0, min((p.adjusted_time for p in eligible), default=0.0))
    shifted_refs = [r.time + shift for r in references]
    if shift and len(set(shifted_refs)) != len(references):
        raise ValueError("Timestamp translation lost precision between distinct reference hits")
    # Translate both sides by the same amount for the nonnegative matcher.
    # Reports use the original coordinate system, including negative adjusted times.
    result = evaluate_onsets(shifted_refs, (p.adjusted_time + shift for p in eligible),
                             EvaluationConfig(onset_tolerance_seconds=window))
    tolerance = config.on_time_tolerance_seconds
    timeline.extend(_entry(instrument, references[m.reference_index], eligible[m.prediction_index],
                           tolerance) for m in result.matches)
    timeline.extend(_entry(instrument, references[i], None, tolerance)
                    for i in result.unmatched_reference_indices)
    timeline.extend(_entry(instrument, None, eligible[i], tolerance)
                    for i in result.unmatched_prediction_indices)
    return timeline


def _timing(errors: list[float]) -> dict:
    absolute = [abs(error) for error in errors]
    return {
        "mean_signed_error_seconds": mean(errors) if errors else None,
        "mean_absolute_error_seconds": mean(absolute) if errors else None,
        "median_absolute_error_seconds": mean((median_low(absolute), median_high(absolute)))
        if errors else None,
        "stddev_signed_error_seconds": pstdev(errors) if errors else None,
    }


def _metrics(timeline: list[dict]) -> dict:
    counts = dict.fromkeys(("on_time", "early", "late", "missed", "extra"), 0)
    raw_errors = []
    adjusted_errors = []
    for entry in timeline:
        counts[entry["status"]] += 1
        if entry["raw_error_seconds"] is not None:
            raw_errors.append(entry["raw_error_seconds"])
            adjusted_errors.append(entry["adjusted_error_seconds"])
    tp = len(raw_errors)
    fp, fn = counts["extra"], counts["missed"]
    n_ref, n_pred = tp + fn, tp + fp
    return {
        "reference_count": n_ref, "prediction_count": n_pred,
        "tp": tp, "fp": fp, "fn": fn, **counts,
        "precision": tp / n_pred if n_pred else 0.0,
        "recall": tp / n_ref if n_ref else 0.0,
        "f1": 2 * tp / (n_ref + n_pred) if n_ref + n_pred else 0.0,
        "raw_timing": _timing(raw_errors), "adjusted_timing": _timing(adjusted_errors),
    }


def _timeline_key(entry: dict) -> tuple:
    reference_index = entry["reference_index"]
    prediction_index = entry["prediction_index"]
    time = (entry["reference_time_seconds"] if reference_index is not None
            else entry["adjusted_prediction_time_seconds"])
    return (time, INSTRUMENTS.index(entry["instrument"]),
            -1 if reference_index is None else reference_index,
            -1 if prediction_index is None else prediction_index)


def score_rhythm(pattern: dict, prediction: dict, *, config: ScoringConfig,
                 recording_offset_seconds: float = 0.0) -> dict:
    """Score independently by instrument, pooling expanded hits for overall metrics.

    All matches, including early and late ones, count as true positives. The
    signed error is prediction minus reference; a positive user-specified
    recording delay is subtracted once, without any inferred calibration.
    Timing aggregates use matched pairs and population standard deviation.
    """
    # The shared pattern validator is integrated separately from this engine.
    from .rhythm_patterns import validate_pattern

    if not isinstance(config, ScoringConfig):
        raise ValueError("config must be a ScoringConfig")
    offset = _finite_number(recording_offset_seconds, "recording_offset_seconds")
    reference = validate_pattern(pattern)
    refs = {instrument: [] for instrument in INSTRUMENTS}
    for index, event in enumerate(reference["events"]):
        refs[event["instrument"]].append(_Reference(index, event["time_seconds"]))
    preds = _predictions(prediction, offset)
    timeline = []
    per_class = {}
    for instrument in INSTRUMENTS:
        entries = _match_instrument(instrument, refs[instrument], preds[instrument], config)
        per_class[instrument] = _metrics(entries)
        timeline.extend(entries)
    return {
        "schema_version": 1, "pattern_id": reference["pattern_id"], "bpm": reference["bpm"],
        "model_version": prediction["model_version"],
        "preprocessing_version": prediction["preprocessing_version"],
        "config": asdict(config), "recording_offset_seconds": offset,
        "per_class": per_class, "overall": _metrics(timeline),
        "timeline": sorted(timeline, key=_timeline_key),
    }
