"""Score Phase 2 predictions against a rhythm pattern without running inference."""

import argparse
import json
import math
from pathlib import Path
import sys


def _finite_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a finite number of seconds") from exc
    if not math.isfinite(seconds):
        raise argparse.ArgumentTypeError("expected a finite number of seconds")
    return seconds


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="groovemirror-score", description=__doc__)
    parser.add_argument("--pattern", required=True, type=Path, help="Rhythm pattern JSON")
    parser.add_argument("--predictions", required=True, type=Path, help="Phase 2 prediction JSON")
    parser.add_argument("--config", required=True, type=Path, help="Scoring configuration")
    parser.add_argument("--output", required=True, type=Path, help="New report JSON file")
    parser.add_argument("--recording-offset-seconds", type=_finite_seconds, default=0.0)
    args = parser.parse_args(argv)

    # Defer runtime imports so --help is available without loading scoring dependencies.
    from yaml import YAMLError

    from .rhythm_patterns import load_pattern
    from .rhythm_scoring import load_scoring_config, score_rhythm

    stage = f"output {args.output}"
    try:
        # lstat catches dangling symlinks as well as existing files and input aliases.
        try:
            args.output.lstat()
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("already exists; choose a new output path")

        stage = f"pattern {args.pattern}"
        pattern = load_pattern(args.pattern)
        stage = f"predictions {args.predictions}"
        prediction = json.loads(
            args.predictions.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        if not isinstance(prediction, dict):
            raise ValueError("expected a JSON object")
        stage = f"config {args.config}"
        config = load_scoring_config(args.config)
        stage = "scoring"
        report = score_rhythm(
            pattern, prediction, config=config, recording_offset_seconds=args.recording_offset_seconds
        )
        stage = f"output {args.output}"
        content = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
            "utf-8"
        )
        # Exclusive creation also protects a path created after the lstat check.
        with args.output.open("xb") as stream:
            stream.write(content)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError, YAMLError) as exc:
        print(f"{parser.prog}: error: {stage}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
