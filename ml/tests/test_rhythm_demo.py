"""End-to-end contract for the checked-in, hand-authored rhythm demo."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_synthetic_rock_demo_matches_and_repeats(tmp_path):
    pattern = ROOT / 'examples/rhythm/patterns/synthetic-rock-120.json'
    predictions = ROOT / 'examples/rhythm/predictions/synthetic-rock-120.json'
    config = ROOT / 'configs/rhythm_scoring.yaml'
    original = (pattern.read_bytes(), predictions.read_bytes(), config.read_bytes())
    command = [sys.executable, '-m', 'groovemirror_ml.rhythm_cli',
               '--pattern', str(pattern), '--predictions', str(predictions), '--config', str(config),
               '--recording-offset-seconds', '0.02']
    reports = []
    for name in ('first.json', 'repeat.json'):
        output = tmp_path / name
        process = subprocess.run([*command, '--output', str(output)], cwd=ROOT,
                                 capture_output=True, text=True, timeout=30)
        assert process.returncode == 0, process.stdout + process.stderr
        reports.append(output.read_bytes())
    assert reports[0] == reports[1]
    assert original == (pattern.read_bytes(), predictions.read_bytes(), config.read_bytes())
    report = json.loads(reports[0])
    assert report['schema_version'] == 1
    assert report['recording_offset_seconds'] == 0.02
    assert report['model_version'] == 'synthetic-demo-v1'
    assert report['pattern_id'] == 'synthetic-rock-120'
    assert report['bpm'] == 120
    totals = report['overall']
    expected = {'on_time': 8, 'early': 1, 'late': 2, 'missed': 1, 'extra': 2}
    assert {status: totals[status] for status in expected} == expected
    assert len(report['timeline']) == sum(expected.values())
    assert totals['raw_timing']['mean_signed_error_seconds'] == pytest.approx(
        0.02 + totals['adjusted_timing']['mean_signed_error_seconds'])
    assert {row['instrument'] for row in report['timeline'] if row['prediction_index'] == 0} == {
        'kick', 'hihat',
    }
    assert not any(row['prediction_index'] == 2 for row in report['timeline'])
