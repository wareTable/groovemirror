"""Exercise the comparison CLI with synthetic reports and mock weight bytes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'verify_phase3.py'


def snapshot(root, *, weight=b'mock weights', **changes):
    (root / 'candidate').mkdir(parents=True)
    (root / 'candidate' / 'classical.npz').write_bytes(b'mock classical weights')
    (root / 'candidate' / 'cnn.npz').write_bytes(weight)
    report = {
        'schema_version': 1, 'split': 'val', 'manifest_sha256': 'manifest',
        'frozen_sha256': 'first', 'preprocessing_version': 'patches-v1',
        'model_version': 'model-v1', 'tolerance_seconds': 0.05,
        'patch_metrics': {'f1': 0.5}, 'event_metrics': {'errors': [0.01, None]},
    }
    (root / 'validation.json').write_text(json.dumps(report | changes), encoding='utf-8')
    return root


def run(left, right, *options):
    return subprocess.run([sys.executable, str(SCRIPT), str(left), str(right), *options],
                          capture_output=True, text=True, check=False)


def test_equal_metrics_and_weights_allow_different_lineage(tmp_path):
    left = snapshot(tmp_path / 'left')
    right = snapshot(tmp_path / 'right', frozen_sha256='second', generated_at='later')
    result = run(left, right)
    assert result.returncode == 0, result.stderr
    evidence = json.loads(result.stdout)
    assert evidence['weights_equal']
    assert all(evidence['fields_equal'].values())
    assert evidence['frozen_sha256'] == {'left': 'first', 'right': 'second'}


@pytest.mark.parametrize('changes,field', [
    ({'weight': b'other weights'}, 'weights_equal'),
    ({'patch_metrics': {'f1': 0.51}}, 'patch_metrics'),
    ({'event_metrics': {'errors': [0.02, None]}}, 'event_metrics'),
    ({'manifest_sha256': 'different'}, 'manifest_sha256'),
    ({'tolerance_seconds': 0.04}, 'tolerance_seconds'),
])
def test_repeat_rejects_changed_evidence(tmp_path, changes, field):
    result = run(snapshot(tmp_path / 'left'), snapshot(tmp_path / 'right', **changes))
    assert result.returncode == 1, result.stderr
    evidence = json.loads(result.stdout)
    assert not (evidence[field] if field == 'weights_equal' else evidence['fields_equal'][field])


def test_tolerance_change_allows_only_event_metric_difference(tmp_path):
    left = snapshot(tmp_path / 'left')
    right = snapshot(tmp_path / 'right', tolerance_seconds=0.04, event_metrics={'f1': 0.4})
    assert run(left, right, '--tolerance-change').returncode == 0
    assert run(left, left, '--tolerance-change').returncode == 1
    changed = snapshot(tmp_path / 'third', tolerance_seconds=0.04, patch_metrics={'f1': 0.4})
    assert run(left, changed, '--tolerance-change').returncode == 1


@pytest.mark.parametrize('changes', [{'split': 'test'}, {'patch_metrics': {}},
                                     {'event_metrics': {'f1': float('nan')}}])
def test_malformed_or_non_validation_report_is_an_error(tmp_path, changes):
    result = run(snapshot(tmp_path / 'left'), snapshot(tmp_path / 'right', **changes))
    assert result.returncode == 2
    assert 'error:' in result.stderr
