"""Synthetic tracking fixtures; these scores and weights are not real models."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from groovemirror_ml.phase3_tracking import EXPERIMENT, LINEAGE_HASHES, track


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return digest(data)


@pytest.fixture
def inputs(tmp_path):
    run = tmp_path / 'candidate'
    run.mkdir()
    models = {}
    for kind in ('classical', 'cnn'):
        weights = f'synthetic {kind} weights'.encode()
        (run / f'{kind}.npz').write_bytes(weights)
        models[kind] = {'artifact_sha256': digest(weights), 'model_version': f'{kind}-sha256:{digest(weights)}',
                        'thresholds': [0.5, 0.5, 0.5], 'history': [{'epoch': 1, 'loss': 0.6}],
                        'train_patches': {'macro': {'f1': 0.9}}, 'validation_patches': {'macro': {'f1': 0.7}},
                        'validation_events': {'macro': {'f1': 0.5}}}
    frozen = {'schema_version': 1, 'selection_split': 'val', 'selected_model': 'classical',
              'preprocessing_version': 'synthetic-v1', 'tolerance_seconds': 0.05,
              'audio_config': {'sample_rate': 22050}, 'patch_config': {'version': 'synthetic'},
              'train_config': {'seed': 42}, 'code': {'git_commit': 'a' * 40}, 'environment': {'seed': 42},
              'manifest_version': 'synthetic-manifest-v1',
              'models': models, **{field: digest(field.encode()) for field in LINEAGE_HASHES}}
    checksum = write_json(run / 'frozen.json', frozen)
    (run / 'frozen.sha256').write_text(checksum + '\n', encoding='ascii')
    report = tmp_path / 'eval.json'
    write_json(report, {'schema_version': 1, 'split': 'val', 'frozen_sha256': checksum,
                        'manifest_sha256': frozen['manifest_sha256'],
                        'preprocessing_version': frozen['preprocessing_version'],
                        'model_version': models['classical']['model_version'],
                        'tolerance_seconds': 0.05, 'patch_metrics': {'macro': {'f1': 0.7}},
                        'recordings': 3, 'evaluation_config_sha256': digest(b'eval config'),
                        'event_metrics': {'macro': {'f1': 0.5}, 'tolerance_seconds': 0.05}})
    return run, report, tmp_path / 'local store'


@pytest.mark.parametrize('name', ['frozen.sha256', 'classical.npz', 'cnn.npz'])
def test_invalid_checksum_creates_no_store(inputs, name):
    run, _, store = inputs
    (run / name).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='does not match|mismatch'):
        track(*inputs)
    assert not store.exists()


@pytest.mark.parametrize('field,value', [('split', 'test'), ('frozen_sha256', 'other'),
    ('manifest_sha256', 'other'), ('preprocessing_version', 'other'), ('model_version', 'other'),
    ('tolerance_seconds', -0.1), ('schema_version', 2), ('recordings', True),
    ('evaluation_config_sha256', 'invalid'), ('event_metrics', {'tolerance_seconds': 0.1})])
def test_report_must_be_linked_to_candidate(inputs, field, value):
    _, report, store = inputs
    data = json.loads(report.read_bytes())
    data[field] = value
    write_json(report, data)
    with pytest.raises(ValueError, match=field):
        track(*inputs)
    assert not store.exists()


def test_local_cli_repeat_and_receipt_recovery(inputs):
    pytest.importorskip('mlflow')
    from mlflow.tracking import MlflowClient

    run, report, store = inputs
    for forbidden in ('raw.wav', 'normalized.json', 'patches.npy'):
        (run / forbidden).write_bytes(b'synthetic private input')
    args = [sys.executable, '-m', 'groovemirror_ml.phase3_tracking', '--run', str(run),
            '--report', str(report), '--store', str(store)]
    env = dict(os.environ, MLFLOW_TRACKING_URI='https://unused.invalid/tracking',
               MLFLOW_REGISTRY_URI='https://unused.invalid/registry', MLFLOW_DISABLE_TELEMETRY='false')
    result = subprocess.run(args, env=env, check=True, capture_output=True, text=True, timeout=60)
    receipt_file = store / 'receipt.json'
    receipt = json.loads(receipt_file.read_bytes())
    assert receipt['run_id'] in result.stdout
    assert receipt['schema_version'] == 1
    assert receipt['frozen_sha256'] == digest((run / 'frozen.json').read_bytes())
    assert receipt['report_sha256'] == digest(report.read_bytes())
    uri = f'sqlite:///{(store / "mlflow.sqlite").as_posix()}'
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment.experiment_id == receipt['experiment_id']
    [logged] = client.search_runs([experiment.experiment_id])
    assert logged.info.status == 'FINISHED'
    assert logged.info.run_id == receipt['run_id']
    assert logged.data.metrics['val.event.macro.f1'] == 0.5
    assert logged.data.metrics['cnn.train_patches.macro.f1'] == 0.9
    assert all(field in logged.data.tags for field in LINEAGE_HASHES)
    expected = {'frozen.json', 'frozen.sha256', 'report.json', 'classical.npz', 'cnn.npz'}
    artifacts = list((store / 'artifacts').rglob('*'))
    assert {item.name for item in artifacts if item.is_file()} == expected
    assert next(item for item in artifacts if item.name == 'report.json').read_bytes() == report.read_bytes()
    receipt_file.unlink()
    assert track(*inputs) == json.loads(receipt_file.read_bytes()) == receipt
    assert len(client.search_runs([experiment.experiment_id])) == 1
    assert logged.data.tags['manifest_version'] == 'synthetic-manifest-v1'
    assert logged.data.tags['git_commit'] == 'a' * 40
    assert logged.data.params['train.seed'] == '42'
    data = json.loads(report.read_bytes())
    data['tolerance_seconds'] = data['event_metrics']['tolerance_seconds'] = 0.1
    data['evaluation_config_sha256'] = digest(b'changed eval config')
    write_json(report, data)
    changed = track(*inputs)
    assert changed['frozen_sha256'] == receipt['frozen_sha256']
    assert changed['run_id'] != receipt['run_id']
    assert len(client.search_runs([experiment.experiment_id])) == 2
    new_run = client.get_run(changed['run_id'])
    assert new_run.data.tags['evaluation_config_sha256'] == data['evaluation_config_sha256']
    assert new_run.data.params['tolerance_seconds'] == '0.1'


def test_reject_existing_remote_artifact_location(inputs):
    pytest.importorskip('mlflow')
    from mlflow.tracking import MlflowClient

    _, _, store = inputs
    store.mkdir()
    uri = f'sqlite:///{(store / "mlflow.sqlite").as_posix()}'
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_experiment(EXPERIMENT, artifact_location='https://unused.invalid/artifacts')
    with pytest.raises(ValueError, match='local file URI'):
        track(*inputs)
