"""Track a frozen development candidate in an explicitly local MLflow store."""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

EXPERIMENT = 'groovemirror-phase3'
MODELS = ('classical', 'cnn')
LINEAGE_HASHES = ('manifest_sha256', 'feature_metadata_sha256', 'training_config_sha256',
                  'environment_lock_sha256')
REPORT_FIELDS = {'schema_version', 'split', 'frozen_sha256', 'manifest_sha256',
                 'preprocessing_version', 'model_version', 'tolerance_seconds',
                 'patch_metrics', 'event_metrics', 'recordings', 'evaluation_config_sha256'}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be a JSON object')
    return value


def _read_json(data, name):
    def reject_constant(value):
        raise ValueError(f'{name} contains nonfinite JSON constant {value}')

    return _object(json.loads(data, parse_constant=reject_constant), name)


def _local_child(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'{name} escapes its local directory')
    return path


def _load_inputs(directory, report_file):
    directory = directory.resolve()
    frozen_bytes = _local_child(directory, 'frozen.json').read_bytes()
    freeze_hash = _digest(frozen_bytes)
    sidecar = _local_child(directory, 'frozen.sha256').read_bytes()
    if sidecar.decode('ascii').strip() != freeze_hash:
        raise ValueError('frozen.sha256 does not match frozen.json')
    frozen = _read_json(frozen_bytes, 'frozen.json')
    selected = frozen.get('selected_model')
    if (type(frozen.get('schema_version')) is not int or frozen['schema_version'] != 1
            or frozen.get('selection_split') != 'val' or selected not in MODELS):
        raise ValueError('Expected a schema-version-1 validation freeze')
    for field in LINEAGE_HASHES:
        if not isinstance(frozen.get(field), str) or not re.fullmatch('[0-9a-f]{64}', frozen[field]):
            raise ValueError(f'Invalid frozen {field}')
    for field in ('audio_config', 'patch_config', 'train_config', 'code', 'environment'):
        _object(frozen.get(field), field)
    if not isinstance(frozen.get('preprocessing_version'), str) or not frozen['preprocessing_version']:
        raise ValueError('Invalid preprocessing_version')
    tolerance = frozen.get('tolerance_seconds')
    if type(tolerance) not in (int, float) or not 0 <= tolerance <= 1:
        raise ValueError('Invalid tolerance_seconds')

    models = _object(frozen.get('models'), 'models')
    if set(models) != set(MODELS):
        raise ValueError('Expected both classical and CNN model metadata')
    artifacts = {'frozen.json': frozen_bytes, 'frozen.sha256': sidecar}
    for kind in MODELS:
        row = _object(models[kind], kind)
        filename = f'{kind}.npz'
        payload = _local_child(directory, filename).read_bytes()
        checksum = _digest(payload)
        if row.get('artifact_sha256') != checksum or row.get('model_version') != f'{kind}-sha256:{checksum}':
            raise ValueError(f'{kind} model hash/version mismatch')
        for field in ('train_patches', 'validation_patches', 'validation_events'):
            _object(row.get(field), f'{kind}.{field}')
        if not isinstance(row.get('history'), (list, dict)) or not isinstance(row.get('thresholds'), list):
            raise ValueError(f'Invalid {kind} history or thresholds')
        artifacts[filename] = payload

    report_bytes = report_file.read_bytes()
    report = _read_json(report_bytes, 'evaluation report')
    expected = {'schema_version': 1, 'split': 'val', 'frozen_sha256': freeze_hash,
                'manifest_sha256': frozen['manifest_sha256'],
                'preprocessing_version': frozen['preprocessing_version'],
                'model_version': models[selected]['model_version']}
    if set(report) != REPORT_FIELDS:
        raise ValueError('Unexpected validation report fields')
    for field, value in expected.items():
        actual = report[field]
        if isinstance(actual, bool) or actual != value or (field == 'schema_version' and type(actual) is not int):
            raise ValueError(f'Validation report {field} does not match the freeze')
    for field in ('patch_metrics', 'event_metrics'):
        _object(report[field], field)
    digest = report['evaluation_config_sha256']
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Invalid evaluation_config_sha256')
    if type(report['recordings']) is not int or report['recordings'] < 1:
        raise ValueError('Invalid recordings count')
    tolerance = report['tolerance_seconds']
    if type(tolerance) not in (int, float) or not 0 <= tolerance <= 1:
        raise ValueError('Invalid report tolerance_seconds')
    event_tolerance = report['event_metrics'].get('tolerance_seconds')
    if type(event_tolerance) not in (int, float) or event_tolerance != tolerance:
        raise ValueError('event_metrics.tolerance_seconds does not match the report')
    artifacts['report.json'] = report_bytes
    return frozen, report, artifacts, freeze_hash, _digest(report_bytes)


def _file_uri_path(uri):
    parts = urlsplit(uri)
    if parts.scheme != 'file' or parts.netloc or parts.query or parts.fragment:
        raise ValueError('MLflow artifact location must be an explicitly local file URI')
    return Path(url2pathname(parts.path)).resolve()


def _metrics(data, prefix):
    if isinstance(data, dict):
        for key, value in data.items():
            # Keep metric keys portable (report labels can include punctuation).
            component = re.sub(r'[^a-zA-Z0-9_-]', '_', key)
            yield from _metrics(value, f'{prefix}.{component}')
    elif type(data) in (int, float):
        if not math.isfinite(data):
            raise ValueError(f'Nonfinite metric: {prefix}')
        yield prefix, float(data)


def _write_receipt(store, receipt):
    path = store / 'receipt.json'
    data = json.dumps(receipt, indent=2, sort_keys=True) + '\n'
    if path.is_file() and not path.is_symlink() and path.read_text(encoding='utf-8') == data:
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=store,
                                         prefix='.receipt-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def track(directory: Path, report_file: Path, store: Path) -> dict:
    """Log one validation result; sequential retries reuse a FINISHED run."""
    frozen, report, artifacts, freeze_hash, report_hash = _load_inputs(directory, report_file)
    metrics = dict(_metrics(report['patch_metrics'], 'val.patch'))
    metrics.update(_metrics(report['event_metrics'], 'val.event'))
    for kind in MODELS:
        for field in ('train_patches', 'validation_patches', 'validation_events'):
            metrics.update(_metrics(frozen['models'][kind][field], f'{kind}.{field}'))

    # Disable telemetry before importing MLflow, even if the caller opted in.
    os.environ['MLFLOW_DISABLE_TELEMETRY'] = 'true'
    from mlflow.tracking import MlflowClient

    store = store.resolve()
    if store.as_posix().startswith('//'):
        raise ValueError('MLflow store must not be on a UNC path')
    store.mkdir(parents=True, exist_ok=True)
    artifact_root = _local_child(store, 'artifacts')
    artifact_root.mkdir(exist_ok=True)
    database = _local_child(store, 'mlflow.sqlite')
    if any(char in database.as_posix() for char in '?#'):
        raise ValueError('MLflow store path must not contain ? or #')
    uri = f'sqlite:///{database.as_posix()}'
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT, artifact_location=artifact_root.as_uri())
    else:
        if _file_uri_path(experiment.artifact_location) != artifact_root:
            raise ValueError('Existing MLflow experiment has a different artifact directory')
        experiment_id = experiment.experiment_id
    identity = _digest(f'{freeze_hash}:{report_hash}'.encode('ascii'))
    runs = client.search_runs([experiment_id],
                              filter_string=f"tags.phase3_key = '{identity}' AND attributes.status = 'FINISHED'",
                              max_results=1)
    if runs:
        run = runs[0]
    else:
        tags = {'phase3_key': identity, 'split': 'val', 'frozen_sha256': freeze_hash,
                'report_sha256': report_hash, 'preprocessing_version': report['preprocessing_version'],
                'model_version': report['model_version'], 'selected_model': frozen['selected_model'],
                **{field: frozen[field] for field in LINEAGE_HASHES}}
        tags['evaluation_config_sha256'] = report['evaluation_config_sha256']
        tags['manifest_version'] = frozen['manifest_version']
        if frozen['code'].get('git_commit') is not None:
            tags['git_commit'] = frozen['code']['git_commit']
        run = client.create_run(experiment_id, tags=tags, run_name='phase3-validation')
        run_id = run.info.run_id
        try:
            location = _file_uri_path(run.info.artifact_uri)
            if location == artifact_root or not location.is_relative_to(artifact_root):
                raise ValueError('MLflow run artifacts would escape the local artifact directory')
            client.log_param(run_id, 'tolerance_seconds', report['tolerance_seconds'])
            for key, value in frozen['train_config'].items():
                client.log_param(run_id, f'train.{key}', json.dumps(value, sort_keys=True, allow_nan=False))
            for key, value in metrics.items():
                client.log_metric(run_id, key, value, synchronous=True)
            # Explicit allowlist; never log the whole input directory. Frozen JSON
            # retains configs, histories, thresholds, and code/environment/data lineage.
            with tempfile.TemporaryDirectory(dir=store, prefix='.tracking-') as temporary:
                for name, payload in artifacts.items():
                    path = Path(temporary) / name
                    path.write_bytes(payload)
                    client.log_artifact(run_id, str(path))
            client.set_terminated(run_id, status='FINISHED')
        except Exception:
            client.set_terminated(run_id, status='FAILED')
            raise
    receipt = {'schema_version': 1, 'run_id': run.info.run_id, 'experiment_id': experiment_id,
               'frozen_sha256': freeze_hash, 'report_sha256': report_hash}
    _write_receipt(store, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--store', type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = track(args.run, args.report, args.store)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f'phase3 tracking: {error}\n')
    print(f"Tracked validation run {receipt['run_id']}")


if __name__ == '__main__':
    main()
