"""Run the development-only preprocessing, training and evaluation stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

from groovemirror_ml.data.phase2 import load_split_manifest
from groovemirror_ml.evaluation.instruments import INSTRUMENTS, patch_metrics
from groovemirror_ml.phase2 import (
    Recording, config_version, fit_candidates, freeze_run, load_candidate,
    read_recording, score_events, sha256, stack, write_json,
)
from groovemirror_ml.phase3_config import load_audio, load_evaluation, load_patch, load_train

SCHEMA_VERSION = 1
DEV_SPLITS = ('train', 'val')
_FEATURE_FILE = re.compile(r'(?:train|val)-[0-9]+\.npz')


def read_json(path: Path) -> dict:
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError(f'Expected a JSON object in {path.name}')
    return document


def preprocess(args: argparse.Namespace) -> None:
    manifest = load_split_manifest(args.manifest)
    validation = read_json(args.validation)
    manifest_digest = sha256(args.manifest)
    dev = [row for row in manifest['recordings'] if row['split'] in DEV_SPLITS]
    counts = {split: sum(row['split'] == split for row in dev) for split in DEV_SPLITS}
    if (validation['manifest_sha256'] != manifest_digest
            or validation['manifest_version'] != manifest['manifest_version']
            or validation['dev_counts'] != counts):
        raise ValueError('Validation output does not describe the current development split')
    audio, patch = load_audio(args.audio_config), load_patch(args.patch_config)
    if audio.sample_rate != patch.sample_rate:
        raise ValueError('Audio and patch sample rates must match')
    root = args.data_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    files = []
    for index, row in enumerate(dev):
        split = row['split']
        recording = read_recording(row, root, audio, patch, detected=split == 'val')
        path = args.output / f'{split}-{index}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, patches=recording.patches, targets=recording.targets,
                                detected_patches=recording.detected_patches,
                                detected_times=recording.detected_times,
                                reference_times=np.array([x['time'] for x in recording.events], dtype=np.float64),
                                reference_classes=np.array([INSTRUMENTS.index(x['instrument'])
                                                            for x in recording.events], dtype=np.int8))
        files.append({'file': path.name, 'split': split, 'sha256': sha256(path)})
    write_json(args.output / 'metadata.json', {
        'schema_version': SCHEMA_VERSION, 'manifest_sha256': manifest_digest,
        'manifest_version': manifest['manifest_version'], 'validation_sha256': sha256(args.validation),
        'audio_config': audio.to_dict(), 'patch_config': patch.to_dict(),
        'preprocessing_version': config_version(audio.to_dict(), patch.to_dict()), 'recordings': files,
    })


def open_features(root: Path, splits: tuple[str, ...]) -> tuple[dict, dict[str, list[Recording]]]:
    meta = read_json(root / 'metadata.json')
    rows: dict[str, list[Recording]] = {split: [] for split in splits}
    if meta['schema_version'] != SCHEMA_VERSION or not all(split in DEV_SPLITS for split in splits):
        raise ValueError('Unsupported development features schema or partition')
    names = set()
    for row in meta['recordings']:
        split, name = row['split'], row['file']
        if (split not in DEV_SPLITS or not _FEATURE_FILE.fullmatch(name)
                or not name.startswith(split + '-') or name in names):
            raise ValueError('Invalid or duplicate development feature file')
        names.add(name)
        if split not in rows:
            continue
        path = root / name
        if path.is_symlink() or sha256(path) != row['sha256']:
            raise ValueError(f'Development feature checksum mismatch: {name}')
        with np.load(path, allow_pickle=False) as arrays:
            events = [{'time': float(time), 'instrument': INSTRUMENTS[int(label)]}
                      for time, label in zip(arrays['reference_times'], arrays['reference_classes'], strict=True)]
            rows[split].append(Recording(events, arrays['targets'], arrays['patches'],
                                         arrays['detected_times'], arrays['detected_patches']))
    if any(not partition for partition in rows.values()):
        raise ValueError('Expected nonempty development feature partitions')
    return meta, rows


def train(args: argparse.Namespace) -> None:
    from groovemirror_ml.features import AudioConfig
    from groovemirror_ml.features.patches import PatchConfig

    config = load_train(args.config)
    meta, rows = open_features(args.features, DEV_SPLITS)
    audio, patch = AudioConfig(**meta['audio_config']), PatchConfig.from_dict(meta['patch_config'])
    preprocessing = config_version(audio.to_dict(), patch.to_dict())
    if meta['preprocessing_version'] != preprocessing:
        raise ValueError('Feature preprocessing digest mismatch')
    x_train, y_train = stack(rows['train'])
    tolerance = config['selection_tolerance_seconds']
    lock_digest = sha256(args.environment_lock)
    config_digest = sha256(args.config)
    feature_digest = sha256(args.features / 'metadata.json')
    runs = fit_candidates(x_train, y_train, rows['val'], args.output, config['seed'], config['epochs'],
                          config['batch_size'], preprocessing, tolerance, grid=tuple(config['threshold_grid']),
                          l2=config['l2'], learning_rate=config['learning_rate'])
    freeze_run(args.output, meta['manifest_version'], meta['manifest_sha256'], audio, patch, tolerance,
               config['seed'], config['epochs'], config['batch_size'], runs, extra={
                   'feature_metadata_sha256': feature_digest, 'train_config': config,
                   'training_config_sha256': config_digest, 'environment_lock_sha256': lock_digest,
               })


def evaluate(args: argparse.Namespace) -> None:
    frozen, candidate, model, _, _, frozen_digest = load_candidate(args.run)
    if sha256(args.features / 'metadata.json') != frozen['feature_metadata_sha256']:
        raise ValueError('Development features differ from the frozen candidate')
    meta, rows = open_features(args.features, ('val',))
    if meta['manifest_sha256'] != frozen['manifest_sha256']:
        raise ValueError('Development manifest differs from the frozen candidate')
    tolerance = load_evaluation(args.config)['tolerance_seconds']
    validation = rows['val']
    x_val, y_val = stack(validation)
    thresholds = candidate['thresholds']
    model_version, preprocessing = candidate['model_version'], frozen['preprocessing_version']
    write_json(args.output, {
        'schema_version': SCHEMA_VERSION, 'split': 'val', 'recordings': len(validation),
        'frozen_sha256': frozen_digest, 'manifest_sha256': frozen['manifest_sha256'],
        'model_version': model_version, 'preprocessing_version': preprocessing,
        'tolerance_seconds': tolerance, 'evaluation_config_sha256': sha256(args.config),
        'patch_metrics': patch_metrics(y_val, model.predict_proba(x_val), thresholds),
        'event_metrics': score_events(model, validation, thresholds, model_version, preprocessing, tolerance),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True)
    for name, handler, required in (
        ('preprocess', preprocess, ('manifest', 'data-root', 'validation', 'audio-config', 'patch-config')),
        ('train', train, ('features', 'config')),
        ('evaluate', evaluate, ('features', 'run', 'config')),
    ):
        stage = stages.add_parser(name)
        for flag in (*required, 'output'):
            stage.add_argument(f'--{flag}', type=Path, required=True)
        if name == 'train':
            stage.add_argument('--environment-lock', type=Path, default=Path('requirements-phase3.lock.txt'))
        stage.set_defaults(handler=handler)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, IndexError, KeyError, TypeError, RuntimeError, ValueError) as exc:
        print(f'Phase 3: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
