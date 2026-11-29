"""Development-stage boundary checks using synthetic patch fixtures."""
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from groovemirror_ml import phase3
from groovemirror_ml.features.audio import AudioConfig
from groovemirror_ml.features.patches import PatchConfig


def test_preprocessing_excludes_holdout_and_detects_tampering(tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.json'
    rows = [{'split': split} for split in ('train', 'val', 'test')]
    phase3.write_json(manifest, {'manifest_version': 'synthetic-test', 'recordings': rows})
    validation = tmp_path / 'validated.json'
    phase3.write_json(validation, {'manifest_version': 'synthetic-test',
                                  'manifest_sha256': phase3.sha256(manifest),
                                  'dev_counts': {'train': 1, 'val': 1}})
    monkeypatch.setattr(phase3, 'load_split_manifest', phase3.read_json)
    monkeypatch.setattr(phase3, 'load_audio', lambda path: AudioConfig())
    monkeypatch.setattr(phase3, 'load_patch', lambda path: PatchConfig())
    calls = []

    def read_recording(row, *_args, detected):
        calls.append((row['split'], detected))
        assert row['split'] in ('train', 'val')
        return phase3.Recording([{'time': 0.2, 'instrument': 'hihat'}],
                                np.array([[0, 0, 1]], dtype=np.float32),
                                np.zeros((1, 40, 24), dtype=np.float32),
                                np.empty(0), np.empty((0, 40, 24), dtype=np.float32))

    monkeypatch.setattr(phase3, 'read_recording', read_recording)
    features = tmp_path / 'patches'
    phase3.preprocess(Namespace(manifest=manifest, validation=validation, data_root=tmp_path,
                               audio_config=Path('unused'), patch_config=Path('unused'), output=features))
    assert calls == [('train', False), ('val', True)]
    _, partitions = phase3.open_features(features, ('train', 'val'))
    assert [len(partitions[split]) for split in ('train', 'val')] == [1, 1]
    assert partitions['train'][0].patches.shape == (1, 40, 24)
    (features / 'train-0.npz').write_bytes(b'changed')
    # Validation-stage feature loading does not read train data.
    _, val = phase3.open_features(features, ('val',))
    assert set(val) == {'val'}
    with pytest.raises(ValueError, match='checksum mismatch'):
        phase3.open_features(features, ('train', 'val'))
    with pytest.raises(ValueError, match='partition'):
        phase3.open_features(features, ('test',))


def test_evaluation_rejects_feature_manifest_mismatch_before_loading(tmp_path, monkeypatch):
    args = Namespace(run=tmp_path/'candidate', features=tmp_path/'patches')
    args.features.mkdir()
    phase3.write_json(args.features/'metadata.json', {'changed': True})
    monkeypatch.setattr(phase3, 'load_candidate', lambda _: (
        {'feature_metadata_sha256': 'absent'}, {}, None, None, None, 'test-digest'))
    with pytest.raises(ValueError, match='differ from the frozen'):
        phase3.evaluate(args)
