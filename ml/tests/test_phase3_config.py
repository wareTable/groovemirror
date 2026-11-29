"""Check the shipped configuration and rejection of ambiguous or invalid YAML."""
from pathlib import Path

import pytest

from groovemirror_ml.features.audio import AudioConfig
from groovemirror_ml.features.patches import PatchConfig
from groovemirror_ml.phase3_config import load_audio, load_evaluation, load_patch, load_train

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_shipped_configs():
    assert load_audio(CONFIGS / "audio.yaml") == AudioConfig()
    assert load_patch(CONFIGS / "phase3/patch.yaml") == PatchConfig()
    assert load_train(CONFIGS / "phase3/train.yaml") == {
        "seed": 0, "epochs": 12, "batch_size": 64, "selection_tolerance_seconds": .05,
        "learning_rate": .001, "l2": 1., "threshold_grid": [.2, .3, .4, .5, .6, .7, .8],
    }
    assert load_evaluation(CONFIGS / "phase3/evaluation.yaml") == {"tolerance_seconds": .05}


@pytest.mark.parametrize("text", [
    "[]", "{}", "tolerance_seconds: .05\nignored: true", "tolerance_seconds: .nan",
    "tolerance_seconds: true", "tolerance_seconds: '0.05'", "tolerance_seconds: 0",
    "tolerance_seconds: .05\ntolerance_seconds: .1", "tolerance_seconds: [",
    "tolerance_seconds: !!python/object:example {}", "true: .05",
])
def test_invalid_evaluation(tmp_path, text):
    path = tmp_path / "evaluation.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_evaluation(path)


@pytest.mark.parametrize(("file", "loader", "before", "after"), [
    ("audio.yaml", load_audio, "backtrack: false", "backtrack: 0"),
    ("phase3/patch.yaml", load_patch, "logmel-v1", "logmel-v2"),
    ("phase3/train.yaml", load_train, "seed: 0", "seed: false"),
    ("phase3/train.yaml", load_train, "epochs: 12", "epochs: 0"),
    ("phase3/train.yaml", load_train, "learning_rate: 0.001", "learning_rate: -.inf"),
    ("phase3/train.yaml", load_train, "0.2, 0.3", "0.3, 0.3"),
    ("phase3/train.yaml", load_train, "0.8]", "1.1]"),
])
def test_invalid_audio_patch_and_train(tmp_path, file, loader, before, after):
    path = tmp_path / "config.yaml"
    path.write_text((CONFIGS / file).read_text(encoding="utf-8").replace(before, after),
                    encoding="utf-8")
    with pytest.raises(ValueError):
        loader(path)
