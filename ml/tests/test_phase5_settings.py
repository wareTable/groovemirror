"""The local prototype rejects remote services and unpinned model paths."""
import pytest

from groovemirror_ml.phase5_settings import Settings


@pytest.fixture
def local_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    values = {
        "GROOVEMIRROR_DATABASE_URL": "postgresql://example@127.0.0.1:15435/test",
        "GROOVEMIRROR_REDIS_URL": "redis://[::1]:16385/0",
        "GROOVEMIRROR_AUDIO_ROOT": "artifacts/test-uploads",
        "GROOVEMIRROR_MODEL_RUN_DIR": "artifacts/test-model",
        "GROOVEMIRROR_MODEL_FREEZE_SHA256": "a" * 64,
        "GROOVEMIRROR_RECORDING_OFFSET_SECONDS": "0.02",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return tmp_path


def test_loads_explicit_local_model_and_paths(local_env):
    settings = Settings.from_env()
    assert settings.model_freeze_sha256 == "a" * 64
    assert settings.audio_root == local_env / "artifacts/test-uploads"
    assert settings.model_run_dir == local_env / "artifacts/test-model"
    assert settings.recording_offset_seconds == 0.02
    assert settings.patterns_dir == local_env / "examples/rhythm/patterns"
    assert settings.scoring_config_path == local_env / "configs/rhythm_scoring.yaml"


@pytest.mark.parametrize(("variable", "value"), [
    ("DATABASE_URL", "postgresql://example.invalid/test"),
    ("DATABASE_URL", "postgresql://[::1]:0/test"),
    ("DATABASE_URL", "postgresql://127.0.0.1/test?host=example.invalid"),
    ("REDIS_URL", "redis://0.0.0.0/0"),
    ("MODEL_RUN_DIR", ""),
    ("MODEL_RUN_DIR", "artifacts/test-uploads/models"),
    ("MODEL_FREEZE_SHA256", "latest"),
    ("AUDIO_ROOT", "web/public"),
    ("AUDIO_ROOT", "artifacts"),
    ("RECORDING_OFFSET_SECONDS", "nan"),
    ("RECORDING_OFFSET_SECONDS", "1.1"),
])
def test_invalid_value_names_variable_without_echoing_secret(local_env, monkeypatch, variable, value):
    monkeypatch.setenv(f"GROOVEMIRROR_{variable}", value)
    with pytest.raises(ValueError, match=variable if variable != "MODEL_RUN_DIR" or not value else "overlap") as error:
        Settings.from_env()
    assert "example.invalid" not in str(error.value)
