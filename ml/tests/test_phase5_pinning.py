"""Check the metadata-only candidate pin and the checked artifact snapshot."""
import pytest

from groovemirror_ml import phase2
from groovemirror_ml.evaluation.instruments import INSTRUMENTS
from groovemirror_ml.features import AudioConfig
from groovemirror_ml.features.patches import PatchConfig


@pytest.fixture
def frozen_fixture(tmp_path):
    artifact = tmp_path / "classical.npz"
    artifact.write_bytes(b"synthetic artifact bytes, not a model")
    artifact_hash = phase2.sha256(artifact)
    audio, patch = AudioConfig().to_dict(), PatchConfig().to_dict()
    path = tmp_path / "frozen.json"
    phase2.write_json(path, {
        "schema_version": 1, "selection_split": "val", "selected_model": "classical",
        "instruments": list(INSTRUMENTS), "audio_config": audio, "patch_config": patch,
        "preprocessing_version": phase2.config_version(audio, patch),
        "models": {"classical": {"artifact_sha256": artifact_hash,
                                 "model_version": f"classical-sha256:{artifact_hash}"}},
    })
    freeze_hash = phase2.sha256(path)
    (tmp_path / "frozen.sha256").write_text(freeze_hash, encoding="ascii")
    return tmp_path, artifact, freeze_hash


def test_verify_candidate_does_not_deserialize(frozen_fixture, monkeypatch):
    directory, artifact, freeze_hash = frozen_fixture
    monkeypatch.setattr(phase2, "load_model", lambda _: pytest.fail("deserialized model in verifier"))
    _, row, path, _, _, digest = phase2.verify_candidate(directory, reviewed_digest=freeze_hash)
    assert digest == freeze_hash and path == artifact
    assert row["artifact_sha256"] == phase2.sha256(artifact)


def test_load_candidate_rejects_change_after_initial_verification(frozen_fixture, monkeypatch):
    directory, artifact, freeze_hash = frozen_fixture
    verify = phase2.verify_candidate

    def verify_and_change(*args, **kwargs):
        result = verify(*args, **kwargs)
        artifact.write_bytes(b"changed after verifying the path")
        return result

    monkeypatch.setattr(phase2, "verify_candidate", verify_and_change)
    monkeypatch.setattr(phase2, "load_model", lambda _: pytest.fail("deserialized changed model"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        phase2.load_candidate(directory, reviewed_digest=freeze_hash)
