"""Use an explicitly approved, local Phase 2/3 frozen candidate without promotion."""

from pathlib import Path
import re


def _verified_pin(run_dir: str | Path, expected_sha256: str):
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("An explicit SHA-256 digest is required for the local model freeze")

    from .phase2 import verify_candidate

    frozen, row, artifact, audio, patch, digest = verify_candidate(
        Path(run_dir), reviewed_digest=expected_sha256,
    )
    pin = {
        "model_version": row["model_version"],
        "preprocessing_version": frozen["preprocessing_version"],
        "freeze_sha256": digest,
        "artifact_sha256": row["artifact_sha256"],
        "model_kind": frozen["selected_model"],
    }
    return pin, row["thresholds"], artifact, audio, patch


def pin_model(run_dir: str | Path, expected_sha256: str) -> dict:
    """Return verified public-safe identifiers without loading model weights."""
    pin, *_ = _verified_pin(run_dir, expected_sha256)
    return pin


def load_pinned_model(run_dir: str | Path, expected_sha256: str, stored_pin: dict):
    """Check the saved pin against the fresh asset before loading inference weights."""
    from .phase2 import load_verified_artifact

    pin, thresholds, artifact, audio, patch = _verified_pin(run_dir, expected_sha256)
    if pin != stored_pin:
        raise ValueError("The verified candidate differs from the saved model pin")
    return pin, thresholds, load_verified_artifact(artifact, pin["artifact_sha256"]), audio, patch
