"""Explicit local-only settings for the single-user analysis prototype."""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _local_url(value: str, schemes: set[str], variable: str) -> str:
    """Allow explicit numeric loopback addresses only, with no driver overrides."""
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port
        if (parsed.scheme in schemes and host is not None and port != 0
                and ipaddress.ip_address(host).is_loopback
                and not parsed.query and not parsed.fragment):
            return value
    except ValueError:
        pass
    raise ValueError(f"{variable} must be a loopback URL with no query or fragment")


def _strict_child(child: Path, parent: Path) -> bool:
    return child != parent and child.is_relative_to(parent)


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str
    audio_root: Path
    patterns_dir: Path
    scoring_config_path: Path
    model_run_dir: Path
    model_freeze_sha256: str
    recording_offset_seconds: float = 0.0

    @classmethod
    def from_env(cls) -> Settings:
        """Load from the operator's environment. Start from the repository root."""
        artifact_root = Path("artifacts").resolve()
        audio_root = Path(os.environ.get("GROOVEMIRROR_AUDIO_ROOT", "artifacts/phase5-private")).resolve()
        model_path = os.environ.get("GROOVEMIRROR_MODEL_RUN_DIR", "")
        if not model_path.strip():
            raise ValueError("Set GROOVEMIRROR_MODEL_RUN_DIR explicitly for the local prototype")
        model_root = Path(model_path).resolve()
        if not _strict_child(audio_root, artifact_root):
            raise ValueError("GROOVEMIRROR_AUDIO_ROOT must be a private directory under artifacts/")
        if audio_root.is_relative_to(model_root) or model_root.is_relative_to(audio_root):
            raise ValueError("The model and private audio directories must not overlap")
        freeze = os.environ.get("GROOVEMIRROR_MODEL_FREEZE_SHA256", "").strip().lower()
        if not _SHA256.fullmatch(freeze):
            raise ValueError("Set GROOVEMIRROR_MODEL_FREEZE_SHA256 to the approved local freeze digest")
        try:
            offset = float(os.environ.get("GROOVEMIRROR_RECORDING_OFFSET_SECONDS", "0"))
        except ValueError:
            offset = math.nan
        if not math.isfinite(offset) or abs(offset) > 1:
            raise ValueError("GROOVEMIRROR_RECORDING_OFFSET_SECONDS must be between -1 and 1")
        database = _local_url(os.environ.get("GROOVEMIRROR_DATABASE_URL", ""),
                              {"postgresql", "postgres"}, "GROOVEMIRROR_DATABASE_URL")
        redis = _local_url(os.environ.get("GROOVEMIRROR_REDIS_URL", "redis://127.0.0.1:6379/0"),
                           {"redis", "rediss"}, "GROOVEMIRROR_REDIS_URL")
        return cls(database, redis, audio_root, Path("examples/rhythm/patterns").resolve(),
                   Path("configs/rhythm_scoring.yaml").resolve(), model_root, freeze, offset)
