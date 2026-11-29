"""Stage and audit only the train/validation WAV and XML inputs for Phase 3."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .data.phase2 import load_split_manifest


def _inputs(manifest: Path) -> tuple[dict, dict[str, str]]:
    checksum = sha256(manifest.read_bytes()).hexdigest()
    doc = load_split_manifest(manifest)
    if sha256(manifest.read_bytes()).hexdigest() != checksum:
        raise ValueError("Manifest changed during validation")
    counts = Counter()
    expected = {}
    for row in doc["recordings"]:
        if row["split"] not in ("train", "val"):
            continue
        counts[row["split"]] += 1
        for kind in ("audio", "raw_annotation"):
            expected[row[f"{kind}_path"]] = row[f"{kind}_sha256"]
    return {
        "manifest_sha256": checksum,
        "manifest_version": doc["manifest_version"],
        "dev_counts": dict(counts),
        "corrections_policy": "none",
    }, expected


def _plain(path: Path, *, directory: bool = False) -> None:
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    if directory:
        valid = stat.S_ISDIR(info.st_mode)
    else:
        valid = stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if reparse or not valid:
        raise ValueError(f"Not a plain {'directory' if directory else 'file'}: {path}")


def _source_path(root: Path, name: str) -> Path:
    relative = Path(name)
    for parent in reversed(relative.parents):
        _plain(root / parent, directory=True)
    path = root / relative
    _plain(path)
    return path


def _verify(root: Path, expected: dict[str, str]) -> None:
    # Check names before opening payloads so surprises (including test files)
    # are rejected without reading their contents.
    directories = {parent.as_posix() for name in expected for parent in Path(name).parents}

    def inventory(directory: Path) -> set[str]:
        _plain(directory, directory=True)
        result = set()
        for path in sorted(directory.iterdir()):
            name = path.relative_to(root).as_posix()
            if name in directories:
                result.update(inventory(path))
            elif name in expected:
                _plain(path)
                result.add(name)
            else:
                raise ValueError(f"Unexpected staged path: {name}")
        return result

    missing = expected.keys() - inventory(root)
    if missing:
        raise ValueError(f"Missing staged paths: {', '.join(sorted(missing))}")
    for name, checksum in sorted(expected.items()):
        with (root / name).open("rb") as stream:
            if sha256_file(stream) != checksum:
                raise ValueError(f"SHA256 mismatch: {name}")


def sha256_file(stream) -> str:
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def stage(source_root: Path, manifest: Path, output: Path) -> None:
    """Build a new verified stage or verify an existing one without repairing it."""
    _, expected = _inputs(manifest)
    if output.exists() or output.is_symlink():
        _verify(output, expected)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase3-stage-", dir=output.parent) as temp:
        candidate = Path(temp) / "stage"
        for name in sorted(expected):
            source = _source_path(source_root, name)
            target = candidate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        _verify(candidate, expected)
        candidate.rename(output)


def validate(manifest: Path, data_root: Path, output: Path) -> dict:
    """Verify the entire staged tree, then atomically write its deterministic report."""
    resolved = output.resolve()
    if (resolved.suffix.lower() in {".wav", ".xml"} or resolved == manifest.resolve()
            or resolved.is_relative_to(data_root.resolve())):
        raise ValueError("Report must be separate from the manifest and audio/annotation inputs")
    report, expected = _inputs(manifest)
    _verify(data_root, expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write((json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            stream.close()
            os.replace(temp, output)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, root in (("stage", "source-root"), ("validate", "data-root")):
        args = commands.add_parser(command)
        args.add_argument(f"--{root}", required=True, type=Path)
        args.add_argument("--manifest", required=True, type=Path)
        args.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "stage":
            stage(args.source_root, args.manifest, args.output)
        else:
            validate(args.manifest, args.data_root, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
