"""Synthetic payloads exercise staging without relying on downloaded recordings."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from groovemirror_ml.phase3_data import main, stage, validate


@pytest.fixture
def corpus(tmp_path):
    source, output = tmp_path / "source", tmp_path / "stage"
    manifest, report = tmp_path / "manifest.json", tmp_path / "report.json"
    rows = []
    for split, group in (("train", "RealDrum01"), ("val", "WaveDrum01"), ("test", "WaveDrum02")):
        rid = f"{group}_00"
        row = {"recording_id": rid, "recording_group": group, "split": split}
        for key, folder, suffix in (("audio", "audio", "wav"),
                                    ("raw_annotation", "annotation_xml", "xml")):
            name = f"data/raw/idmt/{folder}/{rid}#MIX.{suffix}"
            payload = f"synthetic-{split}-{key}".encode()
            row[f"{key}_path"] = name
            row[f"{key}_sha256"] = sha256(payload).hexdigest()
            if split != "test":
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        rows.append(row)
    manifest.write_text(json.dumps({"manifest_version": "idmt-phase2-v1", "recordings": rows}),
                        encoding="utf-8")
    return source, manifest, output, report, rows


def test_cli_and_deterministic_report(corpus):
    source, manifest, output, report, rows = corpus
    main(["stage", "--source-root", str(source), "--manifest", str(manifest),
          "--output", str(output)])
    stage(Path("nonexistent-source"), manifest, output)  # existing stage checks only itself
    args = ["validate", "--data-root", str(output), "--manifest", str(manifest),
            "--output", str(report)]
    main(args)
    first = report.read_bytes()
    main(args)
    assert report.read_bytes() == first
    assert json.loads(first) == {
        "manifest_version": "idmt-phase2-v1", "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "dev_counts": {"train": 1, "val": 1}, "corrections_policy": "none",
    }
    assert not (output / rows[-1]["audio_path"]).exists()
    assert not (output / rows[-1]["raw_annotation_path"]).exists()


@pytest.mark.parametrize("defect", ["extra", "corrupt", "missing"])
def test_reject_invalid_stage(corpus, defect):
    source, manifest, output, report, rows = corpus
    stage(source, manifest, output)
    path = output / rows[0]["audio_path"]
    if defect == "extra":
        (output / rows[-1]["audio_path"]).write_bytes(b"synthetic held-out payload")
    elif defect == "corrupt":
        path.write_bytes(b"wrong")
    else:
        path.unlink()
    with pytest.raises(ValueError):
        stage(source, manifest, output)
    with pytest.raises(ValueError):
        validate(manifest, output, report)
    assert not report.exists()


def test_corrupt_source_leaves_no_stage(corpus):
    source, manifest, output, _, rows = corpus
    (source / rows[1]["raw_annotation_path"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        stage(source, manifest, output)
    assert not output.exists()


def test_reject_cross_split_lineage(corpus):
    source, manifest, output, _, rows = corpus
    rows[-1]["audio_sha256"] = rows[0]["audio_sha256"]
    manifest.write_text(json.dumps({"manifest_version": "idmt-phase2-v1", "recordings": rows}),
                        encoding="utf-8")
    with pytest.raises(ValueError, match="audio hash crosses splits"):
        stage(source, manifest, output)
    assert not output.exists()
