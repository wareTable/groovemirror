"""CLI boundary tests with synthetic data and scoring contract doubles."""

import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest
from yaml import YAMLError

from groovemirror_ml.rhythm_cli import main


@pytest.fixture
def cli(tmp_path, monkeypatch):
    paths = {name: tmp_path / f"{name}.json" for name in (
        "pattern", "predictions", "config", "output"
    )}
    for name in ("pattern", "predictions", "config"):
        paths[name].write_text(json.dumps({name: True}), encoding="utf-8")
    patterns = ModuleType("groovemirror_ml.rhythm_patterns")
    scoring = ModuleType("groovemirror_ml.rhythm_scoring")

    def load(path):
        assert isinstance(path, Path)
        return json.loads(path.read_text(encoding="utf-8"))

    def score(pattern, prediction, *, config, recording_offset_seconds):
        assert pattern == {"pattern": True}
        assert prediction == {"predictions": True}
        assert config == {"config": True}
        return {"offset": recording_offset_seconds, "nested": {"z": 0, "a": None}}

    patterns.load_pattern = load
    scoring.load_scoring_config = load
    scoring.score_rhythm = score
    for module in (patterns, scoring):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def run(*extra, **replacements):
        argv = [arg for name, path in (paths | replacements).items()
                for arg in (f"--{name}", str(path))]
        return main(argv + list(extra))

    return run, paths, scoring


def test_module_help():
    result = subprocess.run(
        [sys.executable, "-m", "groovemirror_ml.rhythm_cli", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--recording-offset-seconds" in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize("offset", [None, "-0.125"])
def test_passes_inputs_and_writes_deterministic_json(cli, offset):
    run, paths, _ = cli
    args = () if offset is None else ("--recording-offset-seconds", offset)
    assert run(*args) == 0
    second = paths["output"].with_name("second.json")
    assert run(*args, output=second) == 0
    content = paths["output"].read_bytes()
    assert content == second.read_bytes()
    assert content.endswith(b"\n") and b"\r" not in content
    assert json.loads(content) == {"nested": {"a": None, "z": 0}, "offset": float(offset or 0)}


@pytest.mark.parametrize("name", ["pattern", "predictions", "config", "output"])
def test_existing_paths_are_preserved(cli, capsys, name):
    run, paths, _ = cli
    target = paths[name]
    if name == "output":
        target.write_bytes(b"keep this report")
    before = target.read_bytes()
    assert run(output=target) != 0
    assert "already exists" in capsys.readouterr().err
    assert target.read_bytes() == before


def test_hard_link_alias_is_preserved(cli, capsys):
    run, paths, _ = cli
    paths["output"].hardlink_to(paths["predictions"])
    before = paths["predictions"].read_bytes()
    assert run() != 0
    assert "already exists" in capsys.readouterr().err
    assert paths["predictions"].read_bytes() == before


@pytest.mark.parametrize("content", ["{", "[]", '{"x": NaN}', '{"x": Infinity}'])
def test_bad_predictions_leave_no_output(cli, capsys, content):
    run, paths, _ = cli
    paths["predictions"].write_text(content, encoding="utf-8")
    assert run() != 0
    assert "error: predictions" in capsys.readouterr().err
    assert not paths["output"].exists()


@pytest.mark.parametrize("offset", ["nan", "inf", "not-a-number"])
def test_invalid_offset_is_usage_error(cli, capsys, offset):
    run, paths, _ = cli
    with pytest.raises(SystemExit) as exc:
        run("--recording-offset-seconds", offset)
    assert exc.value.code == 2
    assert "finite number of seconds" in capsys.readouterr().err
    assert not paths["output"].exists()


def test_invalid_config_error_names_input(cli, capsys):
    run, paths, scoring = cli

    def bad_config(path):
        raise YAMLError("bad YAML")

    scoring.load_scoring_config = bad_config
    assert run() != 0
    assert f"config {paths['config']}: bad YAML" in capsys.readouterr().err
    assert not paths["output"].exists()


def test_nonfinite_report_leaves_no_output(cli, capsys):
    run, paths, scoring = cli
    scoring.score_rhythm = lambda *args, **kwargs: {"bad": float("nan")}
    assert run() != 0
    assert "error: output" in capsys.readouterr().err
    assert not paths["output"].exists()


def test_file_created_during_scoring_is_not_overwritten(cli, capsys):
    run, paths, scoring = cli

    def create_competing_report(*args, **kwargs):
        paths["output"].write_bytes(b"other report")
        return {"scored": True}

    scoring.score_rhythm = create_competing_report
    assert run() != 0
    assert "error: output" in capsys.readouterr().err
    assert paths["output"].read_bytes() == b"other report"
