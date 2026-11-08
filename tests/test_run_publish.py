"""Failures while publishing a staged run must not leave a mixed output bundle."""
from pathlib import Path

import pytest

from gridsight.run import publish_outputs


def _bundle(root):
    stage, out = root / "stage", root / "outputs"
    stage.mkdir()
    out.mkdir()
    for name in ("forecast.csv", "schedule.csv", "run_meta.json"):
        (stage / name).write_text(f"new {name}")
        (out / name).write_text(f"previous {name}")
    (stage / "ops_sessions.csv").write_text("new sessions")
    (out / "grid_check_result.csv").write_text("previous grid check")
    (out / "human_actions.json").write_text("human audit history")
    (out / "model_a").mkdir()
    (out / "model_a" / "weights.txt").write_text("trained model")
    return stage, out


def _files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("failure", ["replace_output", "remove_obsolete", "replace_metadata"])
def test_publication_failure_restores_previous_outputs_and_unrelated_files(tmp_path, monkeypatch, failure):
    stage, out = _bundle(tmp_path)
    before = _files(out)
    original_replace, original_unlink = Path.replace, Path.unlink
    failed = False

    def replace(path, target):
        nonlocal failed
        fail_on = "schedule.csv" if failure == "replace_output" else "run_meta.json"
        if failure != "remove_obsolete" and path == stage / fail_on:
            failed = True
            raise OSError("publication failed")
        return original_replace(path, target)

    def unlink(path, *args, **kwargs):
        nonlocal failed
        if failure == "remove_obsolete" and path == out / "grid_check_result.csv" and not failed:
            failed = True
            raise OSError("publication failed")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError, match="publication failed"):
        publish_outputs(stage, out)
    assert failed
    assert _files(out) == before
    assert not list(tmp_path.glob(".outputs-rollback-*"))


def test_successful_publication_replaces_bundle_and_retains_model_and_audit(tmp_path):
    stage, out = _bundle(tmp_path)
    publish_outputs(stage, out)
    assert (out / "forecast.csv").read_text() == "new forecast.csv"
    assert (out / "schedule.csv").read_text() == "new schedule.csv"
    assert (out / "run_meta.json").read_text() == "new run_meta.json"
    assert (out / "ops_sessions.csv").read_text() == "new sessions"
    assert not (out / "grid_check_result.csv").exists()
    assert (out / "human_actions.json").read_text() == "human audit history"
    assert (out / "model_a" / "weights.txt").read_text() == "trained model"
    assert not list(tmp_path.glob(".outputs-rollback-*"))
