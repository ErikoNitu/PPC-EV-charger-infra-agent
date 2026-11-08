"""`make app` entry point: which outputs get generated, and with which command (no pipeline runs here)."""
import pytest

from app import prepare_outputs as po


def _touch(d, names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_text("x")


@pytest.fixture
def paths(tmp_path):
    out = tmp_path / "outputs"
    marker = tmp_path / "data" / "processed" / "palo_alto" / "site_hourly.parquet"
    meta = out / "model_a" / "model" / "model_meta.json"
    return out, marker, meta


def test_plan_all_outputs_present_is_a_noop(paths):
    out, marker, meta = paths
    _touch(out, po.REQUIRED)
    assert po.plan(out, marker, meta) == "present"


def test_plan_real_data_and_model_runs_real_pipeline(paths):
    out, marker, meta = paths
    _touch(marker.parent, [marker.name])
    _touch(meta.parent, [meta.name])
    assert po.plan(out, marker, meta) == "real"


def test_plan_real_data_without_model_stops(paths):
    out, marker, meta = paths
    _touch(marker.parent, [marker.name])
    assert po.plan(out, marker, meta) == "needs_model"


def test_plan_no_real_data_uses_demo_even_with_model(paths):
    out, marker, meta = paths
    _touch(meta.parent, [meta.name])
    assert po.plan(out, marker, meta) == "demo"


def test_plan_partial_outputs_are_regenerated(paths):
    out, marker, meta = paths
    _touch(out, po.REQUIRED[:-1])                # one file missing
    _touch(meta.parent, [meta.name])
    assert po.plan(out, marker, meta) == "demo"


def test_command_real_is_the_make_run_command():
    cmd = po.command("real")
    assert cmd[1:] == ["-m", "gridsight.run", "--city", "bucharest", "--date", "2025-06-12",
                       "--data-dir", "data/processed"]


def test_command_demo_is_the_synthetic_generator():
    assert po.command("demo")[1:] == ["-m", "app.demo_outputs"]


def _fake_run(calls):
    def run(cmd, check=False):
        calls.append(cmd)

        class Done:
            returncode = 0
        return Done()
    return run


def test_main_stops_without_model_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path / "data" / "processed" / "palo_alto", ["site_hourly.parquet"])
    calls = []
    monkeypatch.setattr(po.subprocess, "run", _fake_run(calls))
    assert po.main() == 1
    assert calls == []
    assert not (tmp_path / "outputs").exists()
    err = capsys.readouterr().err
    assert "make train" in err and "make app" in err and "Nothing was written" in err


def test_main_real_data_with_model_runs_real_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path / "data" / "processed" / "palo_alto", ["site_hourly.parquet"])
    _touch(tmp_path / "outputs" / "model_a" / "model", ["model_meta.json"])
    calls = []
    monkeypatch.setattr(po.subprocess, "run", _fake_run(calls))
    assert po.main() == 0
    assert len(calls) == 1 and "gridsight.run" in calls[0] and "--data-dir" in calls[0]
    assert "app.demo_outputs" not in calls[0]


def test_main_without_real_data_creates_demo_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(po.subprocess, "run", _fake_run(calls))
    assert po.main() == 0
    assert len(calls) == 1 and "app.demo_outputs" in calls[0]
    assert "gridsight.run" not in calls[0]


def test_main_present_outputs_skip_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path / "outputs", po.REQUIRED)
    calls = []
    monkeypatch.setattr(po.subprocess, "run", _fake_run(calls))
    assert po.main() == 0
    assert calls == []


def test_prepare_custom_output_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "custom"
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(out))
    calls = []
    monkeypatch.setattr(po.subprocess, "run", _fake_run(calls))
    assert po.main() == 0
    cmd = calls[0]
    assert cmd[cmd.index("--output-dir") + 1] == str(out)
    assert cmd[cmd.index("--out") + 1] == str(out / "site_assessment.parquet")
    _touch(out, po.REQUIRED)
    assert po.main() == 0 and len(calls) == 1
