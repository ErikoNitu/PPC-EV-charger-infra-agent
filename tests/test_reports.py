"""GRI-38: reports/ is rebuilt from generated outputs; missing inputs are listed, never invented."""
from __future__ import annotations

from gridsight import reports


def test_partial_setup_lists_missing_inputs(tmp_path):
    written = reports.build(tmp_path / "outputs", tmp_path / "reports", tmp_path / "processed")
    assert written == ["operations.md"]                       # recomputed from the synthetic ops case
    index = (tmp_path / "reports" / "README.md").read_text()
    assert "Not built this time" in index and "make train" in index and "make run" in index
    assert "LP" in (tmp_path / "reports" / "operations.md").read_text()


def test_pipeline_outputs_are_collected(tmp_path):
    from gridsight.run import run

    out = tmp_path / "outputs"
    run("bucharest", "2025-06-12", out)
    written = reports.build(out, tmp_path / "reports", tmp_path / "processed")
    assert {"investment.md", "pipeline_run.md", "operations.md"} <= set(written)
    assert "ILP portfolio vs greedy" in (tmp_path / "reports" / "investment.md").read_text()
