from gridsight.run import run


def test_run_produces_outputs(tmp_path):
    r = run("bucharest", "2025-06-12", tmp_path)
    assert {"report.md", "schedule.csv", "alerts.json", "decision_log.json"} <= set(r["files"])
