import json

import equity_portfolio_analysis as epa


def test_selftest():
    """Built-in checks: OLS, portfolio weights, no look-ahead, momentum window, GRS."""
    epa.selftest()


def test_demo_pipeline(tmp_path):
    """The full analysis runs end-to-end on synthetic data and writes its outputs."""
    data = epa.make_synthetic(tmp_path / "demo.xlsx")
    out = tmp_path / "results"
    assert epa.main(["--data", str(data), "--out", str(out)]) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_stocks"] == 50
    for name in ("q2_sml.png", "q4_oos_cumulative.png", "q5_momentum.png"):
        assert (out / "figures" / name).is_file()
