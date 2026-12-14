"""Regression checks for the Streamlit chart and comparison components."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from ui.charts import gap_chart, shap_chart
from ui.charts.styling import FAST, SLOW, race_axis, style_chart
from ui.components.matchup_hud import comparison_colors, lap_time


def test_teammates_get_distinguishable_colors():
    colors = comparison_colors("VER", "PER")
    assert colors["VER"] != colors["PER"]


def test_best_lap_rounds_before_formatting_minutes():
    assert lap_time(119.9999) == "2:00.000"
    assert lap_time(96.236) == "1:36.236"


@pytest.mark.parametrize("last_lap", [3, 15, 57, 78])
def test_lap_ticks_are_sparse_and_integral(last_lap):
    fig = go.Figure()
    race_axis(fig, last_lap)
    style_chart(fig)
    assert fig.layout.xaxis.automargin
    assert fig.layout.yaxis.automargin
    assert last_lap / fig.layout.xaxis.dtick <= 6
    assert fig.layout.xaxis.dtick >= 1


def test_gap_preserves_sign_and_only_uses_common_laps(monkeypatch):
    laps = pd.DataFrame({
        "Driver": ["VER", "VER", "PER", "PER"],
        "LapNumber": [3, 4, 4, 5],
        "Time": pd.to_timedelta([300, 400, 402, 504], unit="s"),
    })
    charts = []
    monkeypatch.setattr(gap_chart, "plot", charts.append)
    monkeypatch.setattr(gap_chart, "chart_header", lambda *args, **kwargs: None)
    monkeypatch.setattr(gap_chart.st, "caption", lambda text: None)
    gaps = gap_chart.render_gap_chart(laps, "VER", "PER", comparison_colors("VER", "PER"))
    assert gaps.LapNumber.tolist() == [4]
    assert gaps.Gap_Seconds.tolist() == [-2.0]
    assert charts[0].layout.xaxis.range == (0, 6)


def test_shap_keeps_precise_values_off_the_axis(monkeypatch):
    charts = []
    monkeypatch.setattr(shap_chart, "plot", charts.append)
    monkeypatch.setattr(shap_chart, "chart_header", lambda *args, **kwargs: None)
    frame = pd.DataFrame({
        "Label": ["Fuel Mass = 72.349872634782", "Compound × Age = 32"],
        "SHAP Value": [-0.01, 0.02],
    })
    shap_chart.render_shap_chart(frame, 18)
    bars = charts[0].data[0]
    assert list(bars.y) == ["Fuel Mass", "Compound × Age"]
    assert list(bars.customdata) == frame.Label.tolist()
    assert list(bars.marker.color) == [FAST, SLOW]

def test_telemetry_takes_priority_over_roster():
    from ui.components.matchup_hud import race_team

    laps = pd.DataFrame({"Team": ["Williams"]})
    assert race_team("SAI", laps)[0] == "Williams"


def test_tree_contributions_exclude_the_bias():
    import xgboost as xgb
    from ml.explainability import compute_shap_explanation

    x = pd.DataFrame({"tyre_age": range(1, 11)})
    model = xgb.XGBRegressor(n_estimators=3, max_depth=2, n_jobs=1)
    model.fit(x, x.tyre_age * 0.1)
    env = pd.DataFrame({"LapNumber": [10], "TrackTemp": [30], "track_evolution": [0.1]})
    result = compute_shap_explanation(model, ["tyre_age"], {"tyre_age": 10}, env, 10)
    expected = model.predict(x.tail(1))[0] - model.predict(x).mean()
    assert result["SHAP Value"].tolist() == pytest.approx([expected], abs=1e-6)
