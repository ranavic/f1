"""Median driving pace comparison and net simulation outcome."""

from itertools import accumulate

import plotly.graph_objects as go
import streamlit as st

from ui.charts.styling import FAST, GOLD, SLOW, chart_header, plot


def render_advantage_chart(chart_strat: dict, stay_out_row: dict, sim_lap: int, compound_name: str) -> None:
    # Median driving times exclude pit transit, warm-up penalties and rival reactions.
    gain = list(accumulate(a - b for a, b in zip(
        stay_out_row["p50_lap_times"], chart_strat["p50_lap_times"]
    )))
    laps = list(range(sim_lap, sim_lap + len(gain)))
    crossover = chart_strat.get("crossover_lap")
    keys = [(f"Pace crossover · Lap {crossover}", GOLD)] if crossover else []
    chart_header(
        f"{compound_name.title()} vs staying out",
        "Cumulative median pace difference before pit costs and rival reactions. Positive means faster.",
        keys,
    )
    fig = go.Figure(go.Scatter(
        x=laps, y=gain, mode="lines+markers", line=dict(color="#7ab4ff", width=2.5),
        marker=dict(size=8, color=[FAST if v >= 0 else SLOW for v in gain]),
        hovertemplate="Lap %{x}<br>Pace advantage %{y:+.3f} s<extra></extra>",
    ))
    if crossover:
        fig.add_vline(x=crossover, line_dash="dot", line_color=GOLD)
    fig.update_xaxes(title="Race lap", tick0=sim_lap, dtick=max(1, len(laps) // 5),
                     range=[laps[0] - .4, laps[-1] + .4])
    fig.update_yaxes(ticksuffix=" s")
    plot(fig)
    verdict = "Window open" if chart_strat["window_open"] else "Window closed"
    st.caption(
        f"{verdict} · {chart_strat['p_net_gain']:.0%} chance of net gain after costs · "
        f"Expected gain {chart_strat['expected_gain_s']:+.2f} s "
        f"(90% range {chart_strat['gain_ci_low']:+.1f} to {chart_strat['gain_ci_high']:+.1f} s)"
    )
