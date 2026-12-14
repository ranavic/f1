"""Elapsed time differences on laps recorded for both drivers."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.charts.styling import chart_header, plot, race_axis


def render_gap_chart(
    df_ab: pd.DataFrame, driver_a: str, driver_b: str, driver_color_map: dict[str, str]
) -> pd.DataFrame:
    a = df_ab.loc[df_ab.Driver == driver_a, ["LapNumber", "Time"]]
    b = df_ab.loc[df_ab.Driver == driver_b, ["LapNumber", "Time"]]
    gaps = a.merge(b, on="LapNumber", suffixes=("_A", "_B"), sort=True)
    gaps["Gap_Seconds"] = (gaps.Time_A - gaps.Time_B).dt.total_seconds()
    gaps = gaps.dropna(subset=["Gap_Seconds"])
    if gaps.empty:
        st.info("These drivers have no clean laps in common. The simulation will use solo pace.")
        return gaps

    last = gaps.iloc[-1]
    delta = last.Gap_Seconds
    leader = driver_b if delta > 0 else driver_a
    summary = f"{leader} ahead by {abs(delta):.2f} s" if delta else "Level"
    chart_header(
        "Gap evolution", f"Negative means {driver_a} leads · Positive means {driver_b} leads",
        [(summary, driver_color_map[leader])], icon="timeline",
    )
    color = "#42d7ca"
    fig = go.Figure(go.Scatter(
        x=gaps.LapNumber, y=gaps.Gap_Seconds, mode="lines+markers",
        line=dict(color=color, width=2.5), marker=dict(size=5),
        fill="tozeroy", fillcolor="rgba(66,215,202,0.10)",
        hovertemplate=f"Lap %{{x}}<br>{driver_a} − {driver_b}  %{{y:+.3f}} s<extra></extra>",
    ))
    race_axis(fig, int(df_ab.LapNumber.max()))
    fig.update_yaxes(rangemode="tozero", nticks=6, ticksuffix=" s")
    plot(fig)
    st.caption(f"Last shared lap · {int(last.LapNumber)}　 /　 {len(gaps)} shared laps")
    return gaps
