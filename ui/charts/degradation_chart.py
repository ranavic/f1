"""Raw pace by stint. Time decreases upwards, as in a timing chart."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.charts.styling import chart_header, plot, race_axis

SYMBOLS = {"SOFT": "circle", "MEDIUM": "diamond", "HARD": "square",
           "INTERMEDIATE": "triangle-up", "WET": "cross"}


def render_degradation_chart(
    df_ab: pd.DataFrame, driver_a: str, driver_b: str, driver_color_map: dict[str, str]
) -> None:
    if df_ab.empty:
        st.warning("No clean laps for this pairing.")
        return
    chart_header(
        "Tyre degradation", "Lap time in seconds · Faster laps appear higher",
        [(d, driver_color_map[d]) for d in (driver_a, driver_b)], icon="tire_repair",
    )
    fig = go.Figure()
    for driver in (driver_a, driver_b):
        laps = df_ab[df_ab.Driver == driver].sort_values("LapNumber")
        for _, stint in laps.groupby("Stint"):
            compound = str(stint.Compound.iloc[0]).upper()
            color = driver_color_map[driver]
            fig.add_scatter(
                x=stint.LapNumber, y=stint.LapTime_s, name=driver,
                mode="lines+markers", line=dict(color=color, width=1.7),
                marker=dict(symbol=SYMBOLS.get(compound, "circle"), size=7,
                            color=color, line=dict(width=1, color="#14171e")),
                customdata=stint.tyre_age,
                hovertemplate=(f"<b>{driver}</b> · Lap %{{x}}<br>%{{y:.3f}} s"
                               f"<br>{compound.title()} · %{{customdata}} laps old<extra></extra>"),
            )
    fig.update_layout(showlegend=False)
    race_axis(fig, int(df_ab.LapNumber.max()))
    fig.update_yaxes(autorange="reversed", nticks=6, ticksuffix=" s")
    plot(fig)
    tyres = {"SOFT": "● Soft", "MEDIUM": "◆ Medium", "HARD": "■ Hard",
             "INTERMEDIATE": "▲ Intermediate", "WET": "✚ Wet"}
    st.caption("　".join(label for key, label in tyres.items() if key in df_ab.Compound.values))
