"""Feature contributions with compact axis labels and full values on hover."""

import pandas as pd
import plotly.graph_objects as go

from ui.charts.styling import FAST, SLOW, chart_header, plot


def render_shap_chart(shap_df_plot: pd.DataFrame, sim_lap: int) -> None:
    chart_header(
        f"Pace factors · Lap {sim_lap}", "SHAP contribution to predicted lap time in seconds",
        [("Faster", FAST), ("Slower", SLOW)], icon="bar_chart",
    )
    values = shap_df_plot["SHAP Value"]
    names = shap_df_plot["Label"].str.split(" = ").str[0]
    fig = go.Figure(go.Bar(
        y=names, x=values, orientation="h",
        marker_color=[SLOW if v > 0 else FAST for v in values],
        customdata=shap_df_plot["Label"],
        hovertemplate="%{customdata}<br>Impact %{x:+.4f} s<extra></extra>",
    ))
    fig.update_layout(height=max(250, 30 * len(values) + 60), bargap=0.36)
    fig.update_yaxes(dtick=1, showgrid=False, ticksuffix="  ")
    fig.update_xaxes(nticks=4, showgrid=True, title="Impact (s)")
    plot(fig)
