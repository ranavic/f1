"""Responsive Plotly defaults and headings outside the plot area."""

from html import escape

import plotly.graph_objects as go
import streamlit as st

FAST = "#40dca3"
SLOW = "#ff6976"
GOLD = "#ffc557"
BLUE = "#67acff"
MUTED = "#96a6bb"

DARK_CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Source Sans, Segoe UI, sans-serif", color="#e6ebf3", size=13),
    margin=dict(l=8, r=14, t=28, b=6),
    hoverlabel=dict(bgcolor="#202632", font_color="#fafbff", bordercolor="#535d6e"),
    legend=dict(orientation="h", yanchor="top", y=-0.24, x=0, font_size=12),
)


def chart_header(title: str, description: str = "", keys=(), icon: str = "monitoring") -> None:
    """Allow long headings and colour keys to wrap independently of the axes."""
    items = "".join(
        f'<span style="--key:{escape(color)}">{escape(text)}</span>' for text, color in keys
    )
    st.html(f"""
        <div class="chart-head">
            <h3><i class="race-icon" aria-hidden="true">{escape(icon)}</i>{escape(title)}</h3>
            <div class="chart-keys">{items}</div>
        </div>
        <div class="chart-desc">{escape(description)}</div>
    """)


def style_chart(fig: go.Figure, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_dark", **DARK_CHART_LAYOUT)
    if title:
        fig.update_layout(title=dict(text=title, automargin=True, font_size=16))
    if fig.layout.height is None:
        fig.update_layout(height=290)
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(
            automargin=True, tickfont=dict(color="#b6becc", size=12),
            title_font=dict(color="#b6becc", size=13), title_standoff=10,
            gridcolor="rgba(180,196,220,0.12)", zerolinecolor="#626c7b",
            ticks="", ticklabelstandoff=5, showline=False,
        )
    fig.update_xaxes(showgrid=False)
    return fig


def plot(fig: go.Figure) -> None:
    st.plotly_chart(
        style_chart(fig), theme=None, width="stretch",
        config={"displaylogo": False, "scrollZoom": False, "responsive": True},
    )


def race_axis(fig: go.Figure, last_lap: int) -> None:
    """Align telemetry panels on the same integer lap scale, including short races."""
    fig.update_xaxes(
        title="Race lap", range=[0, last_lap + 1],
        tick0=0, dtick=next(step for step in (1, 2, 5, 10, 15, last_lap) if step * 6 >= last_lap),
    )
