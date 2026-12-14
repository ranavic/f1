"""Active Grand Prix banner."""

from html import escape

import streamlit as st

from ui.components.event_strip import event_details


def render_homepage_hero(year: int, race: str, round_number: int) -> None:
    st.html(f"""
        <section class="race-hero">
          <div class="race-round"><i aria-hidden="true"></i>{year} season
            <b>/</b> Round {round_number:02d}</div>
          <h1>{escape(race)}</h1>
          <div class="race-meta">{event_details(race)}</div>
        </section>
    """)
