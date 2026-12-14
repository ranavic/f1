"""Race controls shared by strategy and post-race review."""

from typing import Callable

import streamlit as st

from ui.state import load_requested_race


def render_race_setup(schedule_loader: Callable[[int], list[str]], seasons: list[int]) -> None:
    with st.container(key="race-controls", horizontal=True, vertical_alignment="center"):
        st.html('<div class="brand"><i aria-hidden="true"></i>F1 Strategy Engineer</div>')
        season = st.selectbox(
            "Season", seasons, index=seasons.index(2024) if 2024 in seasons else 0, label_visibility="collapsed",
            key="season", width=106,
        )
        with st.spinner("Loading calendar…"):
            races = schedule_loader(season)
        race = st.selectbox(
            "Grand Prix", races, key="grand-prix", label_visibility="collapsed",
            width=278, placeholder="No calendar available",
        )
        load = st.button(
            "Load race", type="primary", icon=":material/arrow_forward:",
            icon_position="right", disabled=not race,
        )

    if not races:
        st.warning(f"FastF1 couldn't load the {season} calendar. Check your connection or choose another season.")
        if st.button("Retry calendar"):
            st.rerun()
    elif load or "race" not in st.session_state:
        load_requested_race(season, race, races.index(race) + 1)
    if "race" not in st.session_state:
        st.stop()
