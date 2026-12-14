"""Keep the displayed session independent of edits to the race selectors."""

import streamlit as st


def load_requested_race(year: int, race_name: str, round_number: int) -> None:
    st.session_state.update(year=year, race=race_name, round_number=round_number)
