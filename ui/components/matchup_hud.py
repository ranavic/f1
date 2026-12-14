"""Driver selectors with team colours, portraits and best clean lap times."""

from html import escape
from math import dist

import pandas as pd
import streamlit as st

from ui.assets import image_data_uri
from ui.metadata import PROJECT_ROOT, driver_profile, get_team


def race_team(code: str, laps: pd.DataFrame) -> tuple[str, str]:
    """Prefer the driver's constructor for this event over the static roster."""
    profile_team = driver_profile(code)["team"]
    names = laps["Team"].dropna() if "Team" in laps else []
    name = str(names.iloc[0]) if len(names) else profile_team["name"]
    team = get_team(name) or profile_team
    return name, team["accentColor"]


def comparison_colors(first: str, second: str, laps: pd.DataFrame | None = None) -> dict[str, str]:
    """Lift dark team colours and distinguish close hues, including teammates."""
    def accent(driver):
        if laps is None:
            color = driver_profile(driver)["team"]["accentColor"]
        else:
            _, color = race_team(driver, laps[laps.Driver == driver])
        return {
            "#3671C6": "#629bff", "#E80020": "#ff5868", "#E10600": "#ff6672",
            "#229971": "#41d69b", "#FF8000": "#ffa24a",
        }.get(color, color)

    def rgb(color):
        return bytes.fromhex(color[1:])

    a, b = accent(first), accent(second)
    if dist(rgb(a), rgb(b)) < 110:
        b = "#ffc557" if dist(rgb(a), rgb("#ffc557")) > 130 else "#62ccff"
    return {first: a, second: b}


def lap_time(seconds: float) -> str:
    minutes, ms = divmod(round(seconds * 1000), 60000)
    return f"{minutes}:{ms / 1000:06.3f}"


def _driver_card(code: str, key: str, label: str, drivers: list[str],
                 color: str, laps: pd.DataFrame) -> None:
    profile = driver_profile(code)
    driver = profile["driver"]
    path = profile["driverPhotoPath"]
    photo = image_data_uri(path.relative_to(PROJECT_ROOT).as_posix()) if path else None
    avatar = f'<img src="{photo}" alt="{escape(code)}">' if photo else escape(code)
    best = lap_time(laps["LapTime_s"].min())
    team, _ = race_team(code, laps)
    race_number = laps.iloc[0].get("DriverNumber", driver.get("number"))
    number = f"#{race_number}" if pd.notna(race_number) else code
    with st.container(key=key + "-panel", horizontal=True, vertical_alignment="center"):
        st.html(f'<div class="portrait" style="--driver:{color}">{avatar}</div>')
        with st.container(key=key + "-info"):
            st.selectbox(
                label, drivers, key=key, label_visibility="collapsed",
                format_func=lambda d: driver_profile(d)["driver"]["name"],
            )
            st.html(f'<div class="driver-meta"><b>{escape(number)}</b> {escape(team)}</div>')
        st.html(f'<div class="best"><span>Best lap</span><strong>{best}</strong></div>')


def render_matchup_preview(ml_data: pd.DataFrame) -> tuple[str, str, dict[str, str]]:
    drivers = sorted(ml_data["Driver"].unique().tolist())
    if len(drivers) < 2:
        st.warning("Two drivers with clean laps are needed for a comparison.")
        st.stop()
    state = st.session_state
    if state.get("driver_a") not in drivers:
        state.driver_a = "VER" if "VER" in drivers else drivers[0]
    rivals = [d for d in drivers if d != state.driver_a]
    if state.get("driver_b") not in rivals:
        state.driver_b = "SAI" if "SAI" in rivals else rivals[0]
    first, second = state.driver_a, state.driver_b
    colors = comparison_colors(first, second, ml_data)
    st.html(f"""<style>.st-key-driver_a-panel{{--driver:{colors[first]}}}
        .st-key-driver_b-panel{{--driver:{colors[second]}}}</style>""")
    left, right = st.columns(2)
    with left:
        _driver_card(first, "driver_a", "Strategy driver", drivers, colors[first],
                     ml_data[ml_data.Driver == first])
    with right:
        _driver_card(second, "driver_b", "Rival driver", rivals, colors[second],
                     ml_data[ml_data.Driver == second])
    return first, second, colors
