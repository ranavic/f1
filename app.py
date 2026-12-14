"""
app.py — F1 Strategy Engineer Web Application
=============================================
Main application entrypoint. Coordinates the telemetry data pipeline,
probabilistic XGBoost quantile model, Monte Carlo strategy simulation,
and modular presentation components.
"""

import streamlit as st
import pandas as pd

# Core domain modules
from pipeline import load_race_session, process_telemetry_pipeline
from pipeline.ingestion import RaceTelemetryUnavailable
from pipeline.race_snapshots import SNAPSHOTS, archived_races, available_seasons
from engine import run_mc_simulation, COMPOUND_MAP
from ml import load_global_model
from ml.explainability import compute_shap_explanation
from ml.trainer import estimate_causal_race_eb

# UI components & styling
from ui.styles import inject_custom_css
from ui.components import (
    render_homepage_hero,
    render_matchup_preview,
    render_race_setup,
    render_strategy_table,
)
from ui.charts import (
    render_degradation_chart,
    render_gap_chart,
    render_advantage_chart,
    render_shap_chart,
)

# Application Configuration
st.set_page_config(page_title="F1 Strategy Engineer", layout="wide", page_icon=":racing_car:")


# --- CACHED DATA & MODEL LOADERS ---
@st.cache_data(show_spinner=False)
def get_schedule(year: int) -> list[str]:
    """Fetch calendar schedule for the chosen season."""
    races = archived_races(year)
    if not races:
        raise ValueError("Empty race calendar")
    return races


def available_races(year: int) -> list[str]:
    try:
        return get_schedule(year)
    except Exception:
        return []


@st.cache_resource(show_spinner=False)
def load_race_data(year: int, race_name: str):
    """Load and cache the raw FastF1 race session."""
    return load_race_session(year, race_name, archive_only=True)


@st.cache_resource(show_spinner=False)
def get_model():
    """Load and memoize the pre-trained Global XGBoost model."""
    return load_global_model()


@st.cache_data(show_spinner=False)
def process_pipeline(year: int, race: str, _session):
    """Execute cleaning, weather merging, feature engineering, and baseline preparation."""
    return process_telemetry_pipeline(_session)


# --- STRATEGY DASHBOARD VIEW ---
def render_strategy_dashboard():
    year, race = st.session_state.year, st.session_state.race
    with st.spinner(f"Loading {year} {race} telemetry…"):
        try:
            session = load_race_data(year, race)
            backend_payload, error_msg = process_pipeline(year, race, session)
        except RaceTelemetryUnavailable as exc:
            st.warning(str(exc))
            return
        except Exception as exc:
            st.error("Archived telemetry is unavailable for this race.")
            with st.expander("Session details"):
                st.text(str(exc))
            return

    if error_msg:
        st.warning(error_msg)
        return

    ml_data = backend_payload["ml_data"]
    pit_loss = backend_payload["pit_loss"]
    driver_a, driver_b, driver_color_map = render_matchup_preview(ml_data)
    df_ab = ml_data[ml_data["Driver"].isin([driver_a, driver_b])]
    pace, gap = st.columns(2)
    with pace, st.container(border=True):
        render_degradation_chart(df_ab, driver_a, driver_b, driver_color_map)
    with gap, st.container(border=True):
        gap_df = render_gap_chart(df_ab, driver_a, driver_b, driver_color_map)

    model, features, _ = get_model()
    if model is None:
        st.warning("Run `python train_global_model.py` to enable strategy simulations.")
        return

    # Simulation Controls
    st.subheader(f"Strategy simulator · {driver_a}")
    valid_laps = sorted(df_ab.loc[df_ab.Driver == driver_a, "LapNumber"].astype(int).unique().tolist())
    max_lap = valid_laps[-1]
    default_idx = min(range(len(valid_laps)), key=lambda i: abs(valid_laps[i] - (valid_laps[0] + 15)))
    with st.container(border=True):
        lap_col, count_col, loss_col, horizon_col = st.columns(4)
        sim_lap = lap_col.selectbox("Start lap", valid_laps, index=default_idx)
        n_rollouts = count_col.selectbox("Monte Carlo runs", [200, 500, 1000], index=1)
        loss_col.metric("Pit loss", f"{pit_loss:.2f} s")
        horizon = min(15, max_lap - sim_lap + 1)
        horizon_col.metric("Forecast", "1 lap" if horizon == 1 else f"{horizon} laps")
    if horizon < 3:
        st.info("Choose an earlier lap to leave at least three laps for a pit strategy.")
        return

    driver_state_df = ml_data[(ml_data["Driver"] == driver_a) & (ml_data["LapNumber"] == sim_lap)]
    if driver_state_df.empty:
        st.warning(f"No valid racing data for {driver_a} on Lap {sim_lap}. Try another lap.")
        return

    # Extract gap for competitor reaction modeling
    gap_at_sim = gap_df[gap_df["LapNumber"] == sim_lap]["Gap_Seconds"] if not gap_df.empty else pd.Series()
    rival_gap_s = float(gap_at_sim.iloc[0]) if not gap_at_sim.empty else None

    current_state = {
        "tyre_age":         driver_state_df.iloc[0]["tyre_age"],
        "compound_encoded": driver_state_df.iloc[0]["compound_encoded"],
        "baseline_pace":    driver_state_df.iloc[0]["baseline_pace"],
        "Track":            st.session_state["race"],
        "Driver":           driver_a,
    }
    track_env = ml_data[["LapNumber", "track_evolution", "TrackTemp"]].drop_duplicates("LapNumber")
    past_laps = ml_data[ml_data["LapNumber"] <= sim_lap]
    race_alpha, race_bias = estimate_causal_race_eb(past_laps, model, features)

    def_state_df = ml_data[(ml_data["Driver"] == driver_b) & (ml_data["LapNumber"] <= sim_lap)].sort_values("LapNumber")
    defender_state = None
    if not def_state_df.empty and driver_b != driver_a:
        d_last = def_state_df.iloc[-1]
        defender_state = {
            "tyre_age":         float(d_last["tyre_age"]),
            "compound_encoded": int(d_last["compound_encoded"]),
            "baseline_pace":    float(d_last["baseline_pace"]),
            "Track":            st.session_state["race"],
            "Driver":           driver_b,
        }

    # Compare feasible pit strategies with staying out.
    with st.spinner(f"Running {n_rollouts:,} Monte Carlo rollouts for {driver_a}…"):
        mc_results = run_mc_simulation(
            model=model,
            current_lap=sim_lap,
            current_state=current_state,
            track_env=track_env,
            pit_loss_delta=pit_loss,
            race_name=st.session_state["race"],
            n_rollouts=n_rollouts,
            feature_cols=features,
            rival_gap_s=rival_gap_s,
            total_laps=max_lap,
            race_alpha=race_alpha,
            race_bias=race_bias,
            defender_state=defender_state,
        )

    # Strategy Table
    render_strategy_table(mc_results, st.session_state["race"], n_rollouts)

    immediate = {row["compound_encoded"]: row for row in mc_results if row["pit_offset"] == 0}
    available = [c for c in ("HARD", "MEDIUM", "SOFT") if COMPOUND_MAP[c] in immediate]
    if available:
        with st.container(border=True):
            next_compound = st.selectbox("Pit this lap onto", available, format_func=str.title, width=210)
            chart_strat = immediate[COMPOUND_MAP[next_compound]]
            render_advantage_chart(chart_strat, mc_results[0], sim_lap, next_compound)

    # Chart 4: SHAP Explainability
    with st.spinner("Computing SHAP feature importance..."):
        shap_plot_df = compute_shap_explanation(model, features, current_state, track_env, sim_lap)
    with st.container(border=True):
        render_shap_chart(shap_plot_df, sim_lap)


# --- MAIN APPLICATION ORCHESTRATION ---
inject_custom_css()
render_race_setup(available_races, available_seasons(True))
render_homepage_hero(st.session_state.year, st.session_state.race, st.session_state.round_number)

strategy, review = st.tabs(
    [":material/monitoring: Strategy dashboard", ":material/history: Race review & what-if"],
    key="workspace", on_change="rerun",
)
# Streamlit clears inactive widget state when switching between lazy tabs.
for key in ("driver_a", "driver_b", "review_driver", "review_rival_mode"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

if strategy.open:
    with strategy:
        render_strategy_dashboard()
if review.open:
    from ui.pages.race_review import render_race_review

    with review:
        render_race_review(st.session_state.year, st.session_state.race)
