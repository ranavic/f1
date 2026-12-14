"""
pipeline/ingestion.py — Telemetry Ingestion, Sanitization & Cache Management
============================================================================
Handles FastF1 session retrieval, disk caching, red-flag session validation,
in/out-lap and non-green flag lap stripping, and asynchronous weather integration.
"""

from __future__ import annotations
import os
from typing import Any
import fastf1
import pandas as pd
from fastf1.exceptions import DataNotLoadedError
from requests.exceptions import RequestException

from pipeline.features import apply_feature_engineering
from pipeline.baseline import prepare_ml_data
from pipeline.race_snapshots import archived_races, load_snapshot, snapshot_only
from engine.pit_loss import calculate_pit_loss

CACHE_DIR = "f1_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)


class RaceTelemetryUnavailable(RuntimeError):
    """FastF1 did not provide the data required for strategy analysis."""


def timing_archive_error(session) -> str | None:
    """Check the official response when FastF1 reports missing session data."""
    try:
        response = fastf1.Cache.requests_get(
            f"https://livetiming.formula1.com{session.api_path}TrackStatus.jsonStream",
            timeout=10,
        )
    except RequestException:
        return "The hosted app could not reach Formula 1’s timing archive."

    status = response.status_code
    if status in (401, 403):
        return (
            f"Formula 1 denied access to the timing archive (HTTP {status}). "
            "Verify that the account in Streamlit Secrets has an active F1 TV Access, Pro, or Premium subscription."
        )
    if status == 404:
        return "Formula 1’s timing archive has no track status file for this race (HTTP 404)."
    if status != 200:
        return f"Formula 1’s timing archive returned HTTP {status} for track status."
    return None


def require_strategy_telemetry(session) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the required session tables before analysis or caching."""
    def required_table(attribute: str, label: str) -> pd.DataFrame:
        try:
            table = getattr(session, attribute)
        except DataNotLoadedError as exc:
            raise RaceTelemetryUnavailable(f"FastF1 could not load {label} for this race.") from exc
        if table.empty:
            raise RaceTelemetryUnavailable(f"FastF1 returned no {label} for this race.")
        return table

    return (
        required_table("track_status", "track status"),
        required_table("laps", "lap timing"),
        required_table("weather_data", "weather"),
    )


def load_race_session(season: int, race: str, archive_only: bool | None = None):
    """Load a Grand Prix race session with weather telemetry enabled."""
    if archive_only is not False:
        snapshot = load_snapshot(season, race)
        if snapshot is not None:
            return snapshot
    if archive_only or snapshot_only():
        raise RaceTelemetryUnavailable("This race has no bundled telemetry. Select an archived race.")
    session = fastf1.get_session(season, race, 'R')
    session.load(weather=True, messages=False, telemetry=False)
    try:
        require_strategy_telemetry(session)
    except RaceTelemetryUnavailable as exc:
        upstream_error = timing_archive_error(session)
        if upstream_error:
            raise RaceTelemetryUnavailable(upstream_error) from exc
        raise
    return session


def is_red_flag_race(session) -> bool:
    """
    Check if a session experienced red flag stoppages (Status '5').
    Red flag races are excluded to preserve tyre stint continuity.
    """
    statuses = session.track_status['Status'].unique()
    return '5' in statuses


def clean_lap_data(laps: fastf1.core.Laps) -> pd.DataFrame:
    """
    Sanitize raw lap telemetry:
      - Strips in-laps and out-laps (non-null PitInTime / PitOutTime)
      - Filters out non-green flag laps (TrackStatus == '1')
      - Converts LapTime timedelta into float seconds (LapTime_s)
    """
    df = laps.copy()

    # 1. Remove in-laps and out-laps
    df = df[pd.isnull(df['PitInTime']) & pd.isnull(df['PitOutTime'])]

    # 2. Keep strictly green-flag racing laps
    df = df[df['TrackStatus'] == '1']

    # 3. Convert lap times to float seconds
    df = df.copy()
    df['LapTime_s'] = df['LapTime'].dt.total_seconds()
    df = df.dropna(subset=['LapTime_s'])

    return df


def merge_weather_data(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """
    Attach track temperature telemetry to laps using backward nearest-prior join.
    """
    laps_sorted = laps.sort_values('Time')
    weather_sorted = weather.sort_values('Time')
    return pd.merge_asof(laps_sorted, weather_sorted, on='Time', direction='backward')


def fetch_season_schedule(year: int) -> list[str]:
    """Fetch valid Grand Prix race names for a championship calendar year."""
    if snapshot_only():
        return archived_races(year)
    schedule = fastf1.get_event_schedule(year)
    return schedule[schedule["EventFormat"] != "testing"]["EventName"].tolist()


def process_telemetry_pipeline(session) -> tuple[dict[str, Any] | None, str | None]:
    """
    Execute complete backend data preparation pipeline on a loaded FastF1 session:
      1. Red flag validation
      2. Lap cleaning & weather merge
      3. Physical feature engineering
      4. Stint baseline isolation & delta target calculation
      5. Empirical pit loss calculation
    """
    try:
        _, laps, weather = require_strategy_telemetry(session)
    except RaceTelemetryUnavailable as exc:
        return None, str(exc)

    if is_red_flag_race(session):
        return None, "Error: Race contains a Red Flag. Filtered out per PRD constraints to maintain valid degradation curves."

    clean_laps = clean_lap_data(laps)
    if clean_laps.empty:
        return None, "Error: No clean racing laps found in this session."

    final_laps = merge_weather_data(clean_laps, weather)
    engineered_data = apply_feature_engineering(final_laps)
    ml_data = prepare_ml_data(engineered_data)
    pit_loss = calculate_pit_loss(session)

    return {
        "ml_data": ml_data,
        "pit_loss": pit_loss,
    }, None
