"""Load compact, historical race snapshots for the hosted dashboard."""

import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "assets" / "race-snapshots"
SNAPSHOTS = {
    (entry["season"], entry["race"]): entry["file"]
    for entry in json.loads((SNAPSHOT_DIR / "index.json").read_text(encoding="utf-8"))
}


@dataclass
class RaceSnapshot:
    laps: pd.DataFrame
    track_status: pd.DataFrame
    weather_data: pd.DataFrame


def snapshot_only() -> bool:
    return not (os.getenv("F1_USERNAME") and os.getenv("F1_PASSWORD"))


def available_seasons(archive_only: bool) -> list[int]:
    if archive_only:
        return sorted({season for season, _ in SNAPSHOTS}, reverse=True)
    return list(range(2025, 2017, -1))


def archived_races(year: int) -> list[str]:
    return [race for season, race in SNAPSHOTS if season == year]


def load_snapshot(season: int, race: str) -> RaceSnapshot | None:
    filename = SNAPSHOTS.get((season, race))
    if filename is None:
        return None
    with gzip.open(SNAPSHOT_DIR / filename, "rt", encoding="utf-8") as source:
        data = json.load(source)
    laps = pd.DataFrame(data["laps"])
    for column in ("Time", "LapTime", "PitInTime", "PitOutTime"):
        laps[column] = pd.to_timedelta(laps[column], unit="s")
    weather = pd.DataFrame(data["weather"])
    weather["Time"] = pd.to_timedelta(weather["Time"], unit="s")
    return RaceSnapshot(laps, pd.DataFrame(data["track_status"]), weather)
