"""Compact, wrapping circuit data for the event banner."""

from html import escape

from pipeline.features import CIRCUIT_PHYSICS
from ui.metadata import get_track


def event_details(race: str) -> str:
    track = get_track(race) or {}
    physics = CIRCUIT_PHYSICS.get(race, {})
    laps = track.get("laps") or physics.get("race_laps")
    length = track.get("lengthKm") or physics.get("circuit_length_km")
    items = []
    if track.get("circuit"):
        items.append(("location_on", escape(track["circuit"])))
    if laps:
        items.append(("flag", f"{laps} laps"))
    if length:
        items.append(("route", f"{length:.3f} km"))
    if physics.get("num_corners"):
        items.append(("turn_slight_right", f'{physics["num_corners"]} turns'))
    return "".join(
        f'<span><i class="race-icon" aria-hidden="true">{icon}</i>{text}</span>'
        for icon, text in items
    )
