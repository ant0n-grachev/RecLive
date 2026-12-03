"""Public, cumulative accuracy totals from the hourly verifier's committed state."""
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from .verification_report import FACILITIES, STATE_FILE, read_state, summarize_scored_hours


@lru_cache(maxsize=2)
def _load_summaries(directory: Path, revision: tuple[int, int, int]):
    # The verifier atomically replaces its state. Cache only the small aggregates.
    state = read_state(directory)
    updated = datetime.fromisoformat(state["lastRunAt"])
    if updated.utcoffset() is None:
        raise ValueError("verification timestamp requires an offset")
    summaries = {}
    for facility_id in FACILITIES:
        horizons = []
        for lead in (1, 24):
            scored = [row for row in state["records"] if row["facilityId"] == facility_id
                      and row["leadHours"] == lead and row["status"] == "scored"]
            horizons.append({"leadHours": lead, **summarize_scored_hours(scored)})
        summaries[facility_id] = {"updatedAt": updated.isoformat(), "horizons": horizons}
    return summaries


def facility_accuracy(directory: Path, facility_id: int):
    try:
        stat = (directory / STATE_FILE).stat()
        return _load_summaries(directory, (stat.st_ino, stat.st_mtime_ns, stat.st_size)).get(facility_id)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
