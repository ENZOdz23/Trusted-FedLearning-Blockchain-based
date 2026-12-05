"""Writes one CSV row per round to results/<run name>.csv.

The file is rewritten after every round, so a column that first appears in a
later round (e.g. update norms when round 1 accepted nobody) is not lost, and
the file is complete even if the run stops.
"""

import csv
import time
from pathlib import Path


class ResultsWriter:

    def __init__(self, results_dir: str, task_hash: str, name: str | None = None):
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        name = name or f"run_{time.strftime('%Y%m%d-%H%M%S')}_{task_hash[:8]}"
        self.path = Path(results_dir) / f"{name}.csv"
        self.rows: list[dict] = []

    def write(self, result, **extra) -> None:
        counts = {}
        for outcome in result.outcomes.values():
            counts[outcome.lower()] = counts.get(outcome.lower(), 0) + 1
        self.rows.append({"round": result.round, "global_hash": result.global_hash,
                          "accepted": counts.get("accepted", 0), "excluded": counts.get("excluded", 0),
                          "violation": counts.get("violation", 0), "absent": counts.get("absent", 0),
                          "discarded": int(result.discarded), **result.metrics, **extra})
        fields = list(dict.fromkeys(k for r in self.rows for k in r))
        with self.path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
