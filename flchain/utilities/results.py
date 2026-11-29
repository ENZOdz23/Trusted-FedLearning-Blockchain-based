"""Writes one CSV row per round to results/<run name>.csv."""

import csv
import time
from pathlib import Path


class ResultsWriter:

    def __init__(self, results_dir: str, task_hash: str, name: str | None = None):
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        name = name or f"run_{time.strftime('%Y%m%d-%H%M%S')}_{task_hash[:8]}"
        self.path = Path(results_dir) / f"{name}.csv"
        self._fields = None

    def write(self, result, **extra) -> None:
        counts = {}
        for outcome in result.outcomes.values():
            counts[outcome.lower()] = counts.get(outcome.lower(), 0) + 1
        row = {"round": result.round, "global_hash": result.global_hash,
               "accepted": counts.get("accepted", 0), "excluded": counts.get("excluded", 0),
               "violation": counts.get("violation", 0), "absent": counts.get("absent", 0),
               "discarded": int(result.discarded), **result.metrics, **extra}
        new_file = self._fields is None
        if new_file:
            self._fields = list(row)
        with self.path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
