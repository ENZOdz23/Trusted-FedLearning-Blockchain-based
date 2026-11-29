"""Measures elapsed time, e.g. per round (used for the overhead measurements)."""

import time


class Timer:
    """with Timer() as t: ... ; then t.seconds"""

    def __enter__(self):
        self._start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False
