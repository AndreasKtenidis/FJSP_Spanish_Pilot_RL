# utils/logging_utils.py

from __future__ import annotations
from typing import Optional
from datetime import datetime, timedelta

def fmt_ts(t0: datetime, minutes: float) -> str:
    """Converts 'minutes since t0' to 'YYYY-mm-dd HH:MM'."""
    try:
        return (t0 + timedelta(minutes=float(minutes))).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return f"{minutes:.1f}m"

class Verbose:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
    def print(self, *args, **kwargs):
        if self.enabled:
            print(*args, **kwargs)
