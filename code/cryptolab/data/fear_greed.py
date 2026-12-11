"""Fetch the Crypto Fear & Greed Index from api.alternative.me.

Stored raw and unlagged -- one row per UTC calendar date, the value published
for that date. The one-day lag that keeps this look-ahead-safe is applied at
join time in cryptolab/features.py, not here, so this archive stays an honest
record of what alternative.me actually published for each date.
"""
from __future__ import annotations

import pandas as pd
import requests

URL = "https://api.alternative.me/fng/?limit=0"


def fetch_fear_greed() -> pd.DataFrame:
    r = requests.get(URL, timeout=30)
    r.raise_for_status()
    payload = r.json()
    data = payload["data"]
    rows = []
    for d in data:
        rows.append(
            {
                "date": pd.to_datetime(int(d["timestamp"]), unit="s", utc=True).normalize(),
                "value": int(d["value"]),
                "classification": d["value_classification"],
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    return df
