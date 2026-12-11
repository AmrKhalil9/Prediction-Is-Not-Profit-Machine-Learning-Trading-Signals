"""Download, checksum-verify and parse Binance spot kline archives.

Only public data.binance.vision endpoints are used (no API key). Every
downloaded archive is verified against its .CHECKSUM file before use.

Binance's archives switched, at some point after 2022, from millisecond-epoch
open/close times to microsecond-epoch. This module detects the unit per file
from the magnitude of the first timestamp rather than assuming one -- mixing
the two silently would corrupt every timestamp downstream.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from datetime import date

import pandas as pd
import requests

BASE_URL = "/".join(["https://data.binance.vision", "data", "spot"])

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]

# A microsecond epoch "now" is ~1.8e15 (16 digits); a millisecond epoch "now" is
# ~1.8e12 (13 digits). Anything at or above this threshold is microseconds.
_MICROSECOND_THRESHOLD = 10**14


class ChecksumError(RuntimeError):
    """Raised when a downloaded archive's sha256 does not match its .CHECKSUM file."""


def _monthly_url(symbol: str, interval: str, year: int, month: int) -> str:
    return f"{BASE_URL}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{year:04d}-{month:02d}.zip"


def _daily_url(symbol: str, interval: str, day: date) -> str:
    return f"{BASE_URL}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{day.isoformat()}.zip"


def _get(url: str, timeout: int = 30) -> bytes | None:
    """GET a URL. Returns None on 404 (archive doesn't exist, e.g. pair not
    listed yet / month not archived yet). Raises on any other HTTP error."""
    r = requests.get(url, timeout=timeout)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def _verify_checksum(zip_bytes: bytes, checksum_text: str, zip_url: str) -> None:
    expected = checksum_text.strip().split()[0].lower()
    actual = hashlib.sha256(zip_bytes).hexdigest()
    if actual != expected:
        raise ChecksumError(f"checksum mismatch for {zip_url}: expected {expected}, got {actual}")


def _detect_ms_divisor(open_time_value: int) -> int:
    return 1000 if open_time_value >= _MICROSECOND_THRESHOLD else 1


def _parse_zip(zip_bytes: bytes) -> pd.DataFrame:
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    name = zf.namelist()[0]
    raw = zf.read(name).decode()
    lines = [l for l in raw.splitlines() if l.strip()]
    if lines and not lines[0].split(",")[0].strip().lstrip("-").isdigit():
        lines = lines[1:]  # defensive: some archives ship a header row
    if not lines:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    df = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=KLINE_COLUMNS)
    divisor = _detect_ms_divisor(int(df["open_time"].iloc[0]))
    if divisor != 1:
        df["open_time"] = df["open_time"] // divisor
        df["close_time"] = df["close_time"] // divisor
    return df


@dataclass
class FetchResult:
    df: pd.DataFrame | None
    url: str
    found: bool


def _fetch_archive(zip_url: str) -> FetchResult:
    zip_bytes = _get(zip_url)
    if zip_bytes is None:
        return FetchResult(None, zip_url, False)
    checksum_bytes = _get(zip_url + ".CHECKSUM")
    if checksum_bytes is None:
        raise ChecksumError(f"archive exists but .CHECKSUM is missing: {zip_url}")
    _verify_checksum(zip_bytes, checksum_bytes.decode(), zip_url)
    return FetchResult(_parse_zip(zip_bytes), zip_url, True)


def fetch_monthly(symbol: str, interval: str, year: int, month: int) -> FetchResult:
    return _fetch_archive(_monthly_url(symbol, interval, year, month))


def fetch_daily(symbol: str, interval: str, day: date) -> FetchResult:
    return _fetch_archive(_daily_url(symbol, interval, day))


def month_range(start_year: int, start_month: int, end_year: int, end_month: int):
    """Yield (year, month) tuples from start to end inclusive."""
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1
