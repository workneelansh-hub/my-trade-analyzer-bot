from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume"]
OPTIONAL_COLUMNS = ["adj_close"]


class DataDownloadError(RuntimeError):
    """Raised when market data cannot be downloaded."""


@dataclass(slots=True)
class QualityReport:
    row_count: int
    ticker_count: int
    duplicate_rows: int
    missing_value_cells: int
    start_date: str | None
    end_date: str | None
    tickers: list[str]


@dataclass(slots=True)
class MarketDataBundle:
    frame: pd.DataFrame
    quality_report: QualityReport
    cache_paths: dict[str, Path]


def load_market_frame(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return normalize_market_frame(frame)


def normalize_market_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned.columns = [column.strip().lower() for column in cleaned.columns]
    if "symbol" in cleaned.columns and "ticker" not in cleaned.columns:
        cleaned = cleaned.rename(columns={"symbol": "ticker"})
    if "adj close" in cleaned.columns and "adj_close" not in cleaned.columns:
        cleaned = cleaned.rename(columns={"adj close": "adj_close"})
    if "adjclose" in cleaned.columns and "adj_close" not in cleaned.columns:
        cleaned = cleaned.rename(columns={"adjclose": "adj_close"})
    if "date" not in cleaned.columns:
        raise ValueError("Market data must include a date column.")
    if "ticker" not in cleaned.columns:
        raise ValueError("Market data must include a ticker column.")

    cleaned["date"] = pd.to_datetime(cleaned["date"], utc=False).dt.tz_localize(None)
    cleaned["ticker"] = cleaned["ticker"].astype(str).str.strip().str.upper()

    for column in ["open", "high", "low", "close", "volume"]:
        if column not in cleaned.columns:
            raise ValueError(f"Market data must include a {column} column.")
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if "adj_close" in cleaned.columns:
        cleaned["adj_close"] = pd.to_numeric(cleaned["adj_close"], errors="coerce")
    else:
        cleaned["adj_close"] = cleaned["close"]

    cleaned = cleaned.sort_values(["ticker", "date"]).reset_index(drop=True)
    return cleaned


def validate_market_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    normalized = normalize_market_frame(frame)
    duplicate_rows = int(normalized.duplicated(subset=["ticker", "date"], keep="last").sum())
    deduped = normalized.drop_duplicates(subset=["ticker", "date"], keep="last").copy()
    missing_value_cells = int(deduped[["open", "high", "low", "close", "volume"]].isna().sum().sum())
    cleaned = deduped.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)

    quality = QualityReport(
        row_count=int(len(cleaned)),
        ticker_count=int(cleaned["ticker"].nunique()),
        duplicate_rows=duplicate_rows,
        missing_value_cells=missing_value_cells,
        start_date=cleaned["date"].min().date().isoformat() if not cleaned.empty else None,
        end_date=cleaned["date"].max().date().isoformat() if not cleaned.empty else None,
        tickers=sorted(cleaned["ticker"].unique().tolist()),
    )
    return cleaned, quality


def download_ticker_history(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    raw = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        threads=False,
        group_by="column",
    )
    if raw.empty:
        raise DataDownloadError(f"No market data returned for {ticker}.")

    frame = raw.reset_index().rename(columns=str.lower)
    frame["ticker"] = ticker.upper()
    if "adj close" in frame.columns:
        frame = frame.rename(columns={"adj close": "adj_close"})
    return normalize_market_frame(frame)


def download_market_data(
    tickers: Iterable[str],
    start_date: str,
    end_date: str,
    cache_dir: str | Path,
) -> MarketDataBundle:
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    cache_paths: dict[str, Path] = {}
    for ticker in tickers:
        cache_path = cache_root / f"{ticker.upper()}.csv"
        cache_paths[ticker.upper()] = cache_path
        if cache_path.exists() and cache_path.stat().st_size > 0:
            frame = load_market_frame(cache_path)
        else:
            frame = download_ticker_history(ticker, start_date, end_date)
            frame.to_csv(cache_path, index=False)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    cleaned, quality = validate_market_frame(combined)
    return MarketDataBundle(frame=cleaned, quality_report=quality, cache_paths=cache_paths)
