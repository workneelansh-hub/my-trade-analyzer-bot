from __future__ import annotations

import pandas as pd


FEATURE_COLUMNS = [
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adj_close",
    "close_return_1d",
    "close_return_3d",
    "close_return_5d",
    "volume_change_1d",
    "range_pct",
    "intraday_return",
    "close_ma_3",
    "close_ma_5",
    "close_volatility_5",
    "target_next_close",
]


def build_feature_frame(frame: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    enriched = frame.copy().sort_values(["ticker", "date"]).reset_index(drop=True)
    grouped = enriched.groupby("ticker", sort=False)

    enriched["close_return_1d"] = grouped["close"].pct_change().fillna(0.0)
    enriched["close_return_3d"] = grouped["close"].pct_change(periods=3).fillna(0.0)
    enriched["close_return_5d"] = grouped["close"].pct_change(periods=5).fillna(0.0)
    enriched["volume_change_1d"] = grouped["volume"].pct_change().fillna(0.0)
    enriched["range_pct"] = ((enriched["high"] - enriched["low"]) / enriched["close"]).fillna(0.0)
    enriched["intraday_return"] = ((enriched["close"] - enriched["open"]) / enriched["open"]).fillna(0.0)
    enriched["close_ma_3"] = grouped["close"].transform(lambda series: series.rolling(window=3, min_periods=1).mean())
    enriched["close_ma_5"] = grouped["close"].transform(lambda series: series.rolling(window=window, min_periods=1).mean())
    enriched["close_volatility_5"] = grouped["close"].transform(
        lambda series: series.rolling(window=window, min_periods=2).std().fillna(0.0)
    )
    enriched["target_next_close"] = grouped["close"].shift(-1)
    return enriched[FEATURE_COLUMNS].copy()


def split_by_date(
    frame: pd.DataFrame,
    validation_ratio: float,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    usable = frame.dropna(subset=["target_next_close"]).copy().sort_values("date")
    unique_dates = sorted(pd.to_datetime(usable["date"]).dt.normalize().unique())
    if len(unique_dates) < 3:
        raise ValueError("At least three unique trading days are required to split the data.")

    total_dates = len(unique_dates)
    test_count = max(1, int(total_dates * test_ratio))
    validation_count = max(1, int(total_dates * validation_ratio))
    train_count = total_dates - validation_count - test_count
    if train_count < 1:
        train_count = 1
        remaining = total_dates - train_count
        validation_count = max(1, remaining // 2)
        test_count = max(1, remaining - validation_count)

    train_end = unique_dates[train_count - 1]
    validation_end = unique_dates[train_count + validation_count - 1]

    train_mask = pd.to_datetime(usable["date"]).dt.normalize() <= train_end
    validation_mask = (pd.to_datetime(usable["date"]).dt.normalize() > train_end) & (
        pd.to_datetime(usable["date"]).dt.normalize() <= validation_end
    )
    test_mask = pd.to_datetime(usable["date"]).dt.normalize() > validation_end

    train = usable.loc[train_mask].reset_index(drop=True)
    validation = usable.loc[validation_mask].reset_index(drop=True)
    test = usable.loc[test_mask].reset_index(drop=True)

    if test.empty:
        raise ValueError("Test split is empty. Provide a longer date range.")

    return train, validation, test
