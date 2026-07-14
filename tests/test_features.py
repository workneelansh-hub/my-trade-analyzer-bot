from pathlib import Path

import pandas as pd

from trade_analyzer.data import load_market_frame
from trade_analyzer.features import build_feature_frame, split_by_date


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_ohlcv.csv"


def test_build_feature_frame_creates_next_day_target() -> None:
    raw = load_market_frame(FIXTURE)

    features = build_feature_frame(raw)

    assert "target_next_close" in features.columns
    aapl = features[features["ticker"] == "AAPL"].reset_index(drop=True)
    assert aapl.loc[0, "target_next_close"] == aapl.loc[1, "close"]
    assert aapl.loc[0, "close_return_1d"] == 0


def test_split_by_date_keeps_chronology() -> None:
    raw = load_market_frame(FIXTURE)
    features = build_feature_frame(raw)

    train, validation, test = split_by_date(features, validation_ratio=0.2, test_ratio=0.2)

    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()
    assert set(train["date"]).isdisjoint(set(test["date"]))
