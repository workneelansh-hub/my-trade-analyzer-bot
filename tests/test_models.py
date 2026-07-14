from pathlib import Path

from trade_analyzer.data import load_market_frame
from trade_analyzer.evaluation import evaluate_predictions
from trade_analyzer.features import build_feature_frame, split_by_date
from trade_analyzer.models import train_models


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_ohlcv.csv"


def test_train_models_produces_metrics_and_predictions() -> None:
    raw = load_market_frame(FIXTURE)
    features = build_feature_frame(raw)
    train, validation, test = split_by_date(features, validation_ratio=0.2, test_ratio=0.2)

    results = train_models(train, validation, test)

    assert {result.model_name for result in results} == {"baseline", "random_forest"}
    for result in results:
        assert not result.predictions.empty
        assert {"rmse", "mae"}.issubset(result.metrics.keys())


def test_evaluate_predictions_calculates_ticker_and_aggregate_metrics() -> None:
    raw = load_market_frame(FIXTURE)
    features = build_feature_frame(raw)
    _, _, test = split_by_date(features, validation_ratio=0.2, test_ratio=0.2)

    frame = test[["ticker", "date", "target_next_close"]].copy()
    frame["prediction"] = frame["target_next_close"]

    metrics = evaluate_predictions(frame)

    assert metrics.loc["aggregate", "rmse"] == 0
    assert set(metrics.index) >= {"AAPL", "MSFT", "aggregate"}
