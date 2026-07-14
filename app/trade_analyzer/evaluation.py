from __future__ import annotations

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"ticker", "target_next_close", "prediction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction frame missing columns: {sorted(missing)}")

    rows: list[dict[str, float | str | int]] = []
    for ticker, ticker_frame in frame.groupby("ticker"):
        y_true = ticker_frame["target_next_close"].astype(float)
        y_pred = ticker_frame["prediction"].astype(float)
        rows.append(
            {
                "ticker": ticker,
                "n": int(len(ticker_frame)),
                "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
                "mae": float(mean_absolute_error(y_true, y_pred)),
            }
        )

    aggregate_true = frame["target_next_close"].astype(float)
    aggregate_pred = frame["prediction"].astype(float)
    rows.append(
        {
            "ticker": "aggregate",
            "n": int(len(frame)),
            "rmse": float(mean_squared_error(aggregate_true, aggregate_pred, squared=False)),
            "mae": float(mean_absolute_error(aggregate_true, aggregate_pred)),
        }
    )

    metrics = pd.DataFrame(rows).set_index("ticker")
    return metrics.sort_index()
