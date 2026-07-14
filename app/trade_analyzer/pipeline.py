from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .data import MarketDataBundle, QualityReport, download_market_data, validate_market_frame
from .features import build_feature_frame, split_by_date
from .models import ModelResult, train_models
from .reporting import build_model_comparison_frame, export_run_reports


DownloadMode = Literal["yfinance", "fixture"]


@dataclass(slots=True)
class PipelineRun:
    config: PipelineConfig
    run_dir: Path
    quality_report: QualityReport
    metrics: pd.DataFrame
    model_results: list[ModelResult]
    model_comparison: pd.DataFrame
    report_paths: dict[str, Path]
    raw_frame: pd.DataFrame
    feature_frame: pd.DataFrame
    train_frame: pd.DataFrame
    validation_frame: pd.DataFrame
    test_frame: pd.DataFrame


def _create_run_dir(output_dir: str | Path) -> Path:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _build_fixture_market_data(config: PipelineConfig) -> MarketDataBundle:
    dates = pd.bdate_range(config.start_date, config.end_date)
    if len(dates) < 10:
        dates = pd.bdate_range(config.start_date, periods=10)

    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(config.random_state)
    for ticker_index, ticker in enumerate(config.tickers):
        base_price = 100 + ticker_index * 50
        drift = np.linspace(0, len(dates) - 1, len(dates))
        noise = rng.normal(0, 0.2, len(dates))
        close = base_price + drift * (0.7 + ticker_index * 0.1) + noise
        for position, date in enumerate(dates):
            close_value = float(close[position])
            open_value = close_value - 0.4
            high_value = close_value + 0.8
            low_value = close_value - 0.9
            rows.append(
                {
                    "ticker": ticker,
                    "date": date,
                    "open": open_value,
                    "high": high_value,
                    "low": low_value,
                    "close": close_value,
                    "adj_close": close_value,
                    "volume": 100000 + ticker_index * 5000 + position * 2000,
                }
            )

    frame = pd.DataFrame(rows)
    cleaned, quality = validate_market_frame(frame)
    return MarketDataBundle(frame=cleaned, quality_report=quality, cache_paths={})


def run_pipeline(config: PipelineConfig, download_mode: DownloadMode = "yfinance") -> PipelineRun:
    run_dir = _create_run_dir(config.output_dir)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if download_mode == "fixture":
        bundle = _build_fixture_market_data(config)
    else:
        bundle = download_market_data(
            tickers=config.tickers,
            start_date=config.start_date,
            end_date=config.end_date,
            cache_dir=Path("data/raw"),
        )

    raw_frame = bundle.frame.copy()
    raw_frame.to_csv(raw_dir / "market_data.csv", index=False)

    feature_frame = build_feature_frame(raw_frame, window=config.feature_window)
    train_frame, validation_frame, test_frame = split_by_date(
        feature_frame,
        validation_ratio=config.validation_ratio,
        test_ratio=config.test_ratio,
    )

    model_results = train_models(
        train_frame=train_frame,
        validation_frame=validation_frame,
        test_frame=test_frame,
        random_state=config.random_state,
    )
    primary_result = next(result for result in model_results if result.model_name == "random_forest")
    model_comparison = build_model_comparison_frame(model_results)
    report_paths = export_run_reports(
        run_dir=run_dir,
        config=config,
        quality_report=bundle.quality_report,
        model_results=model_results,
        primary_result=primary_result,
    )

    return PipelineRun(
        config=config,
        run_dir=run_dir,
        quality_report=bundle.quality_report,
        metrics=primary_result.metrics,
        model_results=model_results,
        model_comparison=model_comparison,
        report_paths=report_paths,
        raw_frame=raw_frame,
        feature_frame=feature_frame,
        train_frame=train_frame,
        validation_frame=validation_frame,
        test_frame=test_frame,
    )
