from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when the pipeline config is invalid."""


@dataclass(slots=True)
class PipelineConfig:
    tickers: list[str]
    start_date: str
    end_date: str
    data_source: str = "yfinance"
    output_dir: str = "artifacts/runs"
    random_state: int = 42
    validation_ratio: float = 0.2
    test_ratio: float = 0.2
    feature_window: int = 5

    def __post_init__(self) -> None:
        self.tickers = [ticker.strip().upper() for ticker in self.tickers if ticker.strip()]
        if not self.tickers:
            raise ConfigError("At least one ticker is required.")
        self._validate_iso_date(self.start_date, "start_date")
        self._validate_iso_date(self.end_date, "end_date")
        if self.start_date >= self.end_date:
            raise ConfigError("start_date must be earlier than end_date.")
        if not 0 < self.validation_ratio < 1:
            raise ConfigError("validation_ratio must be between 0 and 1.")
        if not 0 < self.test_ratio < 1:
            raise ConfigError("test_ratio must be between 0 and 1.")
        if self.validation_ratio + self.test_ratio >= 1:
            raise ConfigError("validation_ratio + test_ratio must be less than 1.")
        if self.feature_window < 2:
            raise ConfigError("feature_window must be at least 2.")

    @staticmethod
    def _validate_iso_date(value: str, field_name: str) -> None:
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"{field_name} must be an ISO date string (YYYY-MM-DD).") from exc


@dataclass(slots=True)
class LoadedConfig:
    config: PipelineConfig
    raw: dict[str, Any] = field(repr=False)


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError("Config file must contain a mapping.")

    try:
        tickers = raw["tickers"]
        start_date = raw["start_date"]
        end_date = raw["end_date"]
    except KeyError as exc:
        raise ConfigError(f"Missing required config field: {exc.args[0]}") from exc

    return PipelineConfig(
        tickers=list(tickers),
        start_date=str(start_date),
        end_date=str(end_date),
        data_source=str(raw.get("data_source", "yfinance")),
        output_dir=str(raw.get("output_dir", "artifacts/runs")),
        random_state=int(raw.get("random_state", 42)),
        validation_ratio=float(raw.get("validation_ratio", 0.2)),
        test_ratio=float(raw.get("test_ratio", 0.2)),
        feature_window=int(raw.get("feature_window", 5)),
    )
