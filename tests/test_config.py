from pathlib import Path

import pytest

from trade_analyzer.config import ConfigError, PipelineConfig, load_pipeline_config


def test_load_pipeline_config_reads_expected_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "tickers:",
                "  - AAPL",
                "  - MSFT",
                "start_date: 2024-01-02",
                "end_date: 2024-01-15",
                "data_source: yfinance",
                "output_dir: artifacts/runs",
            ]
        ),
        encoding="utf-8",
    )

    config = load_pipeline_config(config_path)

    assert config.tickers == ["AAPL", "MSFT"]
    assert config.data_source == "yfinance"
    assert config.start_date == "2024-01-02"
    assert config.end_date == "2024-01-15"


def test_load_pipeline_config_rejects_missing_tickers(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "start_date: 2024-01-02",
                "end_date: 2024-01-15",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_pipeline_config(config_path)


def test_pipeline_config_normalizes_tickers() -> None:
    config = PipelineConfig(
        tickers=[" aapl ", "MSFT"],
        start_date="2024-01-02",
        end_date="2024-01-15",
    )

    assert config.tickers == ["AAPL", "MSFT"]
