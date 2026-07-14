from pathlib import Path

from trade_analyzer.config import PipelineConfig
from trade_analyzer.pipeline import run_pipeline


def test_run_pipeline_creates_report_files(tmp_path: Path) -> None:
    config = PipelineConfig(
        tickers=["AAPL", "MSFT"],
        start_date="2024-01-02",
        end_date="2024-01-15",
        output_dir=str(tmp_path / "runs"),
    )

    result = run_pipeline(config, download_mode="fixture")

    assert result.report_paths["markdown"].exists()
    assert result.report_paths["metrics_csv"].exists()
    assert result.metrics.loc["aggregate", "rmse"] >= 0
