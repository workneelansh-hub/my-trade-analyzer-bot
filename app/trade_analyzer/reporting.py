from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import PipelineConfig
from .data import QualityReport
from .models import ModelResult


@dataclass(slots=True)
class ReportPaths:
    markdown: Path
    metrics_csv: Path
    comparison_csv: Path
    quality_json: Path
    config_json: Path
    predictions_csv: Path


def _render_markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def build_model_comparison_frame(model_results: list[ModelResult]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for result in model_results:
        aggregate = result.metrics.loc["aggregate"]
        rows.append(
            {
                "model": result.model_name,
                "n": int(aggregate["n"]),
                "rmse": float(aggregate["rmse"]),
                "mae": float(aggregate["mae"]),
            }
        )
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


def build_markdown_report(
    config: PipelineConfig,
    quality_report: QualityReport,
    comparison_frame: pd.DataFrame,
    primary_metrics: pd.DataFrame,
) -> str:
    summary_rows = pd.DataFrame(
        [
            {"field": "tickers", "value": ", ".join(config.tickers)},
            {"field": "data_source", "value": config.data_source},
            {"field": "start_date", "value": config.start_date},
            {"field": "end_date", "value": config.end_date},
            {"field": "rows", "value": quality_report.row_count},
            {"field": "ticker_count", "value": quality_report.ticker_count},
            {"field": "duplicate_rows", "value": quality_report.duplicate_rows},
            {"field": "missing_value_cells", "value": quality_report.missing_value_cells},
        ]
    )

    quality_rows = pd.DataFrame(
        [
            {"field": "start_date", "value": quality_report.start_date or "n/a"},
            {"field": "end_date", "value": quality_report.end_date or "n/a"},
            {"field": "tickers", "value": ", ".join(quality_report.tickers)},
        ]
    )

    return "\n".join(
        [
            "# Trade Analyzer Run Report",
            "",
            "For research and analytical support only; not investment advice.",
            "",
            "## Run Summary",
            _render_markdown_table(summary_rows),
            "",
            "## Data Quality",
            _render_markdown_table(quality_rows),
            "",
            "## Model Comparison",
            _render_markdown_table(comparison_frame),
            "",
            "## Primary Model Metrics",
            primary_metrics.reset_index().rename(columns={"index": "ticker"}).to_string(index=False),
            "",
        ]
    )


def export_run_reports(
    run_dir: str | Path,
    config: PipelineConfig,
    quality_report: QualityReport,
    model_results: list[ModelResult],
    primary_result: ModelResult,
) -> dict[str, Path]:
    output_dir = Path(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_frame = build_model_comparison_frame(model_results)
    markdown = build_markdown_report(config, quality_report, comparison_frame, primary_result.metrics)

    paths = {
        "markdown": output_dir / "report.md",
        "metrics_csv": output_dir / "metrics.csv",
        "comparison_csv": output_dir / "model_comparison.csv",
        "quality_json": output_dir / "quality.json",
        "config_json": output_dir / "config.json",
        "predictions_csv": output_dir / f"{primary_result.model_name}_predictions.csv",
    }

    paths["markdown"].write_text(markdown, encoding="utf-8")
    primary_result.metrics.to_csv(paths["metrics_csv"])
    comparison_frame.to_csv(paths["comparison_csv"], index=False)
    paths["quality_json"].write_text(json.dumps(asdict(quality_report), indent=2), encoding="utf-8")
    paths["config_json"].write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    primary_result.predictions.to_csv(paths["predictions_csv"], index=False)

    return paths
