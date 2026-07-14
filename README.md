# My Trade Analyzer Bot

This repository contains a small analyst workflow for downloading historical US equity OHLCV data, training next-day price prediction models, evaluating them on a locked test split, and exporting reproducible reports.

## What it does
- Downloads historical data from Yahoo Finance via `yfinance`
- Validates duplicates and missing values
- Builds T+1 labels and leakage-safe chronological splits
- Trains a naive baseline and a tree-based model
- Exports CSV and Markdown reports
- Shows results in a Streamlit dashboard

## Install

```bash
pip install -r requirements.txt
```

## Run the pipeline

```bash
PYTHONPATH=app python -m trade_analyzer.pipeline
```

## Run the dashboard

```bash
PYTHONPATH=app streamlit run app/streamlit_app.py
```

## Notes
- Default data source: Yahoo Finance via `yfinance`
- Output artifacts are written under `artifacts/runs/`
- Raw downloaded data is cached under `data/raw/`
