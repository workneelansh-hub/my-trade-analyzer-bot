# Implementation Plan: Trade Analyzer MVP

## Overview
Build a reproducible MVP that downloads historical US equity OHLCV data from Yahoo Finance, cleans and validates it, trains a naive baseline and an advanced next-day price model, evaluates both on a locked test split, and exports reports plus a simple analyst dashboard.

## Architecture Decisions
- Use Python for the MVP pipeline because the repo is empty and the fastest path to working data download, modeling, and reporting is a single language stack.
- Keep the code modular with a small `trade_analyzer` package so the pipeline logic can be tested independently of the dashboard.
- Cache raw downloads locally so runs are reproducible and the app can render even after the initial fetch.

## Task List

### Phase 1: Foundation
- [ ] Add repo scaffolding, dependency pins, and project docs.
- [ ] Define config and output conventions for tickers, dates, and artifacts.

### Checkpoint: Foundation
- [ ] Core files exist and project layout is ready for tests.

### Phase 2: Data + Modeling Core
- [ ] Implement Yahoo Finance download, caching, and quality validation.
- [ ] Implement feature engineering, T+1 label generation, and chronological splitting.
- [ ] Train a baseline and an advanced model on the same split.

### Checkpoint: Core Features
- [ ] Pipeline can run end-to-end on a small ticker universe.

### Phase 3: Reporting + UI
- [ ] Compute RMSE/MAE metrics and export CSV/Markdown artifacts.
- [ ] Build a Streamlit dashboard that shows run status, quality, and model results.

### Checkpoint: Complete
- [ ] End-to-end workflow is validated and ready for review.

## Risks and Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Yahoo Finance requests are throttled or unavailable | High | Add caching and clear failure messages; keep a small default universe for MVP |
| Short history windows produce too few rows after feature engineering | Medium | Use a sensible default date range and drop only rows that cannot form features |
| Streamlit app is too bare-bones | Medium | Focus on clear metrics, tables, and a downloadable report first |

## Open Questions
- None for MVP; the free source was selected as Yahoo Finance via `yfinance`.
