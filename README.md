# Trader Performance x Market Sentiment

Initial project to analyze the relationship between the Bitcoin Fear & Greed Index and historical Hyperliquid trader performance.

## Objective

Build a reproducible analysis workflow to answer three core questions:

1. Does market sentiment correlate with trader performance?
2. Does trader behavior change across sentiment regimes?
3. Does sentiment add explanatory value beyond trading activity features?

## Main files

- `src/trader_sentiment_analysis.py`: reusable pipeline for loading, cleaning, aggregation, and analysis.
- `notebooks/trader_sentiment_analysis.ipynb`: notebook for exploration and visualization.
- `outputs/`: auto-generated directory with derived tables and metrics.
- `tests/test_trader_sentiment_analysis.py`: automated quality checks for pipeline outputs.

## Why these design decisions

1. **Daily aggregation as the primary analysis grain**
	- Sentiment is naturally daily.
	- Aggregating trades to daily level avoids noisy overfitting on microstructure events.
2. **Regime-based analysis (`Extreme Fear`, `Fear`, `Neutral`, `Greed`, `Extreme Greed`)**
	- Regimes are easier to explain to stakeholders than only raw index values.
	- Helps compare operational behavior and outcomes by market context.
3. **Correlation + baseline model together**
	- Correlation provides transparent directional relationships.
	- The baseline model checks whether sentiment contributes explanatory signal alongside volume, fees, and trade count.
4. **Outputs persisted to files**
	- Keeps results reproducible.
	- Enables quick review without rerunning all notebook cells.

## How to run

```powershell
python src/trader_sentiment_analysis.py
```

## Run automated tests

```powershell
pytest -q
```

## Where results are generated

All artifacts are written to `outputs/`.

- `outputs/data_audit.json`
	- Data coverage and quality checks.
	- Includes date ranges, missing values, and overlap window.
- `outputs/daily_metrics.csv`
	- Daily performance and activity metrics derived from trade-level data.
- `outputs/daily_with_sentiment.csv`
	- Daily metrics merged with sentiment values and lagged sentiment features.
- `outputs/regime_summary.csv`
	- Performance summary grouped by sentiment classification.
- `outputs/correlations.csv`
	- Pearson and Spearman correlation outputs with p-values and sample sizes.
- `outputs/model_summary.json`
	- Baseline model quality metrics and most important features.

## How quality is assured

The project uses three layers of checks:

1. **Schema and overlap validation in pipeline audit**
	 - Ensures both datasets can be aligned in time.
	 - Flags key missing-value issues.
2. **Automated tests (`pytest`)**
	 - Verifies non-empty outputs.
	 - Verifies temporal overlap exists.
	 - Verifies required columns and date uniqueness in merged daily data.
	 - Verifies correlation output schema consistency.
3. **Interpretation safeguards**
	 - Correlation is reported with p-values.
	 - Model is treated as explanatory baseline, not production forecasting.

## Delivery checklist

Before submission, run:

1. `python src/trader_sentiment_analysis.py`
2. `pytest -q`
3. Open `outputs/regime_summary.csv`, `outputs/correlations.csv`, and `outputs/model_summary.json`
4. Confirm conclusions in the notebook match generated artifact values

## What the pipeline produces

- Basic dataset audit
- Daily trader performance metrics
- Daily merge with Fear & Greed Index
- Sentiment regime summary
- Correlations between sentiment and performance
- Lightweight explanatory baseline model
