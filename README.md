# Trader Performance x Market Sentiment

Initial project to analyze the relationship between the Bitcoin Fear & Greed Index and historical Hyperliquid trader performance.

## Main files

- `src/trader_sentiment_analysis.py`: reusable pipeline for loading, cleaning, aggregation, and analysis.
- `notebooks/trader_sentiment_analysis.ipynb`: notebook for exploration and visualization.
- `outputs/`: auto-generated directory with derived tables and metrics.

## How to run

```powershell
python src/trader_sentiment_analysis.py
```

## Run automated tests

```powershell
pytest -q
```

## What the pipeline produces

- Basic dataset audit
- Daily trader performance metrics
- Daily merge with Fear & Greed Index
- Sentiment regime summary
- Correlations between sentiment and performance
- Lightweight explanatory baseline model
