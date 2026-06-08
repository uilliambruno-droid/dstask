import pandas as pd

from src.trader_sentiment_analysis import run_analysis


def test_run_analysis_returns_non_empty_artifacts():
    artifacts = run_analysis()

    assert len(artifacts.daily_metrics) > 0
    assert len(artifacts.merged_daily) > 0
    assert len(artifacts.regime_summary) > 0


def test_temporal_overlap_exists():
    artifacts = run_analysis()

    overlap = artifacts.audit["temporal_overlap"]
    assert overlap["days"] > 0


def test_daily_merge_has_required_columns_and_unique_dates():
    artifacts = run_analysis()
    merged = artifacts.merged_daily

    required = {
        "trade_date",
        "net_pnl",
        "volume_usd",
        "trade_count",
        "sentiment_value",
        "sentiment_classification",
    }
    assert required.issubset(set(merged.columns))
    assert not merged["trade_date"].duplicated().any()


def test_correlation_output_schema():
    artifacts = run_analysis()
    correlations = artifacts.correlations

    if correlations.empty:
        return

    expected_columns = {
        "metric",
        "sample_size",
        "pearson_corr",
        "pearson_pvalue",
        "spearman_corr",
        "spearman_pvalue",
    }
    assert expected_columns.issubset(set(correlations.columns))
    assert pd.api.types.is_numeric_dtype(correlations["sample_size"])
