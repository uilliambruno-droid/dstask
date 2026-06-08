from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR
OUTPUT_DIR = ROOT_DIR / "outputs"
FEAR_GREED_PATH = DATA_DIR / "fear_greed_index.csv"
TRADES_PATH = DATA_DIR / "historical_data.csv"


@dataclass
class AnalysisArtifacts:
    audit: dict[str, Any]
    daily_metrics: pd.DataFrame
    merged_daily: pd.DataFrame
    regime_summary: pd.DataFrame
    correlations: pd.DataFrame
    model_summary: dict[str, Any]


def ensure_output_dir(output_dir: Path = OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_fear_greed(path: Path = FEAR_GREED_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(
        columns={
            "value": "sentiment_value",
            "classification": "sentiment_classification",
        }
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sentiment_value"] = pd.to_numeric(df["sentiment_value"], errors="coerce")
    df = (
        df.dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
    )
    df["sentiment_bucket"] = pd.cut(
        df["sentiment_value"],
        bins=[-np.inf, 24, 46, 54, 74, np.inf],
        labels=["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"],
    )
    return df[
        ["date", "sentiment_value", "sentiment_classification", "sentiment_bucket"]
    ]


def load_trades(path: Path = TRADES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(
        columns={
            "Account": "account",
            "Coin": "coin",
            "Execution Price": "execution_price",
            "Size Tokens": "size_tokens",
            "Size USD": "size_usd",
            "Side": "side",
            "Timestamp IST": "timestamp_ist",
            "Start Position": "start_position",
            "Direction": "direction",
            "Closed PnL": "closed_pnl",
            "Transaction Hash": "transaction_hash",
            "Order ID": "order_id",
            "Crossed": "crossed",
            "Fee": "fee",
            "Trade ID": "trade_id",
            "Timestamp": "timestamp_raw",
        }
    )
    numeric_columns = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
        "trade_id",
        "timestamp_raw",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["timestamp_ist"] = pd.to_datetime(
        df["timestamp_ist"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    df["trade_date"] = df["timestamp_ist"].dt.floor("D")
    df["trade_hour"] = df["timestamp_ist"].dt.hour
    df["is_buy"] = (df["side"].astype(str).str.upper() == "BUY").astype(int)
    df["is_sell"] = (df["side"].astype(str).str.upper() == "SELL").astype(int)
    df["is_winning_close"] = (df["closed_pnl"].fillna(0) > 0).astype(int)
    df["has_realized_pnl"] = (df["closed_pnl"].fillna(0) != 0).astype(int)
    df["pnl_net"] = df["closed_pnl"].fillna(0) - df["fee"].fillna(0)
    return df.dropna(subset=["trade_date", "account", "coin"])


def audit_datasets(fear_greed: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    trade_dates = trades["trade_date"]
    sentiment_dates = fear_greed["date"]
    overlap_start = max(trade_dates.min(), sentiment_dates.min())
    overlap_end = min(trade_dates.max(), sentiment_dates.max())
    overlap_days = 0
    if overlap_start <= overlap_end:
        overlap_days = int((overlap_end - overlap_start).days) + 1

    return {
        "fear_greed": {
            "rows": int(len(fear_greed)),
            "start": sentiment_dates.min().strftime("%Y-%m-%d"),
            "end": sentiment_dates.max().strftime("%Y-%m-%d"),
            "classification_counts": fear_greed["sentiment_classification"]
            .value_counts(dropna=False)
            .to_dict(),
            "missing_sentiment_value": int(fear_greed["sentiment_value"].isna().sum()),
        },
        "trades": {
            "rows": int(len(trades)),
            "start": trade_dates.min().strftime("%Y-%m-%d"),
            "end": trade_dates.max().strftime("%Y-%m-%d"),
            "unique_accounts": int(trades["account"].nunique()),
            "unique_coins": int(trades["coin"].nunique()),
            "non_zero_closed_pnl_rows": int(trades["has_realized_pnl"].sum()),
            "missing_timestamp_ist": int(trades["timestamp_ist"].isna().sum()),
        },
        "temporal_overlap": {
            "start": overlap_start.strftime("%Y-%m-%d"),
            "end": overlap_end.strftime("%Y-%m-%d"),
            "days": overlap_days,
        },
    }


def build_daily_metrics(trades: pd.DataFrame) -> pd.DataFrame:
    realized = trades.loc[trades["has_realized_pnl"] == 1].copy()

    daily = trades.groupby("trade_date", as_index=False).agg(
        trade_count=("order_id", "count"),
        volume_usd=("size_usd", "sum"),
        fees_usd=("fee", "sum"),
        gross_closed_pnl=("closed_pnl", "sum"),
        net_pnl=("pnl_net", "sum"),
        avg_execution_price=("execution_price", "mean"),
        unique_accounts=("account", "nunique"),
        unique_coins=("coin", "nunique"),
        buy_ratio=("is_buy", "mean"),
        sell_ratio=("is_sell", "mean"),
        mean_trade_hour=("trade_hour", "mean"),
    )

    realized_daily = realized.groupby("trade_date", as_index=False).agg(
        realized_trade_count=("order_id", "count"),
        realized_win_rate=("is_winning_close", "mean"),
        realized_avg_pnl=("closed_pnl", "mean"),
        realized_median_pnl=("closed_pnl", "median"),
    )

    concentration = (
        trades.groupby(["trade_date", "coin"], as_index=False)["size_usd"]
        .sum()
        .sort_values(["trade_date", "size_usd"], ascending=[True, False])
    )
    top_coin = concentration.drop_duplicates(subset=["trade_date"])
    top_coin = top_coin.rename(
        columns={"coin": "top_coin", "size_usd": "top_coin_volume_usd"}
    )

    daily = daily.merge(realized_daily, on="trade_date", how="left")
    daily = daily.merge(
        top_coin[["trade_date", "top_coin", "top_coin_volume_usd"]],
        on="trade_date",
        how="left",
    )
    daily["fees_to_volume_ratio"] = np.where(
        daily["volume_usd"] > 0, daily["fees_usd"] / daily["volume_usd"], np.nan
    )
    daily["positive_day"] = (daily["net_pnl"] > 0).astype(int)
    daily["active_regime"] = np.select(
        [
            daily["trade_count"] >= daily["trade_count"].quantile(0.9),
            daily["trade_count"] <= daily["trade_count"].quantile(0.1),
        ],
        ["Very Active", "Quiet"],
        default="Normal",
    )
    return daily.sort_values("trade_date")


def merge_daily_sentiment(
    daily_metrics: pd.DataFrame,
    fear_greed: pd.DataFrame,
    lags: tuple[int, ...] = (1, 3, 7),
) -> pd.DataFrame:
    merged = daily_metrics.merge(
        fear_greed, left_on="trade_date", right_on="date", how="left"
    )
    merged = merged.drop(columns=["date"])
    merged = merged.sort_values("trade_date")
    for lag in lags:
        merged[f"sentiment_value_lag_{lag}"] = merged["sentiment_value"].shift(lag)
    merged["sentiment_change_1d"] = merged["sentiment_value"].diff()
    return merged


def summarize_by_regime(merged_daily: pd.DataFrame) -> pd.DataFrame:
    summary = merged_daily.groupby(
        "sentiment_classification", dropna=False, as_index=False
    ).agg(
        days=("trade_date", "count"),
        avg_net_pnl=("net_pnl", "mean"),
        median_net_pnl=("net_pnl", "median"),
        avg_win_rate=("realized_win_rate", "mean"),
        avg_volume_usd=("volume_usd", "mean"),
        avg_trade_count=("trade_count", "mean"),
        avg_fees_to_volume=("fees_to_volume_ratio", "mean"),
    )
    return summary.sort_values("avg_net_pnl", ascending=False)


def compute_correlations(merged_daily: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "net_pnl",
        "gross_closed_pnl",
        "realized_win_rate",
        "trade_count",
        "volume_usd",
        "fees_usd",
    ]
    rows: list[dict[str, Any]] = []

    for metric in metrics:
        subset = merged_daily[["sentiment_value", metric]].dropna()
        if len(subset) < 3:
            continue
        pearson_value, pearson_pvalue = pearsonr(
            subset["sentiment_value"], subset[metric]
        )
        spearman_value, spearman_pvalue = spearmanr(
            subset["sentiment_value"], subset[metric]
        )
        rows.append(
            {
                "metric": metric,
                "sample_size": int(len(subset)),
                "pearson_corr": float(pearson_value),
                "pearson_pvalue": float(pearson_pvalue),
                "spearman_corr": float(spearman_value),
                "spearman_pvalue": float(spearman_pvalue),
            }
        )

    return pd.DataFrame(rows).sort_values(
        "spearman_corr", key=lambda s: s.abs(), ascending=False
    )


def build_baseline_model(merged_daily: pd.DataFrame) -> dict[str, Any]:
    model_df = merged_daily.copy()
    feature_columns = [
        "sentiment_value",
        "sentiment_value_lag_1",
        "sentiment_value_lag_3",
        "sentiment_value_lag_7",
        "sentiment_change_1d",
        "volume_usd",
        "fees_usd",
        "trade_count",
        "buy_ratio",
        "sell_ratio",
        "unique_coins",
        "realized_win_rate",
        "sentiment_classification",
        "sentiment_bucket",
        "top_coin",
        "active_regime",
    ]
    model_df = model_df.dropna(subset=["net_pnl"]).copy()
    X = model_df[feature_columns]
    y = model_df["net_pnl"]

    if len(model_df) < 30:
        return {
            "status": "skipped",
            "reason": "Not enough daily observations to train a baseline model.",
        }

    categorical_set = {
        "sentiment_classification",
        "sentiment_bucket",
        "top_coin",
        "active_regime",
    }
    numeric_features = [
        column for column in feature_columns if column not in categorical_set
    ]
    categorical_features = [
        "sentiment_classification",
        "sentiment_bucket",
        "top_coin",
        "active_regime",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=False
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    transformed_feature_names = (
        pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    )
    importances = pipeline.named_steps["model"].feature_importances_
    ranked_features = sorted(
        (
            {"feature": feature, "importance": float(importance)}
            for feature, importance in zip(transformed_feature_names, importances)
        ),
        key=lambda row: row["importance"],
        reverse=True,
    )

    return {
        "status": "trained",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "top_features": ranked_features[:10],
    }


def run_analysis(
    data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR
) -> AnalysisArtifacts:
    _ = data_dir
    ensure_output_dir(output_dir)
    fear_greed = load_fear_greed()
    trades = load_trades()
    audit = audit_datasets(fear_greed, trades)
    daily_metrics = build_daily_metrics(trades)
    merged_daily = merge_daily_sentiment(daily_metrics, fear_greed)
    regime_summary = summarize_by_regime(merged_daily)
    correlations = compute_correlations(merged_daily)
    model_summary = build_baseline_model(merged_daily)

    return AnalysisArtifacts(
        audit=audit,
        daily_metrics=daily_metrics,
        merged_daily=merged_daily,
        regime_summary=regime_summary,
        correlations=correlations,
        model_summary=model_summary,
    )


def save_artifacts(artifacts: AnalysisArtifacts, output_dir: Path = OUTPUT_DIR) -> None:
    ensure_output_dir(output_dir)
    (output_dir / "data_audit.json").write_text(
        json.dumps(artifacts.audit, indent=2), encoding="utf-8"
    )
    artifacts.daily_metrics.to_csv(output_dir / "daily_metrics.csv", index=False)
    artifacts.merged_daily.to_csv(output_dir / "daily_with_sentiment.csv", index=False)
    artifacts.regime_summary.to_csv(output_dir / "regime_summary.csv", index=False)
    artifacts.correlations.to_csv(output_dir / "correlations.csv", index=False)
    (output_dir / "model_summary.json").write_text(
        json.dumps(artifacts.model_summary, indent=2), encoding="utf-8"
    )


def print_highlights(artifacts: AnalysisArtifacts) -> None:
    overlap = artifacts.audit["temporal_overlap"]
    print(
        f"Temporal overlap: {overlap['start']} to {overlap['end']} ({overlap['days']} days)"
    )
    print("Top regime summary by average net pnl:")
    print(artifacts.regime_summary.head(5).to_string(index=False))
    print("Top correlations by absolute Spearman value:")
    if artifacts.correlations.empty:
        print("No valid correlation output.")
    else:
        print(artifacts.correlations.head(5).to_string(index=False))
    print("Baseline model summary:")
    print(json.dumps(artifacts.model_summary, indent=2))


if __name__ == "__main__":
    analysis = run_analysis()
    save_artifacts(analysis)
    print_highlights(analysis)
