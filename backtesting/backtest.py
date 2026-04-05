"""
PropEdge — Historical Backtesting
====================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python backtesting/backtest.py
    # Input:  data/processed/nba_gamelogs.csv (2023–2024 seasons)
    # Output: results/backtest_results.csv
    #         results/backtest_plots/  (PNG charts)
    # Runtime: ~5–10 min (training on rolling windows is expensive)

Simulates PropEdge operating historically to measure:
1. How accurate our predictions were vs actual outcomes
2. How well our edge detection performed (did flagged "value bets" actually hit?)
3. How our model would have performed vs book closing lines

## CRITICAL INSIGHT — Why Backtesting Props Is Harder Than Stocks:
─────────────────────────────────────────────────────────────────────────────
1. LINE MOVEMENT: Books adjust lines based on information (injuries, sharp money).
   The line at -105 when you "bet" it might close at -130. Your edge at open
   may not exist at close. We should compare against CLOSING LINE VALUE, not
   the line at time of prediction.

2. SURVIVORSHIP: We can't pick up lines that were pulled (usually due to injury).
   A model that predicted 28 points for a player who got DNP'd would be wrong,
   but we'd never have bet that (no line available). Backtest doesn't capture this.

3. ODDS AVAILABILITY: Historical prop lines are expensive to obtain.
   We backtest PREDICTION ACCURACY (RMSE), not actual betting profitability.
   True profitability backtesting requires historical line data.

4. REGIME CHANGES: Rule changes, team trades, coaching changes break stationarity.
   A model trained on 2021–2022 may not generalize to 2023–2024 schemes.

5. SELECTION BIAS: We only flag "edges." If we flagged 60% of them and 55% hit,
   that's a real edge. But if our flagging was correlated with obvious situations
   (e.g., only flagging very healthy top-30 players), we may be seeing luck.
─────────────────────────────────────────────────────────────────────────────
"""

import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/backtest.log", mode="w"),
    ],
)

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "backtest_plots"
NBA_GAMELOG_PATH = Path("data/processed/nba_gamelogs.csv")

# Backtest window: use 2023–2024 as out-of-sample test
TRAIN_END_SEASON = "2022-23"
TEST_SEASONS = ["2023-24", "2024-25"]

# Simple feature set for backtesting (must be available in game logs)
BACKTEST_FEATURES = {
    "points": {
        "features": ["PTS_ROLL10", "PTS_EWM5", "MIN_PLAYED_ROLL5",
                     "OPP_DEF_RATING", "OPP_PACE", "IS_HOME",
                     "IS_BACK_TO_BACK", "DAYS_REST"],
        "target": "PTS",
    },
    "rebounds": {
        "features": ["REB_ROLL10", "REB_EWM5", "MIN_PLAYED_ROLL5",
                     "OPP_DEF_RATING", "OPP_PACE", "IS_HOME", "IS_BACK_TO_BACK"],
        "target": "REB",
    },
    "assists": {
        "features": ["AST_ROLL10", "AST_EWM5", "MIN_PLAYED_ROLL5",
                     "IS_HOME", "IS_BACK_TO_BACK"],
        "target": "AST",
    },
    "3pm": {
        "features": ["FG3M_ROLL10", "FG3M_EWM5", "FG3A_ROLL5",
                     "MIN_PLAYED_ROLL5", "IS_HOME", "IS_BACK_TO_BACK"],
        "target": "FG3M",
    },
}


def load_gamelog_data() -> pd.DataFrame:
    """
    Loads the NBA game log for backtesting.

    We need the full historical data with computed rolling features
    to simulate what our model would have predicted on each game day.

    Returns:
        DataFrame with game logs and pre-computed rolling features
    """
    if not NBA_GAMELOG_PATH.exists():
        raise FileNotFoundError(
            f"Game log not found: {NBA_GAMELOG_PATH}\n"
            "Run: python data/pull_nba.py"
        )

    df = pd.read_csv(NBA_GAMELOG_PATH, low_memory=False)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    log.info(f"Loaded game log: {df.shape}")
    return df


def simulate_rolling_window_predictions(
    df: pd.DataFrame,
    prop_config: dict,
    min_training_rows: int = 2000,
) -> pd.DataFrame:
    """
    Simulates PropEdge predictions using a rolling training window.

    This is the "walk-forward" backtest approach:
    - At each game date, we only use data BEFORE that date for training
    - We predict for that date's games and compare to actuals
    - This perfectly mimics real-world deployment

    ## WHY walk-forward and not train-once?
    A single train/test split (e.g., 80/20) is OK for model selection but
    doesn't tell you how the model performs over time. Walk-forward shows:
    - Does accuracy improve as more data accumulates?
    - Does the model break during regime changes (mid-season trades)?
    - How stable are prediction errors across the season?

    ## WHY NOT retrain daily?
    In practice, prop lines are set weekly (NBA) or daily with minor updates.
    We retrain monthly in this simulation for computational feasibility.
    Daily retraining in production would give marginally better results.

    Args:
        df: Full game log DataFrame with features
        prop_config: Dict with 'features' and 'target' keys
        min_training_rows: Minimum rows before we start making predictions

    Returns:
        DataFrame with predictions, actuals, and residuals for each game
    """
    features = [f for f in prop_config["features"] if f in df.columns]
    target = prop_config["target"]

    if target not in df.columns:
        log.warning(f"  Target {target} not in data")
        return pd.DataFrame()

    if not features:
        log.warning(f"  No features available for {target}")
        return pd.DataFrame()

    # Sort chronologically
    df_sorted = df.sort_values("GAME_DATE").reset_index(drop=True)

    # Drop rows with missing features
    df_clean = df_sorted.dropna(subset=features + [target]).copy()
    log.info(f"  Clean rows for {target}: {len(df_clean)}")

    results = []

    # Get unique game dates for the test period
    test_mask = df_clean["SEASON"].isin(TEST_SEASONS)
    test_dates = sorted(df_clean[test_mask]["GAME_DATE"].unique())
    monthly_dates = test_dates[::20]  # Retrain every ~20 games (monthly)

    model_pipeline: Optional[Pipeline] = None
    last_retrain_idx = 0

    log.info(f"  Simulating {len(test_dates)} test game days...")

    for game_date in test_dates:
        train_mask = df_clean["GAME_DATE"] < game_date
        train_df = df_clean[train_mask]

        if len(train_df) < min_training_rows:
            continue

        # Retrain monthly (or when model is not yet fitted)
        if model_pipeline is None or game_date in monthly_dates:
            X_train = train_df[features]
            y_train = train_df[target]

            model_pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ])
            model_pipeline.fit(X_train, y_train)

            # Compute training residual std for prediction intervals
            train_preds = model_pipeline.predict(X_train)
            train_residuals = y_train.values - train_preds
            current_residual_std = float(np.std(train_residuals))

        # Predict for today's games
        today_mask = df_clean["GAME_DATE"] == game_date
        today_df = df_clean[today_mask]

        if today_df.empty:
            continue

        X_today = today_df[features]
        preds = model_pipeline.predict(X_today)

        # Baseline: rolling 10-game average
        baseline_col = next((f for f in features if "ROLL10" in f), features[0])
        baseline_preds = X_today[baseline_col].fillna(X_today[baseline_col].median()).values

        for i, (idx, row) in enumerate(today_df.iterrows()):
            actual = float(row[target])
            pred = float(preds[i])
            baseline = float(baseline_preds[i])

            # Simulate a synthetic "book line" as the rolling 10-game avg
            # (what books roughly use as their starting point)
            synthetic_line = baseline

            # P(over synthetic line) from our model
            if current_residual_std > 0:
                from scipy import stats as sp_stats
                our_prob = float(sp_stats.norm.sf(synthetic_line, loc=pred, scale=current_residual_std))
            else:
                our_prob = float(pred > synthetic_line)

            edge = our_prob - 0.5  # Book baseline = 50% (they use our same rolling avg)
            actual_hit_over = float(actual > synthetic_line)

            results.append({
                "game_date": game_date,
                "player_id": row.get("PLAYER_ID", ""),
                "player_name": row.get("PLAYER_NAME", ""),
                "season": row.get("SEASON", ""),
                "actual": actual,
                "prediction": pred,
                "baseline_prediction": baseline,
                "residual": actual - pred,
                "baseline_residual": actual - baseline,
                "synthetic_line": synthetic_line,
                "our_prob_over": our_prob,
                "edge_vs_50pct": edge,
                "actual_over": actual_hit_over,
                "flagged_as_value": abs(edge) >= 0.05,
                "residual_std": current_residual_std,
            })

    return pd.DataFrame(results)


def compute_backtest_metrics(results: pd.DataFrame, prop_name: str) -> dict:
    """
    Computes aggregate performance metrics from walk-forward backtest results.

    Args:
        results: DataFrame from simulate_rolling_window_predictions()
        prop_name: Human-readable name for display

    Returns:
        Dict of metric name → value
    """
    if results.empty:
        return {}

    model_rmse = float(np.sqrt(mean_squared_error(results["actual"], results["prediction"])))
    model_mae = float(mean_absolute_error(results["actual"], results["prediction"]))
    baseline_rmse = float(np.sqrt(mean_squared_error(results["actual"], results["baseline_prediction"])))
    baseline_mae = float(mean_absolute_error(results["actual"], results["baseline_prediction"]))

    # Edge identification accuracy: of "value bets," how many hit?
    flagged = results[results["flagged_as_value"]]
    if len(flagged) > 0:
        edge_hit_rate = float(flagged["actual_over"].mean())
        n_flagged = len(flagged)
    else:
        edge_hit_rate = 0.5
        n_flagged = 0

    # 80% prediction interval coverage
    lower = results["prediction"] - 1.28 * results["residual_std"]
    upper = results["prediction"] + 1.28 * results["residual_std"]
    coverage = float(((results["actual"] >= lower) & (results["actual"] <= upper)).mean())

    pct_improvement = (baseline_rmse - model_rmse) / baseline_rmse * 100

    return {
        "prop": prop_name,
        "n_games": len(results),
        "model_rmse": model_rmse,
        "model_mae": model_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_mae": baseline_mae,
        "pct_rmse_improvement": pct_improvement,
        "n_flagged_value_bets": n_flagged,
        "edge_hit_rate": edge_hit_rate,
        "coverage_80pct": coverage,
    }


def plot_cumulative_accuracy(
    results: pd.DataFrame,
    prop_name: str,
    output_dir: Path,
) -> None:
    """
    Plots rolling RMSE over the backtest period.

    Shows whether our model improves over the season (accumulates data)
    or degrades (regime changes). A flat or improving line is healthy.
    A degrading line suggests overfitting to early-season patterns.

    Args:
        results: Backtest results DataFrame
        prop_name: Name for chart title
        output_dir: Directory to save the plot
    """
    if results.empty or len(results) < 20:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    results = results.sort_values("game_date").copy()
    results["squared_error"] = (results["actual"] - results["prediction"]) ** 2
    results["baseline_squared_error"] = (results["actual"] - results["baseline_prediction"]) ** 2

    # Rolling 30-game RMSE
    window = 30
    results["rolling_rmse"] = (
        results["squared_error"].rolling(window, min_periods=10).mean().apply(np.sqrt)
    )
    results["rolling_baseline_rmse"] = (
        results["baseline_squared_error"].rolling(window, min_periods=10).mean().apply(np.sqrt)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"PropEdge Backtest — {prop_name}", fontsize=14, fontweight="bold")

    # Plot 1: Rolling RMSE comparison
    ax1 = axes[0]
    ax1.plot(results["game_date"], results["rolling_rmse"],
             label="PropEdge Model", color="#2196F3", linewidth=2)
    ax1.plot(results["game_date"], results["rolling_baseline_rmse"],
             label="Baseline (rolling avg)", color="#FF5722", linewidth=2, linestyle="--")
    ax1.set_title(f"Rolling {window}-Game RMSE")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("RMSE")
    ax1.legend()
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Edge distribution
    ax2 = axes[1]
    flagged = results[results["flagged_as_value"]]
    unflagged = results[~results["flagged_as_value"]]

    if len(flagged) > 10:
        ax2.hist(flagged["edge_vs_50pct"], bins=20, alpha=0.7,
                 color="#4CAF50", label=f"Flagged (n={len(flagged)})")
    if len(unflagged) > 10:
        ax2.hist(unflagged["edge_vs_50pct"], bins=20, alpha=0.5,
                 color="#9E9E9E", label=f"Not flagged (n={len(unflagged)})")

    ax2.axvline(0.05, color="#F44336", linestyle="--", label="5% threshold")
    ax2.set_title("Edge Distribution")
    ax2.set_xlabel("Edge (our prob − 50%)")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    slug = prop_name.lower().replace(" ", "_")
    out_path = output_dir / f"backtest_{slug}.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    log.info(f"  Plot saved → {out_path}")


def plot_model_comparison(all_metrics: list[dict], output_dir: Path) -> None:
    """
    Creates a summary comparison chart across all prop types.

    Args:
        all_metrics: List of metric dicts from compute_backtest_metrics()
        output_dir: Directory to save the plot
    """
    if not all_metrics:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(all_metrics)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("PropEdge Model Performance Summary", fontsize=14, fontweight="bold")

    props = metrics_df["prop"].tolist()
    x = np.arange(len(props))
    width = 0.35

    # RMSE comparison
    ax1 = axes[0]
    ax1.bar(x - width/2, metrics_df["model_rmse"], width, label="PropEdge", color="#2196F3")
    ax1.bar(x + width/2, metrics_df["baseline_rmse"], width, label="Baseline", color="#FF5722", alpha=0.7)
    ax1.set_title("RMSE by Prop Type")
    ax1.set_xticks(x)
    ax1.set_xticklabels(props, rotation=45, ha="right")
    ax1.set_ylabel("RMSE")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    # % improvement over baseline
    ax2 = axes[1]
    colors = ["#4CAF50" if v > 0 else "#F44336" for v in metrics_df["pct_rmse_improvement"]]
    ax2.bar(props, metrics_df["pct_rmse_improvement"], color=colors)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("% RMSE Improvement over Baseline")
    ax2.set_xticklabels(props, rotation=45, ha="right")
    ax2.set_ylabel("% Improvement")
    ax2.grid(True, alpha=0.3, axis="y")

    # Edge hit rate
    ax3 = axes[2]
    ax3.bar(props, metrics_df["edge_hit_rate"], color="#9C27B0")
    ax3.axhline(0.5, color="black", linewidth=1, linestyle="--", label="Random (50%)")
    ax3.set_title("Edge Hit Rate (Value Bets)")
    ax3.set_xticklabels(props, rotation=45, ha="right")
    ax3.set_ylabel("Hit Rate")
    ax3.set_ylim(0, 1)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = output_dir / "model_comparison_summary.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    log.info(f"  Summary plot → {out_path}")


def main() -> None:
    """Entry point: run full historical backtest across all NBA prop types."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    log.info("PropEdge Backtesting starting...")
    log.info(f"Training period: up to {TRAIN_END_SEASON}")
    log.info(f"Test period: {TEST_SEASONS}")

    try:
        df = load_gamelog_data()
    except FileNotFoundError as e:
        log.error(str(e))
        return

    all_metrics = []
    all_results = []

    for prop_type, config in BACKTEST_FEATURES.items():
        log.info(f"\n{'─'*50}")
        log.info(f"Backtesting: {prop_type}")

        results = simulate_rolling_window_predictions(df, config)

        if results.empty:
            log.warning(f"  No results for {prop_type}")
            continue

        results["prop_type"] = prop_type
        all_results.append(results)

        metrics = compute_backtest_metrics(results, prop_type)
        if metrics:
            all_metrics.append(metrics)
            log.info(f"  Model RMSE:    {metrics['model_rmse']:.3f}")
            log.info(f"  Baseline RMSE: {metrics['baseline_rmse']:.3f}")
            log.info(f"  Improvement:   {metrics['pct_rmse_improvement']:.1f}%")
            log.info(f"  Edge hit rate: {metrics['edge_hit_rate']:.1%}")
            log.info(f"  Coverage 80%:  {metrics['coverage_80pct']:.1%}")

        plot_cumulative_accuracy(results, prop_type, PLOTS_DIR)

    # Save combined results
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(RESULTS_DIR / "backtest_results.csv", index=False)
        log.info(f"\n✓ Backtest results saved → {RESULTS_DIR}/backtest_results.csv")

    # Generate comparison plot
    if all_metrics:
        plot_model_comparison(all_metrics, PLOTS_DIR)

    # Print summary table
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        print(f"\n{'='*75}")
        print("BACKTEST SUMMARY — PropEdge vs Baseline")
        print(f"{'='*75}")
        print(f"{'PROP':<20} {'M.RMSE':>8} {'B.RMSE':>8} {'IMP%':>7} "
              f"{'EDGE HIT':>10} {'80% COV':>8}")
        print("─" * 75)

        for _, row in metrics_df.iterrows():
            print(
                f"{row['prop']:<20} "
                f"{row['model_rmse']:>8.3f} "
                f"{row['baseline_rmse']:>8.3f} "
                f"{row['pct_rmse_improvement']:>6.1f}% "
                f"{row['edge_hit_rate']:>10.1%} "
                f"{row['coverage_80pct']:>8.1%}"
            )

        print(f"\n{'='*75}")
        print("\n⚠️  BACKTESTING LIMITATIONS:")
        print("  1. Uses synthetic 'book lines' (rolling avg), not real historical lines")
        print("  2. No line movement or closing line value comparison")
        print("  3. DNP games excluded — survivorship bias exists")
        print("  4. True profitability requires real historical odds data (paid source)")
        print("  5. Walk-forward RMSE is the honest metric; use it for model comparison only")


if __name__ == "__main__":
    main()
