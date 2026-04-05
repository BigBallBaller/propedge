"""
PropEdge — NFL Feature Engineering
=====================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python features/nfl_features.py
    # Input:  data/processed/nfl_gamelogs.csv
    # Output: data/processed/nfl_features_{prop_type}.csv (one per prop)

NFL feature engineering is fundamentally different from NBA for two reasons:
1. Only 17 regular-season games — much less data per player per season
2. Heavy game-script dependency — leads/deficits strongly affect play-calling

The most important insight for NFL props: implied team totals and point spreads
are the strongest predictors of position-level prop outcomes because they
directly encode how Vegas expects the game to be played (run vs. pass heavy).
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

INPUT_PATH = Path("data/processed/nfl_gamelogs.csv")
OUTPUT_DIR = Path("data/processed")

# ── Feature sets by prop type ─────────────────────────────────────────────
PASSING_YARDS_FEATURES = {
    # Recent performance
    "passing_yards_ROLL4": "4-game rolling passing yards avg. NFL short windows matter more than NBA.",
    "passing_yards_ROLL8": "8-game rolling (half-season) passing yards avg.",
    "passing_yards_EWM4": "Exponentially weighted 4-game passing avg.",
    "attempts_ROLL4": "Rolling pass attempts. Volume drives yards — a QB throwing 45x will out-yard one throwing 28x.",
    "completions_ROLL4": "Rolling completion rate proxy. Efficient QBs sustain drives = more cumulative yards.",

    # Game situation — THE most important features for QB props
    "implied_team_total": "Vegas-implied team total. High totals = more expected pass plays. Strongest single feature.",
    "spread": "Point spread. Teams down big pass more (garbage time). Teams up big run more. Classic game-script effect.",
    "game_total": "Over/under for the whole game. High-totals games involve more passing by both teams.",

    # Weather — uniquely important for outdoor QB props
    "wind": "Wind speed in mph. At >15mph, passing efficiency drops significantly. At >25mph, it collapses.",
    "high_wind": "Flag: wind > 15mph. Clean binary feature for extreme weather conditions.",
    "is_dome": "Dome flag. Eliminates all weather effects — dome QBs have lower variance on prop bets.",

    # Opponent quality
    # ## WHY use DVOA? It's opponent-adjusted, unlike raw yards allowed.
    # A team allowing 280 pass yards vs. elite offenses is actually a
    # good defense. DVOA adjusts for strength of schedule.
    "snap_pct_offense": "QB snap percentage. A starting QB is at ~100%, but injuries lower this mid-season.",
}

RUSHING_YARDS_FEATURES = {
    "rushing_yards_ROLL4": "4-game rolling rushing yards avg.",
    "rushing_yards_ROLL8": "8-game rolling rushing yards (half-season).",
    "rushing_yards_EWM4": "Exponentially weighted 4-game rushing avg.",
    "carries_ROLL4": "Rolling carries avg. Carries are the #1 predictor of rushing yards.",
    "carries_ROLL8": "8-game rolling carries. More stable volume metric.",

    "implied_team_total": "Team implied total. Low totals = more run-heavy game script.",
    "spread": "Spread. Teams favored by 7+ run more in 4th quarter to run clock. Massive effect.",
    "game_total": "Game total. Low-total games favor running the ball.",

    # Situational
    "snap_pct_offense": "Offensive snap percentage for RBs. Platoon situations kill prop value.",
    "is_dome": "Dome flag. Less relevant for rushing than passing.",
    "high_wind": "High wind flag. Wind may actually slightly HELP running games (teams avoid passing).",
}

RECEIVING_YARDS_FEATURES = {
    "receiving_yards_ROLL4": "4-game rolling receiving yards avg.",
    "receiving_yards_ROLL8": "8-game rolling receiving yards.",
    "receiving_yards_EWM4": "Exponentially weighted 4-game receiving avg.",
    "receptions_ROLL4": "Rolling receptions avg. Volume proxy for the PPR era.",
    "targets_ROLL4": "Rolling targets avg. Targets drive everything — you can't catch what isn't thrown to you.",
    "target_share_ROLL4": "Rolling target share. What % of team's targets does this player get? Key efficiency metric.",
    "air_yards_share": "Air yards share. How much of the team's downfield passing is directed at this receiver?",

    # Game situation
    "implied_team_total": "Team implied total. More expected points = more pass plays = more opportunities.",
    "spread": "Spread. Teams trailing throw more short passes (higher catch rate) vs. go for big plays.",
    "game_total": "Game total. High-total games are more pass-heavy overall.",

    "snap_pct_offense": "Snap percentage. WRs at <70% snap pct rarely hit receiving yard props.",
    "wind": "Wind speed. Strong wind hurts downfield routes, pushes WRs toward shorter options.",
    "is_dome": "Dome flag. Indoor receivers have lower weather variance.",
    "high_wind": "High wind flag. Reduces air yards — affects deep WRs more than slot/TE.",
}

ALL_FEATURE_SETS = {
    "passing_yards": PASSING_YARDS_FEATURES,
    "rushing_yards": RUSHING_YARDS_FEATURES,
    "receiving_yards": RECEIVING_YARDS_FEATURES,
}

TARGET_COLS = {
    "passing_yards": "passing_yards",
    "rushing_yards": "rushing_yards",
    "receiving_yards": "receiving_yards",
}

POSITION_FILTERS = {
    "passing_yards": ["QB"],
    "rushing_yards": ["RB", "QB"],  # Dual-threat QBs have rushing props too
    "receiving_yards": ["WR", "TE", "RB"],  # All pass-catchers
}


def explain_features(prop_type: str = "passing_yards") -> None:
    """
    Prints a human-readable explanation of each NFL feature.

    Args:
        prop_type: One of "passing_yards", "rushing_yards", "receiving_yards"
    """
    feature_set = ALL_FEATURE_SETS.get(prop_type, PASSING_YARDS_FEATURES)

    print(f"\n{'='*65}")
    print(f"FEATURE EXPLANATIONS — NFL {prop_type.upper()} PROPS")
    print(f"{'='*65}")

    for i, (feature, explanation) in enumerate(feature_set.items(), 1):
        print(f"\n[{i:02d}] {feature}")
        print(f"     {explanation}")

    print(f"\nTotal features for {prop_type}: {len(feature_set)}")


def load_gamelogs() -> pd.DataFrame:
    """
    Loads NFL game log data from pull_nfl.py output.

    Returns:
        DataFrame with weekly player stats and context features
    """
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"NFL game log not found at {INPUT_PATH}.\n"
            "Run: python data/pull_nfl.py"
        )

    df = pd.read_csv(INPUT_PATH, low_memory=False)
    log.info(f"Loaded NFL game logs: {df.shape}")
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    prop_type: str,
    min_games: int = 8,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Constructs the feature matrix for a given NFL prop type.

    NFL-specific considerations:
    - Minimum games reduced to 8 (vs 15 for NBA) due to shorter seasons
    - Position filtering is critical — passing features only apply to QBs
    - Snap count filtering is more important than in NBA (heavy platoon use)

    ## WHY TimeSeriesSplit instead of random split?
    NFL seasons have STRONG temporal structure — teams change schemes,
    players develop, injuries alter rosters. A random split would allow
    data from Week 14 to train a model predicting Week 3 outcomes,
    which is backwards in time. TimeSeriesSplit ensures we always
    train on the PAST and predict the FUTURE.

    Args:
        df: NFL weekly stats DataFrame
        prop_type: One of "passing_yards", "rushing_yards", "receiving_yards"
        min_games: Minimum games per player to include

    Returns:
        Tuple of (X DataFrame with features + metadata, y Series with target)
    """
    feature_set = ALL_FEATURE_SETS.get(prop_type)
    target_col = TARGET_COLS.get(prop_type)
    position_filter = POSITION_FILTERS.get(prop_type, [])

    if feature_set is None:
        raise ValueError(f"Unknown prop_type: {prop_type}")

    log.info(f"\nBuilding {prop_type} feature matrix...")

    # Position filter
    if position_filter and "position" in df.columns:
        df_pos = df[df["position"].isin(position_filter)].copy()
        log.info(f"  Position filter ({position_filter}): {len(df_pos)} rows")
    else:
        df_pos = df.copy()

    # Filter to players with enough games
    if "player_id" in df_pos.columns:
        game_counts = df_pos.groupby("player_id")["week"].count()
        valid = game_counts[game_counts >= min_games].index
        df_pos = df_pos[df_pos["player_id"].isin(valid)].copy()
        log.info(f"  Players with >= {min_games} games: {len(valid)}")

    # Get available features
    available = [f for f in feature_set.keys() if f in df_pos.columns]
    missing = [f for f in feature_set.keys() if f not in df_pos.columns]

    if missing:
        log.warning(f"  Missing features: {missing}")

    if not available:
        log.error("  No features available — check that pull_nfl.py ran successfully")
        return pd.DataFrame(), pd.Series(dtype=float)

    if target_col not in df_pos.columns:
        log.error(f"  Target column '{target_col}' not in DataFrame")
        return pd.DataFrame(), pd.Series(dtype=float)

    # Build metadata columns for tracking
    meta_cols = [
        c for c in ["player_id", "player_display_name", "season", "week",
                     "recent_team", "opponent", "position"]
        if c in df_pos.columns
    ]

    full_cols = meta_cols + available + [target_col]
    matrix = df_pos[[c for c in full_cols if c in df_pos.columns]].copy()

    # Drop NaN features
    before = len(matrix)
    matrix = matrix.dropna(subset=available + [target_col])
    after = len(matrix)
    log.info(f"  Dropped {before - after} NaN rows ({after} remain)")

    # Filter extreme outliers (6+ standard deviations from mean)
    # These are often data errors — not real 600-yard games
    target_values = matrix[target_col]
    z_scores = (target_values - target_values.mean()) / target_values.std()
    matrix = matrix[z_scores.abs() < 6].copy()
    log.info(f"  After outlier filter: {len(matrix)} rows")

    X = matrix[available + meta_cols].copy()
    y = matrix[target_col].copy()

    log.info(f"  Final: {X.shape[0]} rows × {len(available)} features")
    log.info(f"  Target '{target_col}': "
             f"mean={y.mean():.1f}, std={y.std():.1f}, "
             f"min={y.min():.0f}, max={y.max():.0f}")

    return X, y


def save_feature_matrices(df: pd.DataFrame) -> None:
    """
    Builds and saves feature matrices for all three NFL prop types.

    Args:
        df: Full NFL game log DataFrame
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for prop_type in ALL_FEATURE_SETS.keys():
        try:
            X, y = build_feature_matrix(df, prop_type)
            if X.empty:
                log.warning(f"  Skipping {prop_type} — empty feature matrix")
                continue
            output_path = OUTPUT_DIR / f"nfl_features_{prop_type}.csv"
            full = X.copy()
            full[f"TARGET_{prop_type.upper()}"] = y.values
            full.to_csv(output_path, index=False)
            log.info(f"  ✓ Saved {prop_type}: {full.shape} → {output_path}")
        except Exception as e:
            log.error(f"  ✗ Failed to build {prop_type} features: {e}")


def main() -> None:
    """Entry point: load NFL data, engineer features, save feature matrices."""

    log.info("PropEdge NFL Feature Engineering starting...")

    for prop_type in ALL_FEATURE_SETS.keys():
        explain_features(prop_type)

    try:
        df = load_gamelogs()
    except FileNotFoundError as e:
        log.error(str(e))
        return

    log.info("\nBuilding all NFL feature matrices...")
    save_feature_matrices(df)

    log.info("\n✓ NFL feature engineering complete")
    log.info(f"  Files saved to: {OUTPUT_DIR}")
    log.info("  Next step: python models/nfl_passing_yards_model.py")


if __name__ == "__main__":
    main()
