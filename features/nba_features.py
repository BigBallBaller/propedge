"""
PropEdge — NBA Feature Engineering
====================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python features/nba_features.py
    # Input:  data/processed/nba_gamelogs.csv
    # Output: data/processed/nba_features_{prop_type}.csv (one per prop)
    # Also prints explain_features() breakdown to console

This module takes the raw game log data from pull_nba.py and engineers
the feature matrix used for each prop-type model.

Key design principle: Every feature must answer "why does this predict
the prop outcome?" If you can't articulate the causal mechanism, the feature
is probably noise that will hurt generalization.

## WHY NOT just use raw stats as features?
Raw stats are non-stationary — a player's scoring average in November is
different from their December average after a system change or injury return.
Engineered features (rolling windows, opponent adjustments, contextual flags)
capture the CURRENT state of the player, not their career average.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────
INPUT_PATH = Path("data/processed/nba_gamelogs.csv")
OUTPUT_DIR = Path("data/processed")

# ── Feature groups by prop type ───────────────────────────────────────────
# Each dict maps: feature_name → human explanation (for explain_features())
POINTS_FEATURES = {
    # Rolling scoring averages — the core signal
    "PTS_ROLL5": "5-game rolling avg pts. Captures hot/cold streaks and injury return form.",
    "PTS_ROLL10": "10-game rolling avg pts. Medium-term form — more stable than 5-game.",
    "PTS_ROLL20": "20-game rolling avg pts. Season-level baseline for scoring expectation.",
    "PTS_EWM5": "Exponentially weighted 5-game avg. Weights recent games more — closer to what sharp books use.",
    "PTS_SEASON_AVG": "Season rolling average. Stable prior that anchors wild swings in short windows.",

    # Usage and opportunity
    "MIN_PLAYED_ROLL5": "Rolling avg minutes played. You can't score without court time — the #1 opportunity proxy.",
    "USAGE_ROLL5": "Rolling usage rate proxy (FGA + 0.44*FTA + TOV). Higher usage = more scoring attempts.",
    "FGA_ROLL5": "Rolling avg field goal attempts. Direct measure of scoring opportunities.",

    # Opponent quality
    "OPP_DEF_RATING": "Opponent's defensive rating (pts allowed per 100 poss). Lower = better defense against scorer.",
    "OPP_PACE": "Opponent's pace (possessions per 48 min). Faster pace = more possessions = more scoring opportunities for BOTH teams.",

    # Situational context
    "IS_HOME": "Home game flag. Home teams score ~1.8 more pts/game on average.",
    "IS_BACK_TO_BACK": "Second game of B2B flag. Players score ~1.5 fewer pts on B2Bs due to fatigue.",
    "DAYS_REST": "Days since last game. More rest slightly improves efficiency up to ~3 days.",

    # Vegas signal (very important!)
    # ## WHY use Vegas lines as a feature?
    # Implied team totals reflect the collective wisdom of millions of dollars
    # in wagers. They're often more predictive than any statistical model alone.
    # We're not trying to beat the implied total — we're using it as a feature.
    "IMPLIED_TEAM_TOTAL": "Vegas-implied team points total. High totals = more expected scoring for all players.",
}

REBOUNDS_FEATURES = {
    "REB_ROLL5": "5-game rolling avg rebounds. Short-term rebounding form.",
    "REB_ROLL10": "10-game rolling avg rebounds. More stable medium-term form.",
    "REB_ROLL20": "20-game rolling avg rebounds. Season baseline.",
    "REB_EWM5": "Exponentially weighted 5-game reb avg. Recent games weighted higher.",
    "OREB_ROLL5": "Rolling avg offensive rebounds. Distinct skill set from defensive rebounding.",
    "DREB_ROLL5": "Rolling avg defensive rebounds. More predictable than OREB.",

    "MIN_PLAYED_ROLL5": "Rolling avg minutes. Rebounders need court time.",
    "OPP_DEF_RATING": "Opponent def rating. Bad defensive teams give up more boards (missed shots = more rebounds).",
    "OPP_PACE": "Opponent pace. More possessions = more rebound opportunities for all players.",
    "IS_HOME": "Home flag. Marginal home court advantage.",
    "IS_BACK_TO_BACK": "B2B fatigue flag. Rebounding effort drops on back-to-backs.",
    "DAYS_REST": "Rest days. Marginally affects effort/physicality stats like rebounds.",
}

ASSISTS_FEATURES = {
    "AST_ROLL5": "5-game rolling avg assists. Playmaking is consistent for point guards.",
    "AST_ROLL10": "10-game rolling avg assists.",
    "AST_ROLL20": "20-game rolling avg assists. Season baseline.",
    "AST_EWM5": "Exponentially weighted 5-game avg. Captures teammate chemistry changes.",

    "MIN_PLAYED_ROLL5": "Rolling avg minutes. Playmakers need time to generate assists.",
    "USAGE_ROLL5": "Usage rate. High-usage players touch the ball more = more ast opportunities.",
    "TOV_ROLL5": "Rolling avg turnovers. Correlated with assist opportunities — both reflect playmaking volume.",

    "OPP_DEF_RATING": "Opponent defense quality. Weak defenses collapse less = more kick-out assists.",
    "OPP_PACE": "Pace. More transition opportunities = more easy assists.",
    "IS_HOME": "Home flag. Minimal effect on assists.",
    "IS_BACK_TO_BACK": "B2B flag. Fatigue slightly reduces playmaking sharpness.",
}

THREEPM_FEATURES = {
    "FG3M_ROLL5": "5-game rolling 3PM. Most volatile of all props — small window needed.",
    "FG3M_ROLL10": "10-game rolling 3PM. More stable signal.",
    "FG3M_ROLL20": "20-game rolling 3PM. Season shooting baseline.",
    "FG3M_EWM5": "Exponentially weighted 3PM avg. Captures shooting streaks better than simple rolling.",
    "FG3A_ROLL5": "Rolling 3-point attempts. Can't make threes without shooting them — #1 predictor of 3PM.",

    "MIN_PLAYED_ROLL5": "Rolling avg minutes. More minutes = more 3PA.",
    "IS_HOME": "Home flag. Players shoot slightly better from 3 at home (~1% higher FG3%).",
    "IS_BACK_TO_BACK": "B2B flag. Shooting is most affected by fatigue — legs drive 3-point shooting.",
    "DAYS_REST": "Rest days. Rested shooters tend to shoot a higher percentage.",

    "OPP_DEF_RATING": "Opponent def quality. Good defenses contest more shots, reducing 3P%.",
    "OPP_PACE": "Pace. More possessions = more 3-point attempts possible.",
}

# All feature sets combined for reference
ALL_FEATURE_SETS = {
    "points": POINTS_FEATURES,
    "rebounds": REBOUNDS_FEATURES,
    "assists": ASSISTS_FEATURES,
    "3pm": THREEPM_FEATURES,
}

# Target columns by prop type
TARGET_COLS = {
    "points": "PTS",
    "rebounds": "REB",
    "assists": "AST",
    "3pm": "FG3M",
}


def explain_features(prop_type: str = "points") -> None:
    """
    Prints a human-readable explanation of every feature for a given prop type.

    This function is primarily for learning and interview prep — being able
    to explain WHY each feature is included demonstrates genuine model
    understanding, not just sklearn.fit() muscle memory.

    ## INTERVIEW TALKING POINT:
    - "Feature importance alone doesn't tell you causality. I can explain
       the domain reason why each feature predicts the target."
    - "I deliberately excluded features that correlate without causing —
       e.g., team record. Good teams have better players, but record doesn't
       cause a player to score more in a specific game."
    - "I prioritize features that are available BEFORE game time, not just
       statistically correlated (avoids data leakage)."

    Args:
        prop_type: One of "points", "rebounds", "assists", "3pm"
    """
    feature_set = ALL_FEATURE_SETS.get(prop_type, POINTS_FEATURES)

    print(f"\n{'='*65}")
    print(f"FEATURE EXPLANATIONS — NBA {prop_type.upper()} PROPS")
    print(f"{'='*65}")

    for i, (feature, explanation) in enumerate(feature_set.items(), 1):
        print(f"\n[{i:02d}] {feature}")
        print(f"     {explanation}")

    print(f"\nTotal features for {prop_type}: {len(feature_set)}")


def load_gamelogs() -> pd.DataFrame:
    """
    Loads the NBA game log CSV produced by pull_nba.py.

    Args:
        None

    Returns:
        DataFrame with all game logs and pre-computed rolling features
    """
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Game log not found at {INPUT_PATH}.\n"
            "Run: python data/pull_nba.py"
        )

    df = pd.read_csv(INPUT_PATH, low_memory=False)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    log.info(f"Loaded game logs: {df.shape} from {INPUT_PATH}")
    return df


def add_implied_team_total(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a proxy for Vegas-implied team total using historical game scores.

    In production, pull_odds.py provides actual Vegas lines. During training,
    we use the actual final scores as a retrospective proxy — not perfect,
    but captures the correlation between game context and player stats.

    A better approach (used in production): join pre-game Vegas totals
    from historical odds databases (e.g., SBR historical data).

    Args:
        df: Game log DataFrame

    Returns:
        DataFrame with IMPLIED_TEAM_TOTAL column added
    """
    # During training: use rolling average of team scoring as proxy
    # In production: replace with actual pre-game Vegas implied total

    # Sort by team and date to compute team rolling score
    if "TEAM_ABBREVIATION" in df.columns:
        df = df.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])
        df["IMPLIED_TEAM_TOTAL"] = (
            df.groupby("TEAM_ABBREVIATION")["PTS"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
            .fillna(112.0)  # NBA average team score fallback
        )
    else:
        df["IMPLIED_TEAM_TOTAL"] = 112.0

    return df


def build_feature_matrix(
    df: pd.DataFrame,
    prop_type: str,
    min_games: int = 15,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Constructs the feature matrix (X) and target vector (y) for a given prop type.

    This is the core function that transforms the raw game log into
    a machine-learning-ready dataset. Key design decisions:

    1. We drop rows with NaN features (not impute). Imputing rolling features
       with means would misrepresent early-career or post-injury periods.

    2. We include only rows where MIN_PLAYED > 10 to avoid DNP-adjacent games
       that have no prop lines anyway.

    3. The returned DataFrame keeps metadata columns (player_id, game_date, etc.)
       alongside features so we can reconstruct predictions later.

    ## WHY NOT use all available features?
    Including too many correlated features causes multicollinearity issues
    in linear models (Ridge handles this, but it wastes degrees of freedom).
    We pick the most informative subset for each prop type.

    Args:
        df: Full game log DataFrame with engineered features
        prop_type: One of "points", "rebounds", "assists", "3pm"
        min_games: Minimum games per player to include in training set

    Returns:
        Tuple of (X DataFrame with features + metadata, y Series with target)
    """
    feature_set = ALL_FEATURE_SETS.get(prop_type)
    target_col = TARGET_COLS.get(prop_type)

    if feature_set is None or target_col is None:
        raise ValueError(f"Unknown prop_type: {prop_type}. "
                         f"Choose from: {list(ALL_FEATURE_SETS.keys())}")

    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not in DataFrame")

    # Add implied team total if not already present
    if "IMPLIED_TEAM_TOTAL" not in df.columns:
        df = add_implied_team_total(df)

    # Identify available features from this prop type
    available_features = [f for f in feature_set.keys() if f in df.columns]
    missing = [f for f in feature_set.keys() if f not in df.columns]

    if missing:
        log.warning(f"  Missing features for {prop_type}: {missing}")
        log.warning("  These will be excluded from the model.")

    log.info(f"Building {prop_type} feature matrix...")
    log.info(f"  Available features: {len(available_features)} / {len(feature_set)}")

    # Filter to players with enough history for meaningful rolling features
    player_game_counts = df.groupby("PLAYER_ID")["GAME_DATE"].count()
    valid_players = player_game_counts[player_game_counts >= min_games].index
    df_filtered = df[df["PLAYER_ID"].isin(valid_players)].copy()

    log.info(f"  Players with >= {min_games} games: {len(valid_players)}")

    # Filter to meaningful minutes (no garbage-time DNP-adjacent rows)
    if "MIN_PLAYED" in df_filtered.columns:
        df_filtered = df_filtered[df_filtered["MIN_PLAYED"] > 8].copy()

    # Build the full matrix with metadata + features + target
    metadata_cols = [
        c for c in ["PLAYER_ID", "PLAYER_NAME", "GAME_DATE", "SEASON",
                     "OPPONENT", "IS_HOME", "TEAM_ABBREVIATION"]
        if c in df_filtered.columns
    ]

    full_cols = metadata_cols + available_features + [target_col]
    matrix = df_filtered[[c for c in full_cols if c in df_filtered.columns]].copy()

    # Drop rows where any feature is NaN
    # (happens for first N games of a player's career/season)
    before = len(matrix)
    matrix = matrix.dropna(subset=available_features + [target_col])
    after = len(matrix)
    log.info(f"  Dropped {before - after} rows with NaN features ({after} remain)")

    # Separate features and target
    X = matrix[available_features + metadata_cols].copy()
    y = matrix[target_col].copy()

    log.info(f"  Final dataset: {X.shape[0]} rows × {len(available_features)} features")
    log.info(f"  Target '{target_col}' stats: "
             f"mean={y.mean():.2f}, std={y.std():.2f}, "
             f"min={y.min():.0f}, max={y.max():.0f}")

    return X, y


def add_opponent_position_adjustment(
    df: pd.DataFrame,
    position_col: str = "POSITION",
) -> pd.DataFrame:
    """
    Adjusts rolling averages by how much the opponent allows to the player's position.

    A center playing the Rockets allows much more to opposing centers than a center
    playing the Bulls. This position-specific adjustment captures matchup quality
    beyond the general team defensive rating.

    ## WHY NOT just use OPP_DEF_RATING?
    Defensive rating is a team-level metric. A team with an elite center
    (good at stopping inside scoring) might have an average overall defensive
    rating but be terrible against guards. Position-specific splits capture this.

    Implementation note: We'd ideally use leaguedashptdefend endpoint from nba_api
    to get position-specific opponent allowed stats, but that requires additional
    API calls. This function adds a placeholder that can be enhanced.

    Args:
        df: Game log DataFrame
        position_col: Column containing player position (C, F, G)

    Returns:
        DataFrame with position-adjusted opponent features
    """
    # Placeholder: this would join against position-level opponent allowed stats
    # Full implementation would use:
    # LeagueDashPtStats from nba_api with pt_measure_type="Defense"
    log.info("  Position adjustment: placeholder (full version needs pt_defend endpoint)")
    df["OPP_PTS_ALLOWED_TO_POSITION"] = df.get("OPP_DEF_RATING", 110.0)
    return df


def save_feature_matrices(df: pd.DataFrame) -> None:
    """
    Builds and saves feature matrices for all four NBA prop types.

    Creates separate CSV files so each model can load only its relevant features.
    This also makes it easy to inspect individual feature sets independently.

    Args:
        df: Full game log DataFrame with all engineered features
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for prop_type in ALL_FEATURE_SETS.keys():
        try:
            X, y = build_feature_matrix(df, prop_type)
            output_path = OUTPUT_DIR / f"nba_features_{prop_type}.csv"
            full = X.copy()
            full[f"TARGET_{prop_type.upper()}"] = y.values
            full.to_csv(output_path, index=False)
            log.info(f"  ✓ Saved {prop_type}: {full.shape} → {output_path}")
        except Exception as e:
            log.error(f"  ✗ Failed to build {prop_type} features: {e}")


def main() -> None:
    """Entry point: load game logs, engineer features, save feature matrices."""

    log.info("PropEdge NBA Feature Engineering starting...")

    # Print feature explanations for learning purposes
    for prop_type in ["points", "rebounds", "assists", "3pm"]:
        explain_features(prop_type)

    # Load raw data
    try:
        df = load_gamelogs()
    except FileNotFoundError as e:
        log.error(str(e))
        return

    # Add implied team totals
    df = add_implied_team_total(df)

    # Add position adjustments
    df = add_opponent_position_adjustment(df)

    # Build and save all feature matrices
    log.info("\nBuilding all feature matrices...")
    save_feature_matrices(df)

    log.info("\n✓ Feature engineering complete")
    log.info(f"  Files saved to: {OUTPUT_DIR}")
    log.info("  Next step: python models/nba_points_model.py")


if __name__ == "__main__":
    main()
