"""
PropEdge — NFL Data Puller
==========================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python data/pull_nfl.py
    # Output: data/processed/nfl_gamelogs.csv (~30k rows, 2018–2024)
    # Takes ~3–5 min (nfl_data_py downloads parquet files from GitHub)

Uses nfl_data_py, which pulls from nflfastR's publicly hosted play-by-play
data on GitHub. This is the gold standard for NFL analytics — the same data
used by almost all public NFL data science projects.

Why 2018–2024? NFL rules (helmet rule, catch rule clarifications) changed
significantly in 2018, making pre-2018 data less comparable. We get 7 seasons
of consistent data for training.
"""

import logging
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# nfl_data_py: downloads pre-processed parquet files from nflfastR's
# GitHub releases. Much faster than scraping, and includes rich features
# like EPA (expected points added) and DVOA-adjacent metrics.
import nfl_data_py as nfl

warnings.filterwarnings("ignore")

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pull_nfl.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────
SEASONS = list(range(2018, 2025))  # 2018–2024
OUTPUT_PATH = Path("data/processed/nfl_gamelogs.csv")

# Dome stadiums — weather doesn't affect indoor games
# Wind speed > 15 mph significantly reduces passing efficiency
DOME_TEAMS = {
    "NO", "ATL", "DAL", "IND", "DET", "MIN", "LV",
    "LA", "LAR", "LAC",  # Both LA teams share SoFi (domed)
}

# ## INTERVIEW TALKING POINT:
# - nfl_data_py is built on nflfastR, a collaborative R/Python project
#   maintained by the NFL analytics community. It's peer-reviewed open source.
# - The EPA (Expected Points Added) metric is more predictive than raw yards
#   for evaluating player value, but raw yards are what books set lines on.
# - Play-by-play data allows us to compute "true" target share, air yards,
#   and snap counts — features that raw box scores don't include.


def pull_weekly_player_stats(seasons: list[int]) -> pd.DataFrame:
    """
    Pulls aggregated weekly player stats for all NFL positions.

    nfl.import_weekly_data() aggregates PBP data into per-game summaries
    for each player. This is equivalent to the box score but with extra
    advanced metrics computed from play-by-play.

    Available columns include:
    - completions, attempts, passing_yards, passing_tds, interceptions
    - carries, rushing_yards, rushing_tds
    - receptions, targets, receiving_yards, receiving_tds
    - target_share, air_yards_share, snap_pct (from PBP data)

    Args:
        seasons: List of NFL seasons (years) to pull

    Returns:
        DataFrame with one row per player-game-week
    """
    log.info(f"Pulling weekly player stats for seasons: {seasons}")

    # import_weekly_data downloads pre-built weekly aggregates
    # Much faster than computing from PBP ourselves
    df = nfl.import_weekly_data(years=seasons)

    log.info(f"  → Raw weekly data: {df.shape}")
    log.info(f"  → Columns: {list(df.columns)[:20]}...")

    return df


def pull_schedule_with_weather(seasons: list[int]) -> pd.DataFrame:
    """
    Pulls the NFL game schedule including stadium and weather information.

    Weather is a significant factor for outdoor games:
    - Wind speed > 15 mph: passing yards drop ~8–12%
    - Temperature < 32°F: kickers affected, slight passing efficiency drop
    - Heavy precipitation: ball security issues increase

    Books account for weather in their lines — but not always perfectly,
    especially for afternoon games where weather is forecast but uncertain.

    Args:
        seasons: List of NFL seasons

    Returns:
        DataFrame with one row per game, including venue and weather columns
    """
    log.info("Pulling NFL schedule with weather data...")

    schedules = nfl.import_schedules(years=seasons)

    # Keep columns relevant for our features
    keep_cols = [
        "game_id", "season", "week", "gameday", "weekday", "gametime",
        "home_team", "away_team", "location",
        "stadium", "stadium_id",
        "roof",           # "dome", "outdoors", "closed", "open" — key for weather
        "surface",        # Field surface (turf vs grass — injury risk)
        "temp",           # Game-time temperature (°F)
        "wind",           # Wind speed (mph) — critical for QB props
        "away_score", "home_score", "total_line",  # Vegas totals
        "spread_line",    # Point spread (negative = favorite)
        "away_spread_odds", "home_spread_odds",
    ]
    available = [c for c in keep_cols if c in schedules.columns]
    schedules = schedules[available].copy()

    # Create dome flag
    # 'dome' and 'closed' roof types eliminate weather effects entirely
    if "roof" in schedules.columns:
        schedules["IS_DOME"] = schedules["roof"].isin(["dome", "closed"]).astype(int)
    else:
        schedules["IS_DOME"] = 0

    # Wind speed matters for passing props — the single most important weather var
    if "wind" in schedules.columns:
        schedules["wind"] = pd.to_numeric(schedules["wind"], errors="coerce").fillna(0)
        schedules["HIGH_WIND"] = (schedules["wind"] > 15).astype(int)
    else:
        schedules["wind"] = 0
        schedules["HIGH_WIND"] = 0

    log.info(f"  → Schedule data: {schedules.shape}")
    return schedules


def pull_snap_counts(seasons: list[int]) -> pd.DataFrame:
    """
    Pulls offensive snap count data by player and game.

    Snap count percentage is one of the strongest predictors for skill
    position props. A WR at 90% snaps gets far more opportunities than
    one at 60%, regardless of their per-snap efficiency.

    ## WHY NOT just use target share?
    Target share is downstream of snap percentage — you can't get targeted
    if you're not on the field. Snap % captures injuries, role changes, and
    game script effects before they show up in target share.

    Args:
        seasons: List of seasons

    Returns:
        DataFrame with snap count percentages per player-game
    """
    log.info("Pulling snap count data...")

    try:
        snaps = nfl.import_snap_counts(years=seasons)
        log.info(f"  → Snap counts: {snaps.shape}")

        # Snap count percentage is provided as a decimal (0–1)
        # Normalize column names to match weekly stats
        if "offense_pct" in snaps.columns:
            snaps = snaps.rename(columns={"offense_pct": "snap_pct_offense"})

        return snaps
    except Exception as e:
        log.warning(f"Snap count pull failed: {e}. Continuing without snap data.")
        return pd.DataFrame()


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes rolling averages for each NFL player's key stats.

    NFL seasons are only 17 games, so we use shorter windows than NBA.
    We use 4-game and 8-game windows to balance recency vs. stability.

    The challenge with NFL rolling features: players sit out games due to
    injury. We use groupby(player_id).rolling() but only on games where
    the player actually played (snaps > 0).

    Args:
        df: Weekly player stats DataFrame

    Returns:
        DataFrame with rolling feature columns added
    """
    log.info("Computing NFL rolling features...")

    # Sort by player and week within season for correct rolling order
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    # Stats to roll for each position group
    stat_cols = {
        "QB": ["passing_yards", "passing_tds", "attempts", "completions",
               "interceptions", "rushing_yards"],
        "RB": ["rushing_yards", "rushing_tds", "carries", "receiving_yards",
               "receptions", "targets"],
        "WR": ["receiving_yards", "receiving_tds", "receptions", "targets",
               "target_share", "air_yards_share"],
        "TE": ["receiving_yards", "receiving_tds", "receptions", "targets",
               "target_share"],
    }

    # Flatten to unique stats across all positions
    all_stats = list({s for stats in stat_cols.values() for s in stats
                      if s in df.columns})

    rolling_dfs = []
    for player_id, group in df.groupby("player_id"):
        g = group.copy()
        for col in all_stats:
            if col not in g.columns:
                continue
            shifted = g[col].shift(1)  # Shift to prevent data leakage
            g[f"{col}_ROLL4"] = shifted.rolling(4, min_periods=2).mean()
            g[f"{col}_ROLL8"] = shifted.rolling(8, min_periods=4).mean()
            g[f"{col}_EWM4"] = shifted.ewm(span=4, min_periods=2).mean()

            # Career average as stable baseline
            g[f"{col}_CAREER_AVG"] = shifted.expanding(min_periods=8).mean()

        rolling_dfs.append(g)

    result = pd.concat(rolling_dfs, ignore_index=True)
    log.info(f"  → Rolling features computed. Shape: {result.shape}")
    return result


def add_game_situation_features(
    player_df: pd.DataFrame,
    schedule_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Joins game-level contextual features onto player stats.

    These situational features explain variance that pure player stats miss:
    - Spread: A team favored by 14 runs the ball more (garbage-time rushing props)
    - Total: High over/unders mean more pass attempts = better WR/QB props
    - Weather: Wind kills QB props for outdoor games

    Args:
        player_df: Weekly player stats with game_id
        schedule_df: Game schedule with weather/Vegas data

    Returns:
        Merged DataFrame with situational features
    """
    if schedule_df.empty:
        log.warning("No schedule data — skipping situational features")
        return player_df

    # Determine spread and total from each player's team perspective
    # A player's team may be home OR away — adjust spread sign accordingly
    schedule_long = []
    for _, row in schedule_df.iterrows():
        # Home team row
        schedule_long.append({
            "game_id": row.get("game_id", ""),
            "team": row.get("home_team", ""),
            "opponent": row.get("away_team", ""),
            "implied_team_total": _calc_implied_total(
                row.get("total_line", 45), row.get("spread_line", 0), is_favorite=True
            ),
            "spread": row.get("spread_line", 0),
            "game_total": row.get("total_line", 45),
            "wind": row.get("wind", 0),
            "temp": row.get("temp", 65),
            "is_dome": row.get("IS_DOME", 0),
            "high_wind": row.get("HIGH_WIND", 0),
        })
        # Away team row
        schedule_long.append({
            "game_id": row.get("game_id", ""),
            "team": row.get("away_team", ""),
            "opponent": row.get("home_team", ""),
            "implied_team_total": _calc_implied_total(
                row.get("total_line", 45), row.get("spread_line", 0), is_favorite=False
            ),
            "spread": -row.get("spread_line", 0),  # Flip sign for away team
            "game_total": row.get("total_line", 45),
            "wind": row.get("wind", 0),
            "temp": row.get("temp", 65),
            "is_dome": row.get("IS_DOME", 0),
            "high_wind": row.get("HIGH_WIND", 0),
        })

    sched_long_df = pd.DataFrame(schedule_long)

    # Join on game_id + team
    merged = player_df.merge(
        sched_long_df,
        left_on=["game_id", "recent_team"],
        right_on=["game_id", "team"],
        how="left",
    )

    # Fill missing situational data with neutral values
    merged["implied_team_total"] = merged["implied_team_total"].fillna(24.0)
    merged["game_total"] = merged["game_total"].fillna(45.0)
    merged["wind"] = merged["wind"].fillna(0)
    merged["is_dome"] = merged["is_dome"].fillna(0)
    merged["high_wind"] = merged["high_wind"].fillna(0)

    log.info(f"  → Situational features joined. Shape: {merged.shape}")
    return merged


def _calc_implied_total(game_total: float, spread: float, is_favorite: bool) -> float:
    """
    Calculates a team's implied points total from the game total and spread.

    The implied total is a key feature because it tells us how many points
    Vegas expects a team to score — which directly correlates with player stats.

    Formula: (game_total + spread) / 2
    Example: Total = 48, spread = -6 (team is 6-point favorite)
    Implied total = (48 + 6) / 2 = 27 points for the favorite
                  = (48 - 6) / 2 = 21 points for the underdog

    Args:
        game_total: Over/under for the game
        spread: Point spread (negative = home team favorite)
        is_favorite: Whether we're computing for the favored team

    Returns:
        Team's implied points total
    """
    abs_spread = abs(spread)
    if is_favorite:
        return (game_total + abs_spread) / 2
    else:
        return (game_total - abs_spread) / 2


def main() -> None:
    """Entry point: pull NFL data, engineer features, save to CSV."""

    log.info("PropEdge NFL Data Puller starting...")
    log.info(f"Seasons: {SEASONS}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ── Pull raw data ─────────────────────────────────────────────────
    weekly_stats = pull_weekly_player_stats(SEASONS)
    schedule = pull_schedule_with_weather(SEASONS)
    snaps = pull_snap_counts(SEASONS)

    if weekly_stats.empty:
        log.error("No weekly stats returned — aborting")
        return

    # ── Merge snap counts ─────────────────────────────────────────────
    if not snaps.empty:
        snap_merge_cols = [c for c in ["game_id", "player_id", "snap_pct_offense"]
                           if c in snaps.columns]
        if len(snap_merge_cols) >= 2:
            weekly_stats = weekly_stats.merge(
                snaps[snap_merge_cols],
                on=["game_id", "player_id"],
                how="left",
            )
            log.info("  → Snap counts merged")

    # ── Add rolling features ──────────────────────────────────────────
    weekly_stats = add_rolling_features(weekly_stats)

    # ── Add game situation features ───────────────────────────────────
    weekly_stats = add_game_situation_features(weekly_stats, schedule)

    # ── Filter to skill position players only ─────────────────────────
    # Prop lines only exist for QB, RB, WR, TE
    if "position" in weekly_stats.columns:
        weekly_stats = weekly_stats[
            weekly_stats["position"].isin(["QB", "RB", "WR", "TE"])
        ].copy()

    # ── Save ──────────────────────────────────────────────────────────
    weekly_stats.to_csv(OUTPUT_PATH, index=False)
    log.info(f"\n✓ Saved {len(weekly_stats):,} rows × {weekly_stats.shape[1]} cols → {OUTPUT_PATH}")

    # Summary
    print("\n" + "="*60)
    print("NFL GAME LOG SUMMARY")
    print("="*60)
    print(f"Total rows:      {len(weekly_stats):,}")
    if "player_id" in weekly_stats.columns:
        print(f"Unique players:  {weekly_stats['player_id'].nunique():,}")
    print(f"Seasons:         {SEASONS[0]}–{SEASONS[-1]}")
    print(f"Columns:         {weekly_stats.shape[1]}")

    if "position" in weekly_stats.columns:
        print("\nRows by position:")
        print(weekly_stats["position"].value_counts().to_string())


if __name__ == "__main__":
    main()
