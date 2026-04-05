"""
PropEdge — NBA Data Puller
==========================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python data/pull_nba.py
    # Output: data/processed/nba_gamelogs.csv (~50k rows, 2020–2025)
    # Takes ~10–15 min due to nba_api rate limiting (0.6s sleep between calls)

Pulls player game logs and contextual features from the official NBA stats API.
The nba_api library wraps the same endpoints NBA.com uses internally — it's
completely free and doesn't require an API key.

Why these seasons? 2020–2025 gives us:
- 5 seasons of data (enough for robust rolling features)
- Post-COVID bubble (players returning to normal conditions)
- Enough games for TimeSeriesSplit cross-validation
"""

import time
import logging
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from tqdm import tqdm

# nba_api endpoints — each wraps a specific NBA.com stats endpoint
from nba_api.stats.endpoints import (
    PlayerGameLog,          # Per-player game-by-game box score stats
    LeagueGameLog,          # All games in a given season (used for schedule)
    TeamEstimatedMetrics,   # Advanced team metrics including def rating
    LeagueDashTeamStats,    # Team defensive stats by position allowed
    CommonPlayerInfo,       # Player metadata (position, team, etc.)
    PlayerIndex,            # Full active/historical player roster
)
from nba_api.stats.static import players as nba_players_static

warnings.filterwarnings("ignore")

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pull_nba.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────
SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
OUTPUT_PATH = Path("data/processed/nba_gamelogs.csv")
API_SLEEP = 0.65  # Seconds between NBA API calls (respects rate limit)
MAX_RETRIES = 3

# ## INTERVIEW TALKING POINT:
# - Why rate limit? The NBA API has undocumented rate limits; too many rapid
#   requests returns HTTP 429. A 0.6s sleep keeps us under ~100 req/min.
# - nba_api is scraping the same JSON endpoints as the NBA website, making it
#   inherently fragile — always add retry logic around every call.
# - "Official" doesn't mean documented: nba_api reverse-engineered these endpoints
#   by watching browser network traffic. This is a common data engineering pattern.


def api_call_with_retry(endpoint_class, sleep: float = API_SLEEP, **kwargs) -> pd.DataFrame:
    """
    Wraps any nba_api endpoint call with retry logic and rate-limit sleep.

    Why retry? The NBA API occasionally returns empty responses or timeouts
    even with valid parameters — transient errors, not logic errors.

    Args:
        endpoint_class: Any nba_api endpoint class (e.g., PlayerGameLog)
        sleep: Seconds to sleep before making the call (rate limiting)
        **kwargs: Keyword arguments passed to the endpoint constructor

    Returns:
        First result DataFrame from the endpoint, or empty DataFrame on failure
    """
    time.sleep(sleep)
    for attempt in range(MAX_RETRIES):
        try:
            result = endpoint_class(**kwargs)
            df = result.get_data_frames()[0]
            return df
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = (attempt + 1) * 2.0
                log.warning(f"Attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                log.error(f"All retries failed for {endpoint_class.__name__}: {e}")
                return pd.DataFrame()
    return pd.DataFrame()


def get_active_players(min_games: int = 20) -> list[dict]:
    """
    Returns the list of NBA players who are relevant for prop betting.

    We filter to players with enough games to build rolling features.
    Bench players with <20 games rarely have prop lines anyway.

    Args:
        min_games: Minimum career games to include a player

    Returns:
        List of dicts with 'id', 'full_name', 'is_active' keys
    """
    # get_active_players() returns all currently active NBA players
    # We also want recently retired players for historical model training
    all_players = nba_players_static.get_players()
    log.info(f"Total players in nba_api registry: {len(all_players)}")
    return all_players  # We'll filter by games later after pulling logs


def pull_player_gamelogs(season: str) -> pd.DataFrame:
    """
    Pulls game-by-game box score stats for ALL players in a given season.

    Uses LeagueGameLog (not PlayerGameLog) to get everything in one call
    rather than making one API call per player (which would be ~600 calls/season).

    Why this approach matters: The per-player endpoint is intuitive but O(n)
    in API calls. The league-wide endpoint is O(1) — always prefer bulk endpoints.

    Args:
        season: NBA season string, e.g., "2023-24"

    Returns:
        DataFrame with one row per player-game, with raw box score stats
    """
    log.info(f"Pulling league game logs for {season}...")

    # LeagueGameLog returns every player's box score for the full season
    # player_or_team_abbreviation="P" gets player-level data (vs "T" for team)
    df = api_call_with_retry(
        LeagueGameLog,
        season=season,
        player_or_team_abbreviation="P",
        season_type_all_star="Regular Season",
    )

    if df.empty:
        log.warning(f"No data returned for {season}")
        return df

    # Add season column for joining/filtering later
    df["SEASON"] = season

    log.info(f"  → {len(df):,} player-game rows for {season}")
    return df


def add_game_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds contextual columns derived from the raw game log data.

    These are the "situational" features that explain variance not captured
    by raw rolling averages. A player's true prop expectation depends heavily
    on context (back-to-back, home/away, opponent quality).

    Args:
        df: Raw game log DataFrame from pull_player_gamelogs()

    Returns:
        DataFrame with additional engineered context columns
    """
    log.info("Engineering game context features...")

    # ── Parse game date ───────────────────────────────────────────────
    # GAME_DATE comes as "JAN 15, 2024" — normalize to datetime for sorting
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], format="mixed")
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)

    # ── Home/away flag ────────────────────────────────────────────────
    # MATCHUP column looks like "LAL vs. GSW" (home) or "LAL @ GSW" (away)
    # Home teams score ~1-2 more points on average — a real but small edge
    df["IS_HOME"] = df["MATCHUP"].str.contains(" vs\. ").astype(int)

    # ── Extract opponent abbreviation ─────────────────────────────────
    # We need this to join against team defensive rating data
    df["OPPONENT"] = df["MATCHUP"].str.extract(r"(?:vs\.|@)\s+(\w+)")

    # ── Rest days between games ───────────────────────────────────────
    # This is the single strongest contextual predictor for prop performance.
    # Back-to-back games: ~5% drop in efficiency metrics on the second night.
    # More than 3 days rest: slight positive effect (rested legs).
    df["DAYS_REST"] = (
        df.groupby("PLAYER_ID")["GAME_DATE"]
        .diff()
        .dt.days
        .fillna(3)  # First game of season: assume 3 days rest (neutral)
        .clip(0, 14)  # Cap at 14 — longer breaks treated the same
    )

    # ── Back-to-back flag ─────────────────────────────────────────────
    # A player on the second night of a B2B is meaningfully different.
    # Books DO adjust lines for B2Bs, but they sometimes under-adjust.
    df["IS_BACK_TO_BACK"] = (df["DAYS_REST"] == 1).astype(int)

    # ── Win/loss context ──────────────────────────────────────────────
    # WL column: "W" or "L" — teams losing big reduce star minutes late
    df["IS_WIN"] = (df["WL"] == "W").astype(int)

    # ── Usage proxy: minutes played ───────────────────────────────────
    # MIN is the strongest predictor of all counting stats — you can't
    # score without being on the floor. Injuries reduce MIN drastically.
    # MIN comes as "32:47" string format — convert to decimal minutes
    def parse_minutes(m: str) -> float:
        if pd.isna(m) or m == "" or m == "0":
            return 0.0
        try:
            parts = str(m).split(":")
            return float(parts[0]) + float(parts[1]) / 60 if len(parts) == 2 else float(parts[0])
        except (ValueError, IndexError):
            return 0.0

    df["MIN_PLAYED"] = df["MIN"].apply(parse_minutes)

    log.info(f"  → Context features added. Shape: {df.shape}")
    return df


def pull_team_defensive_metrics(season: str) -> pd.DataFrame:
    """
    Pulls opponent defensive quality metrics for each team.

    This is why the same player can put up wildly different numbers
    against different opponents. The Grizzlies' defense is fundamentally
    different from the Warriors' defense.

    Key metrics:
    - DEF_RATING: Points allowed per 100 possessions (lower = better defense)
    - PACE: Possessions per game — higher pace means more opportunities for ALL stats
    - OPP_PTS_PAINT, OPP_PTS_3PT: Opponent scoring allowed by zone

    Args:
        season: NBA season string

    Returns:
        DataFrame with one row per team, with defensive metrics
    """
    log.info(f"Pulling team defensive metrics for {season}...")

    # TeamEstimatedMetrics returns advanced metrics including defensive rating
    # This is the "estimated" version which is more stable than raw metrics
    df = api_call_with_retry(
        TeamEstimatedMetrics,
        season=season,
        season_type="Regular Season",
    )

    if df.empty:
        return df

    # Keep only the columns we'll use for opponent-quality features
    keep_cols = [
        "TEAM_ID", "TEAM_ABBREVIATION",
        "E_DEF_RATING",    # Estimated defensive rating (pts allowed/100 poss)
        "E_PACE",          # Estimated pace (possessions per 48 min)
    ]
    available = [c for c in keep_cols if c in df.columns]
    df = df[available].copy()

    # Rename for clarity when we join against player logs
    df = df.rename(columns={
        "E_DEF_RATING": "OPP_DEF_RATING",
        "E_PACE": "OPP_PACE",
        "TEAM_ABBREVIATION": "OPPONENT",
    })

    log.info(f"  → Defensive metrics for {df.shape[0]} teams")
    return df


def build_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes rolling window statistics for each player's key stats.

    Rolling averages are the foundation of prop prediction — they capture
    recent form better than season averages. The key insight is using
    EXPONENTIALLY WEIGHTED averages (EWM) rather than simple rolling means,
    because last week's game should matter more than a game 3 months ago.

    We compute multiple windows because:
    - Last 5 games: captures hot/cold streaks and injury returns
    - Last 10 games: medium-term form
    - Last 20 games: season-level baseline

    Args:
        df: Player game log with context features

    Returns:
        DataFrame with rolling average columns added
    """
    log.info("Computing rolling features per player...")

    stat_cols = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "MIN_PLAYED"]

    # Group by player to prevent stats from one player leaking into another
    # Shift(1) is CRITICAL — we use yesterday's stats to predict today's game.
    # Without shift, we'd be leaking the current game into our features (data leakage).

    # ## WHY NOT use df.rolling() directly?
    # Rolling on the full DataFrame would mix stats across players.
    # We must groupby(PLAYER_ID) first to keep each player's history isolated.

    player_groups = df.groupby("PLAYER_ID")

    rolling_dfs = []
    for _, group in player_groups:
        g = group.sort_values("GAME_DATE").copy()
        for col in stat_cols:
            if col not in g.columns:
                continue
            base = g[col].shift(1)  # Shift to avoid leaking today's game

            # Simple rolling means (what most books approximate)
            g[f"{col}_ROLL5"] = base.rolling(5, min_periods=3).mean()
            g[f"{col}_ROLL10"] = base.rolling(10, min_periods=5).mean()
            g[f"{col}_ROLL20"] = base.rolling(20, min_periods=10).mean()

            # Exponentially weighted mean — more recent games weighted higher
            # span=5 means the most recent game gets ~33% of the weight
            # This is what sophisticated books use as their starting baseline
            g[f"{col}_EWM5"] = base.ewm(span=5, min_periods=3).mean()

        # Season average as a stable baseline
        for col in stat_cols:
            if col in g.columns:
                g[f"{col}_SEASON_AVG"] = (
                    g[col].shift(1).expanding(min_periods=10).mean()
                )

        rolling_dfs.append(g)

    result = pd.concat(rolling_dfs, ignore_index=True)
    log.info(f"  → Rolling features computed. New shape: {result.shape}")
    return result


def add_opponent_adjusted_features(
    gamelogs: pd.DataFrame,
    team_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Joins team defensive metrics onto each player's game log.

    This answers: "How many points does this OPPONENT typically allow?"
    A high-scoring player vs a bad defense should be expected to score more
    than their baseline average. The adjustment captures this.

    Args:
        gamelogs: Player game logs with OPPONENT column
        team_metrics: Team defensive metrics keyed by OPPONENT abbreviation

    Returns:
        DataFrame with opponent quality features added
    """
    if team_metrics.empty:
        log.warning("No team metrics available — skipping opponent adjustment")
        return gamelogs

    merged = gamelogs.merge(
        team_metrics[["OPPONENT", "OPP_DEF_RATING", "OPP_PACE"]],
        on="OPPONENT",
        how="left",
    )

    # Fill missing opponent data with league average (neutral assumption)
    merged["OPP_DEF_RATING"] = merged["OPP_DEF_RATING"].fillna(
        merged["OPP_DEF_RATING"].median()
    )
    merged["OPP_PACE"] = merged["OPP_PACE"].fillna(
        merged["OPP_PACE"].median()
    )

    log.info(f"  → Opponent features joined. Null OPP_DEF_RATING: "
             f"{merged['OPP_DEF_RATING'].isna().sum()}")
    return merged


def add_usage_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimates usage rate as a proxy for "how central is this player to the offense."

    True usage rate requires team totals, but we can approximate it with
    field goal attempts + free throw attempts + turnovers. High usage = more
    prop opportunities, but also more variance.

    Args:
        df: Game log DataFrame

    Returns:
        DataFrame with USAGE_APPROX column
    """
    # Simplified usage: (FGA + 0.44*FTA + TOV) — standard approximation
    # The 0.44 factor converts free throw trips to possessions used
    required = ["FGA", "FTA", "TOV"]
    if all(c in df.columns for c in required):
        df["USAGE_APPROX"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]
        # Rolling usage to capture trend
        df["USAGE_ROLL5"] = (
            df.groupby("PLAYER_ID")["USAGE_APPROX"]
            .transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        )
    return df


def pull_all_seasons() -> pd.DataFrame:
    """
    Master function: pulls all seasons, engineers features, and returns clean DataFrame.

    Pulls each season sequentially (can't parallelize due to rate limits),
    joins team defensive metrics, computes rolling features, and saves to CSV.

    Returns:
        Combined DataFrame with all seasons, ready for feature engineering
    """
    all_season_dfs = []
    team_metrics_cache: dict[str, pd.DataFrame] = {}

    for season in SEASONS:
        log.info(f"\n{'='*50}")
        log.info(f"Processing season: {season}")

        # Pull raw game logs for this season
        raw = pull_player_gamelogs(season)
        if raw.empty:
            log.warning(f"Skipping {season} — no data")
            continue

        # Add context features (home/away, rest days, B2B)
        contextual = add_game_context_features(raw)

        # Pull team defensive metrics and join
        if season not in team_metrics_cache:
            team_metrics_cache[season] = pull_team_defensive_metrics(season)
        contextual = add_opponent_adjusted_features(
            contextual, team_metrics_cache[season]
        )

        all_season_dfs.append(contextual)
        log.info(f"  ✓ Season {season} complete: {len(contextual):,} rows")

    if not all_season_dfs:
        log.error("No data pulled for any season!")
        return pd.DataFrame()

    # Combine all seasons
    combined = pd.concat(all_season_dfs, ignore_index=True)
    log.info(f"\nCombined all seasons: {combined.shape}")

    # Compute rolling features across the full dataset
    # (rolling continues across season boundaries for veteran players)
    combined = build_rolling_features(combined)
    combined = add_usage_rate(combined)

    # ── Final cleaning ────────────────────────────────────────────────
    # Filter to players with meaningful minutes (>5 mins on average)
    # Garbage-time players skew rolling averages and have no prop lines
    combined = combined[combined["MIN_PLAYED"] > 5].copy()

    # Drop rows where we don't have enough rolling history
    # (first few games of each player's career/season)
    combined = combined.dropna(subset=["PTS_ROLL10", "MIN_PLAYED"])

    # Standardize column names to uppercase snake_case
    combined.columns = [c.upper() for c in combined.columns]

    log.info(f"Final cleaned dataset: {combined.shape}")
    return combined


def main() -> None:
    """Entry point: pull data, engineer features, save to CSV."""

    log.info("PropEdge NBA Data Puller starting...")
    log.info(f"Seasons: {SEASONS}")
    log.info(f"Output: {OUTPUT_PATH}")

    # Ensure output directory exists
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Pull everything
    df = pull_all_seasons()

    if df.empty:
        log.error("Data pull failed — empty result")
        return

    # Save to CSV
    df.to_csv(OUTPUT_PATH, index=False)
    log.info(f"\n✓ Saved {len(df):,} rows × {df.shape[1]} columns → {OUTPUT_PATH}")

    # Print summary statistics for sanity check
    print("\n" + "="*60)
    print("NBA GAME LOG SUMMARY")
    print("="*60)
    print(f"Total rows:      {len(df):,}")
    print(f"Unique players:  {df['PLAYER_ID'].nunique():,}")
    print(f"Date range:      {df['GAME_DATE'].min()} → {df['GAME_DATE'].max()}")
    print(f"Columns:         {df.shape[1]}")
    print("\nKey stat averages:")
    for col in ["PTS", "REB", "AST", "FG3M", "MIN_PLAYED"]:
        if col in df.columns:
            print(f"  {col:12s}: {df[col].mean():.2f} ± {df[col].std():.2f}")

    # ## INTERVIEW TALKING POINT:
    # - Always print a data validation summary after a long pull.
    #   Recruiters love seeing that you sanity-check your data pipelines.
    # - Check that row counts are plausible (~82 games * 450 active players * 5 seasons
    #   ≈ 185,000 rows before filtering)
    # - If averages look wrong (e.g., 0 points average), the API format may have changed


if __name__ == "__main__":
    main()
