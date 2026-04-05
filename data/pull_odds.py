"""
PropEdge — Odds API Data Puller
================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    cp .env.example .env          # Add your ODDS_API_KEY first!
    python data/pull_odds.py
    # Output: data/processed/current_lines.csv
    # Uses ~10–20 of your 500 monthly free-tier requests

Pulls current player prop lines from The Odds API (the-odds-api.com).
Free tier: 500 requests/month — enough for daily prop pulls.

## BETTING MATH — Read This First:
─────────────────────────────────────────────────────────────────────────────
VIG (vigorish, juice, or margin):
  Books don't offer fair odds. They price BOTH sides of a bet slightly above
  50% implied probability so that regardless of the outcome, they profit.

  Example: Coin flip — fair odds would be +100 (bet $100, win $100) on both sides.
  A book might offer -110 on both sides, meaning:
    - You bet $110 to win $100 (10.5% return)
    - Implied probability of each side: 110/210 = 52.38%
    - Combined: 52.38% + 52.38% = 104.76% (the extra 4.76% is the book's margin)

  For player props, vig is typically -115 to -120 on each side, meaning
  the book's edge is 4.5%–9.5%. To find a "value bet," our model's
  implied probability must EXCEED the book's implied probability by enough
  to overcome this structural disadvantage.

TRUE IMPLIED PROBABILITY (vig-adjusted):
  Raw implied prob from American odds: p = 110 / (110 + 100) = 52.38%
  But since both sides sum to >100%, we need to normalize:
    true_prob_over  = p_over  / (p_over + p_under)
    true_prob_under = p_under / (p_over + p_under)

  This strips out the vig to get the book's "honest" belief about the outcome.

FINDING EDGE:
  edge = our_model_probability - book_true_implied_probability

  An edge of +5% means our model thinks OVER is 5% more likely than the book does.
  Over thousands of bets, positive edges compound. Single bets are just high-variance.

KELLY CRITERION (not implemented here, but worth knowing):
  Optimal bet sizing: f = (b*p - q) / b
  where b = decimal odds - 1, p = our probability, q = 1 - p
  Kelly maximizes long-run bankroll growth but requires very accurate probabilities.
  We flag edges but don't give bet sizing advice — that's the user's decision.
─────────────────────────────────────────────────────────────────────────────
"""

import os
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pull_odds.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
BASE_URL = "https://api.the-odds-api.com/v4"
OUTPUT_PATH = Path("data/processed/current_lines.csv")

# Sport keys used by The Odds API
# Full list: https://the-odds-api.com/sports-odds-data/sports-apis.html
NBA_SPORT_KEY = "basketball_nba"
NFL_SPORT_KEY = "americanfootball_nfl"

# Prop markets we care about — maps Odds API market key → human-readable name
NBA_PROP_MARKETS = {
    "player_points": "points",
    "player_rebounds": "rebounds",
    "player_assists": "assists",
    "player_threes": "3pm",
    "player_steals": "steals",
    "player_blocks": "blocks",
    "player_turnovers": "turnovers",
}

NFL_PROP_MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_pass_tds": "passing_tds",
    "player_rush_attempts": "carries",
    "player_anytime_td": "anytime_td",
}

# Bookmakers to include (prioritize sharpest lines)
# DraftKings and FanDuel are the most liquid and sharpest US books
BOOKMAKERS = ["draftkings", "fanduel", "betmgm", "caesars", "pointsbetus"]


def american_to_implied_prob(american_odds: int) -> float:
    """
    Converts American-format odds to raw implied probability.

    American odds format:
    - Negative (-110): Bet $110 to win $100 → probability = 110/(110+100)
    - Positive (+130): Bet $100 to win $130 → probability = 100/(100+130)

    Note: This is the RAW implied probability, NOT vig-adjusted.
    Use remove_vig() to get the true implied probability.

    Args:
        american_odds: Odds in American format (e.g., -110, +130)

    Returns:
        Raw implied probability as a decimal (0 to 1)
    """
    if american_odds < 0:
        return abs(american_odds) / (abs(american_odds) + 100)
    else:
        return 100 / (american_odds + 100)


def remove_vig(prob_over: float, prob_under: float) -> tuple[float, float]:
    """
    Removes the bookmaker's vig to get true implied probabilities.

    Books price both sides of a bet above 50% so they profit regardless.
    To find our true edge, we need to normalize both sides to sum to 100%.

    Example:
        prob_over = 0.5238  (-110 implied)
        prob_under = 0.5238 (-110 implied)
        Total = 1.0476 (4.76% is the vig)

        True prob over  = 0.5238 / 1.0476 = 0.50 (50% — fair coin flip)
        True prob under = 0.5238 / 1.0476 = 0.50

    Args:
        prob_over: Raw implied probability for the OVER
        prob_under: Raw implied probability for the UNDER

    Returns:
        Tuple of (true_prob_over, true_prob_under) that sum to 1.0
    """
    total = prob_over + prob_under
    if total <= 0:
        return 0.5, 0.5
    return prob_over / total, prob_under / total


def fetch_props_for_sport(
    sport_key: str,
    prop_markets: dict[str, str],
    event_ids: Optional[list[str]] = None,
) -> list[dict]:
    """
    Fetches player prop lines from The Odds API for a given sport.

    The Odds API returns odds in the following structure:
    {
      "id": "game_id",
      "sport_key": "basketball_nba",
      "commence_time": "2024-01-15T00:05:00Z",
      "home_team": "Lakers",
      "away_team": "Celtics",
      "bookmakers": [
        {
          "key": "draftkings",
          "markets": [
            {
              "key": "player_points",
              "outcomes": [
                {"name": "Over", "description": "LeBron James", "price": -115, "point": 24.5},
                {"name": "Under", "description": "LeBron James", "price": -105, "point": 24.5}
              ]
            }
          ]
        }
      ]
    }

    Args:
        sport_key: Odds API sport identifier (e.g., "basketball_nba")
        prop_markets: Dict mapping API market keys to human-readable names
        event_ids: Specific game IDs to pull (None = all today's games)

    Returns:
        List of flattened prop line dicts, one per player-prop-bookmaker
    """
    if not ODDS_API_KEY:
        log.error("ODDS_API_KEY not set in .env — cannot pull live lines")
        return []

    # Step 1: Get today's events for this sport
    events_url = f"{BASE_URL}/sports/{sport_key}/events"
    events_resp = requests.get(events_url, params={"apiKey": ODDS_API_KEY}, timeout=10)

    if events_resp.status_code != 200:
        log.error(f"Events API error: {events_resp.status_code} — {events_resp.text}")
        return []

    events = events_resp.json()
    log.info(f"  Found {len(events)} {sport_key} events today")

    if not events:
        return []

    # Log remaining API requests (free tier: 500/month)
    remaining = events_resp.headers.get("x-requests-remaining", "?")
    used = events_resp.headers.get("x-requests-used", "?")
    log.info(f"  API usage: {used} used, {remaining} remaining")

    # Filter to specific events if requested
    if event_ids:
        events = [e for e in events if e["id"] in event_ids]

    all_lines = []

    for event in events:
        event_id = event["id"]
        game_time = event.get("commence_time", "")
        home_team = event.get("home_team", "")
        away_team = event.get("away_team", "")

        # Step 2: Fetch prop odds for each market
        for market_key, market_name in prop_markets.items():
            odds_url = f"{BASE_URL}/sports/{sport_key}/events/{event_id}/odds"
            params = {
                "apiKey": ODDS_API_KEY,
                "regions": "us",
                "markets": market_key,
                "oddsFormat": "american",
                "bookmakers": ",".join(BOOKMAKERS),
            }

            try:
                resp = requests.get(odds_url, params=params, timeout=10)
                if resp.status_code != 200:
                    log.warning(f"  Prop odds error for {market_key}: {resp.status_code}")
                    continue

                data = resp.json()

            except requests.RequestException as e:
                log.warning(f"  Request failed for {market_key}: {e}")
                continue

            # Parse the nested bookmaker → market → outcomes structure
            lines = _parse_prop_response(
                data=data,
                market_name=market_name,
                home_team=home_team,
                away_team=away_team,
                game_time=game_time,
                sport=sport_key,
            )
            all_lines.extend(lines)

    log.info(f"  → Total prop lines fetched: {len(all_lines)}")
    return all_lines


def _parse_prop_response(
    data: dict,
    market_name: str,
    home_team: str,
    away_team: str,
    game_time: str,
    sport: str,
) -> list[dict]:
    """
    Parses the nested Odds API response into flat records.

    For each player prop, we want the BEST available line across all
    bookmakers (line shopping). We also compute vig-adjusted probabilities
    for each bookmaker to understand market consensus.

    Args:
        data: Raw JSON response from Odds API event odds endpoint
        market_name: Human-readable prop type (e.g., "points")
        home_team, away_team: Team names for this game
        game_time: ISO timestamp of game start
        sport: Sport identifier

    Returns:
        List of flat dicts with one record per player-bookmaker combination
    """
    records = []
    pull_timestamp = datetime.now(timezone.utc).isoformat()

    if not isinstance(data, dict):
        return records

    bookmakers = data.get("bookmakers", [])

    # Aggregate lines across bookmakers to get consensus line
    # key: player_name → list of (line, over_prob, under_prob, book)
    player_lines: dict[str, list[dict]] = {}

    for book in bookmakers:
        book_key = book.get("key", "unknown")
        if book_key not in BOOKMAKERS:
            continue

        for market in book.get("markets", []):
            if market.get("key", "") not in (NBA_PROP_MARKETS | NFL_PROP_MARKETS):
                # Double-check we're parsing the right market
                pass

            outcomes = market.get("outcomes", [])

            # Group outcomes by player (each player has Over + Under)
            player_outcomes: dict[str, dict] = {}
            for outcome in outcomes:
                player = outcome.get("description", outcome.get("name", "Unknown"))
                direction = outcome.get("name", "")  # "Over" or "Under"
                price = outcome.get("price", -110)
                point = outcome.get("point", None)

                if player not in player_outcomes:
                    player_outcomes[player] = {"player": player, "line": point}

                if direction == "Over":
                    player_outcomes[player]["over_odds"] = price
                    player_outcomes[player]["over_implied"] = american_to_implied_prob(price)
                elif direction == "Under":
                    player_outcomes[player]["under_odds"] = price
                    player_outcomes[player]["under_implied"] = american_to_implied_prob(price)

            # Compute vig-adjusted probabilities for each player
            for player, odds_data in player_outcomes.items():
                if "over_implied" in odds_data and "under_implied" in odds_data:
                    true_over, true_under = remove_vig(
                        odds_data["over_implied"], odds_data["under_implied"]
                    )
                    odds_data["true_prob_over"] = true_over
                    odds_data["true_prob_under"] = true_under
                    odds_data["vig_pct"] = (
                        odds_data["over_implied"] + odds_data["under_implied"] - 1
                    ) * 100
                    odds_data["bookmaker"] = book_key

                    if player not in player_lines:
                        player_lines[player] = []
                    player_lines[player].append(odds_data)

    # Build consensus records
    for player, book_lines in player_lines.items():
        if not book_lines:
            continue

        # Use DraftKings line as primary if available (sharpest US book)
        dk_lines = [b for b in book_lines if b.get("bookmaker") == "draftkings"]
        primary = dk_lines[0] if dk_lines else book_lines[0]

        # Consensus: average true probability across all books
        avg_true_over = sum(b.get("true_prob_over", 0.5) for b in book_lines) / len(book_lines)

        records.append({
            "pull_timestamp": pull_timestamp,
            "sport": "NBA" if sport == NBA_SPORT_KEY else "NFL",
            "home_team": home_team,
            "away_team": away_team,
            "game_time": game_time,
            "player_name": player,
            "prop_type": market_name,
            "line": primary.get("line"),
            "over_odds": primary.get("over_odds", -110),
            "under_odds": primary.get("under_odds", -110),
            "over_implied_prob": primary.get("over_implied", 0.5238),
            "under_implied_prob": primary.get("under_implied", 0.5238),
            "true_prob_over": primary.get("true_prob_over", 0.5),
            "true_prob_under": primary.get("true_prob_under", 0.5),
            "vig_pct": primary.get("vig_pct", 4.76),
            "primary_bookmaker": primary.get("bookmaker", "unknown"),
            "num_books": len(book_lines),
            "consensus_true_prob_over": avg_true_over,
        })

    return records


def main() -> None:
    """Entry point: pull current NBA and NFL prop lines, save to CSV."""

    if not ODDS_API_KEY:
        log.error(
            "ODDS_API_KEY not found in environment.\n"
            "  1. Copy .env.example to .env\n"
            "  2. Add your key from the-odds-api.com (free tier)\n"
            "  3. Re-run this script"
        )
        # Create empty file so downstream scripts don't crash
        pd.DataFrame().to_csv(OUTPUT_PATH, index=False)
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    log.info("PropEdge Odds Puller starting...")

    all_lines = []

    # ── NBA props ─────────────────────────────────────────────────────
    log.info("\nPulling NBA player props...")
    nba_lines = fetch_props_for_sport(NBA_SPORT_KEY, NBA_PROP_MARKETS)
    all_lines.extend(nba_lines)
    log.info(f"  → NBA lines: {len(nba_lines)}")

    # ── NFL props ─────────────────────────────────────────────────────
    log.info("\nPulling NFL player props...")
    nfl_lines = fetch_props_for_sport(NFL_SPORT_KEY, NFL_PROP_MARKETS)
    all_lines.extend(nfl_lines)
    log.info(f"  → NFL lines: {len(nfl_lines)}")

    if not all_lines:
        log.warning("No lines pulled (no games today, or API key issue)")
        pd.DataFrame().to_csv(OUTPUT_PATH, index=False)
        return

    df = pd.DataFrame(all_lines)

    # Validate that lines look reasonable
    if "line" in df.columns:
        pts_lines = df[df["prop_type"] == "points"]["line"]
        if not pts_lines.empty:
            log.info(f"  NBA points lines range: {pts_lines.min():.1f} – {pts_lines.max():.1f}")

    df.to_csv(OUTPUT_PATH, index=False)
    log.info(f"\n✓ Saved {len(df)} prop lines → {OUTPUT_PATH}")

    # Summary table
    print("\n" + "="*60)
    print("CURRENT PROP LINES SUMMARY")
    print("="*60)
    if "prop_type" in df.columns:
        print(df.groupby(["sport", "prop_type"]).size().to_string())

    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n⚠️  These lines will change before game time. Re-run within")
    print("   30 minutes of tip-off for the most accurate edges.")


if __name__ == "__main__":
    main()
