"""
PropEdge — Edge Calculator
============================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python edge/edge_calculator.py
    # Input:  data/processed/current_lines.csv (from pull_odds.py)
    #         results/*_predictions.csv (from model files)
    # Output: results/edge_report.csv
    #         results/edge_report.txt (human-readable summary)

This is the core of PropEdge — the module that answers:
"Where does our model disagree with the sportsbook by enough to be valuable?"

## BETTING MATH — Complete Reference
══════════════════════════════════════════════════════════════════════════════

AMERICAN ODDS → IMPLIED PROBABILITY:
  -110 → p = 110/(110+100) = 0.5238 (52.38%)
  -130 → p = 130/(130+100) = 0.5652 (56.52%)
  +120 → p = 100/(100+120) = 0.4545 (45.45%)

VIG (The Book's Margin):
  A fair market has both sides summing to exactly 100%.
  Sportsbooks price BOTH sides above 100% to guarantee profit:

  Example: -110/-110 (standard NBA prop line):
    Over:  52.38% + Under: 52.38% = 104.76%
    The 4.76% is the OVERROUND — the book's structural edge.

  This means: even if you pick randomly, you lose 4.76% of every dollar bet.
  To make money, your prediction accuracy must OVERCOME this structural disadvantage.

VIG-ADJUSTED TRUE PROBABILITY:
  Strip vig by normalizing to sum to 1.0:
    true_prob_over  = p_over  / (p_over  + p_under)
    true_prob_under = p_under / (p_over  + p_under)

  For -110/-110: true_prob_over = 52.38 / 104.76 = 0.50 exactly (fair coin)
  For -120/-110: true_prob_over = 54.5 / (54.5 + 52.4) = 0.510

OUR EDGE:
  edge = our_probability_of_over - book_true_implied_probability_of_over
  If edge > 0: we think OVER is more likely than the book does → VALUE on OVER
  If edge < 0: we think UNDER is more likely → VALUE on UNDER (look at abs value)

WHEN IS EDGE MEANINGFUL?
  edge > 5%:  "Value bet" — worth considering if model is well-calibrated
  edge > 10%: "Strong value" — high-confidence disagreement with the book
  edge > 15%: "Very strong" — rare, often indicates a stale line or injury news

KELLY CRITERION (optimal bet sizing):
  f* = (b*p - q) / b
  where:
    b = decimal_odds - 1  (e.g., -110 → decimal 1.909 → b = 0.909)
    p = our probability of winning
    q = 1 - p (probability of losing)

  Example: edge = +10%, line at -110
    p = 0.60 (our estimate), q = 0.40, b = 0.909
    f* = (0.909 * 0.60 - 0.40) / 0.909 = (0.545 - 0.40) / 0.909 = 0.160

  Kelly says bet 16% of bankroll. In practice, use HALF KELLY (8%) to
  account for model uncertainty. We FLAG edges but don't provide bet sizing.

THE DIFFERENCE BETWEEN EDGE AND GUARANTEED PROFIT:
  Edge is a probabilistic advantage over many bets.
  - An edge of +10% means: over 100 bets, you expect to win ~10% more than
    the fair expected value. NOT that you'll profit on any single bet.
  - With high variance (3PM props), even a 10% edge can lose 20 consecutive bets.
  - Edge only materializes over HUNDREDS of bets. This is not gambling advice.
══════════════════════════════════════════════════════════════════════════════
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/edge.log", mode="w"),
    ],
)

# ── Paths ─────────────────────────────────────────────────────────────────
LINES_PATH = Path("data/processed/current_lines.csv")
RESULTS_DIR = Path("results")
EDGE_REPORT_PATH = RESULTS_DIR / "edge_report.csv"

# ── Thresholds ────────────────────────────────────────────────────────────
EDGE_THRESHOLD_VALUE = 0.05       # 5% edge → "value bet"
EDGE_THRESHOLD_STRONG = 0.10      # 10% edge → "strong value"
EDGE_THRESHOLD_VERY_STRONG = 0.15  # 15% edge → "very strong value"

# Maps prop_type in lines CSV to prediction file
PREDICTION_FILE_MAP = {
    "points":         "results/nba_points_predictions.csv",
    "rebounds":       "results/nba_rebounds_predictions.csv",
    "assists":        "results/nba_assists_predictions.csv",
    "3pm":            "results/nba_3pm_predictions.csv",
    "passing_yards":  "results/nfl_passing_yards_predictions.csv",
    "rushing_yards":  "results/nfl_rushing_yards_predictions.csv",
    "receiving_yards": "results/nfl_receiving_yards_predictions.csv",
}

# Name column by sport (used for joining predictions to lines)
PLAYER_NAME_COLS = {
    "NBA": "PLAYER_NAME",
    "NFL": "player_display_name",
}


def american_to_decimal(american_odds: int) -> float:
    """
    Converts American odds to decimal (European) format.

    Decimal odds represent the total return per $1 bet (including stake).
    -110 American → 1.909 decimal (bet $1, win $1.909 including stake)
    +130 American → 2.30 decimal

    Args:
        american_odds: Odds in American format

    Returns:
        Decimal odds
    """
    if american_odds < 0:
        return 1 + (100 / abs(american_odds))
    else:
        return 1 + (american_odds / 100)


def american_to_prob(american_odds: int) -> float:
    """
    Converts American odds to raw implied probability (NOT vig-adjusted).

    Args:
        american_odds: Odds in American format (e.g., -110)

    Returns:
        Raw implied probability (0 to 1)
    """
    if american_odds < 0:
        return abs(american_odds) / (abs(american_odds) + 100)
    else:
        return 100 / (american_odds + 100)


def vig_adjusted_probability(over_odds: int, under_odds: int) -> tuple[float, float]:
    """
    Computes true (vig-adjusted) implied probabilities for over/under.

    Books price both sides above 50% — normalizing removes their margin.
    This gives us the book's honest implied probability to compare against.

    Args:
        over_odds: American odds on the OVER (e.g., -115)
        under_odds: American odds on the UNDER (e.g., -105)

    Returns:
        Tuple of (true_prob_over, true_prob_under) summing to exactly 1.0
    """
    raw_over = american_to_prob(over_odds)
    raw_under = american_to_prob(under_odds)
    total = raw_over + raw_under

    if total <= 0:
        return 0.5, 0.5

    return raw_over / total, raw_under / total


def model_probability_over(
    prediction: float,
    line: float,
    pred_std: float,
    prop_type: str = "points",
) -> float:
    """
    Computes our model's probability that the actual outcome exceeds the line.

    Uses the Normal distribution (or Poisson for count stats) centered
    at our prediction with the model's historical residual standard deviation.

    WHY prediction intervals matter:
    If we predict 24.3 points and the line is 22.5, is this a value bet?
    - With std=3: P(X > 22.5) ≈ 72% → huge edge
    - With std=8: P(X > 22.5) ≈ 58% → small edge
    The interval determines the edge, not just the point prediction.

    Args:
        prediction: Model's point prediction for this prop
        line: Sportsbook line (e.g., 22.5)
        pred_std: Model's prediction standard deviation (from residuals)
        prop_type: "3pm" uses Poisson; others use Normal

    Returns:
        Our estimated probability of outcome exceeding the line (0 to 1)
    """
    if pred_std <= 0:
        return float(prediction > line)

    if prop_type == "3pm":
        # Poisson distribution for count data
        if prediction <= 0:
            return 0.0
        threshold = int(np.floor(line))
        return float(1.0 - stats.poisson.cdf(threshold, mu=prediction))
    else:
        # Normal distribution for continuous stats (points, yards, etc.)
        return float(stats.norm.sf(line, loc=prediction, scale=pred_std))


def classify_edge(edge: float) -> str:
    """
    Classifies an edge percentage into a human-readable rating.

    Args:
        edge: Edge as a decimal (e.g., 0.08 for 8% edge)

    Returns:
        String rating: "STRONG VALUE", "VALUE", "SLIGHT EDGE", "NEUTRAL", "FADE"
    """
    if edge >= EDGE_THRESHOLD_VERY_STRONG:
        return "VERY STRONG VALUE"
    elif edge >= EDGE_THRESHOLD_STRONG:
        return "STRONG VALUE"
    elif edge >= EDGE_THRESHOLD_VALUE:
        return "VALUE"
    elif edge >= 0.02:
        return "SLIGHT EDGE"
    elif edge > -0.02:
        return "NEUTRAL"
    elif edge > -EDGE_THRESHOLD_VALUE:
        return "SLIGHT FADE"
    elif edge > -EDGE_THRESHOLD_STRONG:
        return "FADE"
    else:
        return "STRONG FADE"


def load_latest_predictions() -> dict[str, pd.DataFrame]:
    """
    Loads today's model predictions from the results directory.

    Returns:
        Dict mapping prop_type → DataFrame of predictions
    """
    predictions: dict[str, pd.DataFrame] = {}

    for prop_type, file_path in PREDICTION_FILE_MAP.items():
        path = Path(file_path)
        if path.exists():
            try:
                df = pd.read_csv(path)
                predictions[prop_type] = df
                log.info(f"  Loaded {prop_type} predictions: {len(df)} rows")
            except Exception as e:
                log.warning(f"  Could not load {prop_type} predictions: {e}")
        else:
            log.warning(f"  Prediction file not found: {path}")

    return predictions


def find_player_prediction(
    player_name: str,
    prop_type: str,
    predictions: dict[str, pd.DataFrame],
    sport: str = "NBA",
) -> Optional[dict]:
    """
    Looks up a player's prediction from the predictions dict.

    Name matching is fuzzy — book APIs use different player name formats
    (e.g., "LeBron James" vs "L. James" vs "Lebron James"). We try exact
    match first, then case-insensitive, then partial match.

    Args:
        player_name: Player name from the sportsbook line
        prop_type: Prop type (e.g., "points")
        predictions: Dict from load_latest_predictions()
        sport: "NBA" or "NFL"

    Returns:
        Dict with prediction details, or None if player not found
    """
    if prop_type not in predictions:
        return None

    df = predictions[prop_type]
    name_col = PLAYER_NAME_COLS.get(sport, "PLAYER_NAME")

    if name_col not in df.columns:
        # Try alternative name columns
        for col in ["player_name", "PLAYER_NAME", "player_display_name"]:
            if col in df.columns:
                name_col = col
                break
        else:
            return None

    # Normalize names for comparison
    player_name_norm = player_name.lower().strip()
    df_names = df[name_col].str.lower().str.strip()

    # Exact match first
    match = df[df_names == player_name_norm]

    # Case-insensitive partial match
    if match.empty:
        match = df[df_names.str.contains(player_name_norm.split()[-1], na=False)]

    if match.empty:
        return None

    # Use the most recent prediction (last row for this player)
    row = match.iloc[-1]

    return {
        "prediction": float(row.get("prediction", 0)),
        "lower_80": float(row.get("lower_80", 0)),
        "upper_80": float(row.get("upper_80", 0)),
        "pred_std": float(row.get("pred_std", 5.0)),
    }


def calculate_edge_for_line(
    line_row: pd.Series,
    predictions: dict[str, pd.DataFrame],
) -> Optional[dict]:
    """
    Computes the edge for a single player prop line.

    For each line in current_lines.csv:
    1. Find our model's prediction for this player-prop
    2. Compute P(outcome > line) from our prediction distribution
    3. Compute book's true implied P(outcome > line) after removing vig
    4. Edge = our_prob - book_prob

    Args:
        line_row: A row from current_lines.csv
        predictions: Dict of prediction DataFrames by prop_type

    Returns:
        Dict with edge details, or None if no prediction available
    """
    player_name = line_row.get("player_name", "")
    prop_type = line_row.get("prop_type", "")
    book_line = line_row.get("line")
    over_odds = int(line_row.get("over_odds", -110))
    under_odds = int(line_row.get("under_odds", -110))
    sport = line_row.get("sport", "NBA")

    if not player_name or not prop_type or book_line is None:
        return None

    try:
        book_line = float(book_line)
    except (ValueError, TypeError):
        return None

    # Look up our prediction
    pred_data = find_player_prediction(player_name, prop_type, predictions, sport)
    if pred_data is None:
        return None

    prediction = pred_data["prediction"]
    pred_std = pred_data["pred_std"]

    # Our probability of OVER
    our_prob_over = model_probability_over(prediction, book_line, pred_std, prop_type)

    # Book's true implied probability (vig-removed)
    book_true_over, book_true_under = vig_adjusted_probability(over_odds, under_odds)

    # Raw vig percentage
    raw_over_prob = american_to_prob(over_odds)
    raw_under_prob = american_to_prob(under_odds)
    vig_pct = (raw_over_prob + raw_under_prob - 1.0) * 100

    # The edge
    edge_over = our_prob_over - book_true_over
    edge_under = (1 - our_prob_over) - book_true_under

    # Best edge direction
    if abs(edge_over) >= abs(edge_under):
        best_edge = edge_over
        direction = "OVER"
    else:
        best_edge = edge_under
        direction = "UNDER"

    rating = classify_edge(best_edge)

    return {
        "player_name": player_name,
        "sport": sport,
        "prop_type": prop_type,
        "home_team": line_row.get("home_team", ""),
        "away_team": line_row.get("away_team", ""),
        "game_time": line_row.get("game_time", ""),
        "book_line": book_line,
        "our_prediction": round(prediction, 2),
        "pred_lower_80": round(pred_data["lower_80"], 2),
        "pred_upper_80": round(pred_data["upper_80"], 2),
        "our_prob_over": round(our_prob_over, 4),
        "book_true_prob_over": round(book_true_over, 4),
        "edge_over": round(edge_over, 4),
        "edge_under": round(edge_under, 4),
        "best_edge": round(best_edge, 4),
        "best_direction": direction,
        "rating": rating,
        "vig_pct": round(vig_pct, 2),
        "over_odds": over_odds,
        "under_odds": under_odds,
        "primary_bookmaker": line_row.get("primary_bookmaker", ""),
        "num_books": line_row.get("num_books", 1),
        "pull_timestamp": line_row.get("pull_timestamp", ""),
    }


def generate_edge_report(min_edge: float = 0.03) -> pd.DataFrame:
    """
    Generates the complete edge report for all current prop lines.

    This is the main output of PropEdge — a ranked table of all
    props where our model meaningfully disagrees with the book.

    Args:
        min_edge: Minimum absolute edge to include in the report (default 3%)

    Returns:
        DataFrame with edge analysis, sorted by edge magnitude
    """
    log.info("Generating edge report...")

    # Load current lines
    if not LINES_PATH.exists():
        log.error(f"Lines file not found: {LINES_PATH}")
        log.error("Run: python data/pull_odds.py first")
        return pd.DataFrame()

    lines_df = pd.read_csv(LINES_PATH)
    log.info(f"Loaded {len(lines_df)} current prop lines")

    if lines_df.empty:
        log.warning("No lines available — no games today or API key missing")
        return pd.DataFrame()

    # Load all model predictions
    log.info("Loading model predictions...")
    predictions = load_latest_predictions()

    if not predictions:
        log.error("No prediction files found. Run: make models")
        return pd.DataFrame()

    # Calculate edge for each line
    edge_records = []
    no_prediction_count = 0

    for _, row in lines_df.iterrows():
        result = calculate_edge_for_line(row, predictions)
        if result is not None:
            edge_records.append(result)
        else:
            no_prediction_count += 1

    log.info(f"  Processed: {len(edge_records)} with predictions, "
             f"{no_prediction_count} skipped (no model prediction)")

    if not edge_records:
        log.warning("No edges computed — check that prediction files are current")
        return pd.DataFrame()

    report = pd.DataFrame(edge_records)

    # Filter to meaningful edges
    report_filtered = report[report["best_edge"].abs() >= min_edge].copy()
    log.info(f"  Edges >= {min_edge*100:.0f}%: {len(report_filtered)}")

    # Sort by edge magnitude descending
    report_filtered = report_filtered.sort_values("best_edge", ascending=False)

    return report_filtered


def print_edge_summary(report: pd.DataFrame) -> None:
    """
    Prints a formatted edge report summary to console.

    This is the "money shot" output — clear, actionable, well-organized.

    Args:
        report: Edge report DataFrame from generate_edge_report()
    """
    if report.empty:
        print("\n📊 PropEdge Edge Report")
        print("  No edges found for today's games.")
        print("  Possible reasons: no games today, API key missing, or models need refresh.")
        return

    print(f"\n{'='*75}")
    print("PropEdge Edge Report")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*75}")

    # Summary counts
    strong = report[report["best_edge"] >= EDGE_THRESHOLD_STRONG]
    value = report[
        (report["best_edge"] >= EDGE_THRESHOLD_VALUE) &
        (report["best_edge"] < EDGE_THRESHOLD_STRONG)
    ]

    print(f"\n  STRONG VALUE (≥10% edge): {len(strong)}")
    print(f"  VALUE (5–10% edge):       {len(value)}")
    print(f"  Total flagged:            {len(report)}")

    # Detailed table for value bets and above
    print(f"\n{'─'*75}")
    print(f"{'PLAYER':<22} {'PROP':<16} {'LINE':>6} {'PRED':>7} {'OUR%':>7} "
          f"{'BOOK%':>7} {'EDGE':>8} {'RATING'}")
    print(f"{'─'*75}")

    for _, row in report[report["best_edge"] >= EDGE_THRESHOLD_VALUE].iterrows():
        edge_pct = f"{row['best_edge']*100:+.1f}%"
        our_pct = f"{row['our_prob_over']*100:.1f}%"
        book_pct = f"{row['book_true_prob_over']*100:.1f}%"
        direction = row["best_direction"]
        pred = f"{row['our_prediction']:.1f}"
        line = f"{row['book_line']:.1f}"

        print(
            f"{row['player_name'][:22]:<22} "
            f"{row['prop_type'][:16]:<16} "
            f"{line:>6} "
            f"{pred:>7} "
            f"{our_pct:>7} "
            f"{book_pct:>7} "
            f"{edge_pct:>8} "
            f"[{direction}] {row['rating']}"
        )

    print(f"{'─'*75}")
    print("\n⚠️  DISCLAIMER: This is a research tool, not financial advice.")
    print("   Past edges do not guarantee future profitability.")
    print("   All betting carries risk. Gamble responsibly.")

    # Print strongest single play
    if not report.empty:
        best = report.iloc[0]
        print(f"\n🏆 STRONGEST EDGE TODAY:")
        print(f"   {best['player_name']} — {best['prop_type'].upper()} "
              f"{best['best_direction']} {best['book_line']}")
        print(f"   Our prediction: {best['our_prediction']:.1f} "
              f"| Our P(over): {best['our_prob_over']*100:.1f}% "
              f"| Book P(over): {best['book_true_prob_over']*100:.1f}% "
              f"| Edge: {best['best_edge']*100:+.1f}%")


def main() -> None:
    """Entry point: generate and save edge report for today's games."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report = generate_edge_report(min_edge=0.03)

    if not report.empty:
        report.to_csv(EDGE_REPORT_PATH, index=False)
        log.info(f"\n✓ Edge report saved → {EDGE_REPORT_PATH}")

    print_edge_summary(report)

    # Final pipeline summary
    print(f"\n{'='*55}")
    print("PIPELINE SUMMARY")
    print(f"{'='*55}")
    if not report.empty:
        print(f"Total prop lines analyzed: {len(report)}")
        by_rating = report["rating"].value_counts()
        for rating, count in by_rating.items():
            print(f"  {rating}: {count}")
        print(f"\nEdge report: {EDGE_REPORT_PATH}")
    else:
        print("No edge report generated (no games or missing data).")


if __name__ == "__main__":
    main()
