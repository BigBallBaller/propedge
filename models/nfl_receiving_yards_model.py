"""
PropEdge — NFL Receiving Yards Model
=========================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python models/nfl_receiving_yards_model.py
    # Input:  data/processed/nfl_features_receiving_yards.csv
    # Output: models/saved/nfl_receiving_yards_model.pkl
    # Runtime: ~2–3 min

Receiving yards is the MOST PREDICTABLE of the three NFL skill position
props because:
1. Target share is relatively stable (WR1 typically gets 20–25% of targets)
2. Pass game is easier to plan around than run (more situational variance)
3. Air yards tell us about route depth — more air yards = bigger play potential

Best use case: Wide receivers with high, stable target share in high-total
games are the sweet spot for PropEdge edges.

Edge opportunities specific to receiving:
1. SLOT vs OUTSIDE: Slot WRs are more reliable in bad weather (shorter routes)
   but books don't always price the weather adjustment per route depth.
2. MATCHUP: A WR going against a cornerback coming off injury has a real edge.
   Our model picks this up indirectly via opponent defensive metrics.
3. BROKEN PLAYS: Not captured — some WRs have high air yards but low catch rate.
   Air yards share is a useful forward indicator but imperfect.

## INTERVIEW TALKING POINT:
- Target share is the single best football metric for WR/TE receiving props.
  It's essentially the "usage rate" equivalent — opportunity volume.
- TE receiving props are underpriced in some markets because TEs are harder
  to categorize. Travis Kelce gets WR1-level targets in a TE body.
- Air yards share captures scheme (how often is the play designed for this player
  vs. dump-offs). This is a sophisticated market signal most non-quant bettors ignore.
"""

import logging
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.base_model import PropModel
from features.nfl_features import RECEIVING_YARDS_FEATURES

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FEATURE_PATH = Path("data/processed/nfl_features_receiving_yards.csv")
RESULTS_PATH = Path("results/nfl_receiving_yards_predictions.csv")


def main() -> None:
    """Train and evaluate the NFL receiving yards prop model."""

    model = PropModel(
        prop_name="NFL Receiving Yards",
        sport="NFL",
        target_col="receiving_yards",
        feature_cols=list(RECEIVING_YARDS_FEATURES.keys()),
        n_cv_splits=4,
    )

    model.train(FEATURE_PATH, n_optuna_trials=40)

    try:
        df = pd.read_csv(FEATURE_PATH)
        available = [c for c in model.feature_cols if c in df.columns]
        X = df[available].dropna()
        preds_df = model.predict(X)

        for col in ["player_id", "player_display_name", "season", "week", "recent_team"]:
            if col in df.columns:
                preds_df[col] = df.loc[X.index, col].values

        preds_df["prop_type"] = "receiving_yards"
        preds_df["sport"] = "NFL"
        preds_df.to_csv(RESULTS_PATH, index=False)
        log.info(f"Predictions saved → {RESULTS_PATH}")

    except Exception as e:
        log.warning(f"Could not save predictions: {e}")

    print("\n## INTERVIEW TALKING POINT:")
    print("  • target_share_ROLL4 is the #1 SHAP feature — opportunity is everything.")
    print("  • TE vs WR requires separate model tuning in a production system.")
    print("  • air_yards_share captures scheme fit better than raw receiving stats.")


if __name__ == "__main__":
    main()
