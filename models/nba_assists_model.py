"""
PropEdge — NBA Assists Model
================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python models/nba_assists_model.py
    # Input:  data/processed/nba_features_assists.csv
    # Output: models/saved/nba_assists_model.pkl
    # Runtime: ~2–4 min

Assists are the MOST TEAM-DEPENDENT of all NBA props. A point guard's
assists depend not just on his playmaking but on whether his teammates
can finish. Kawhi Leonard missing means Luka loses 1–2 easy dimes.

This creates a paradox: assists are somewhat predictable for elite
playmakers who always have the ball, but teammate availability (which
changes with injuries) is a major source of noise we can't fully capture
without real-time lineup data.

## INTERVIEW TALKING POINT:
- For assists, missing injury data hurts us MORE than for points/rebounds.
- The key unmodeled feature: "how many talented finishers are healthy?"
  A PG on a depleted roster is the primary scorer, not the distributor.
- Usage rate strongly predicts assists: players who touch the ball on more
  possessions naturally generate more assist opportunities.
"""

import logging
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.base_model import PropModel
from features.nba_features import ASSISTS_FEATURES

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FEATURE_PATH = Path("data/processed/nba_features_assists.csv")
RESULTS_PATH = Path("results/nba_assists_predictions.csv")


def main() -> None:
    """Train and evaluate the NBA assists prop model."""

    model = PropModel(
        prop_name="NBA Assists",
        sport="NBA",
        target_col="AST",
        feature_cols=list(ASSISTS_FEATURES.keys()),
        n_cv_splits=5,
    )

    model.train(FEATURE_PATH, n_optuna_trials=50)

    try:
        df = pd.read_csv(FEATURE_PATH)
        available = [c for c in model.feature_cols if c in df.columns]
        X = df[available].dropna()
        preds_df = model.predict(X)

        for col in ["PLAYER_ID", "PLAYER_NAME", "GAME_DATE", "OPPONENT"]:
            if col in df.columns:
                preds_df[col] = df.loc[X.index, col].values

        preds_df["prop_type"] = "assists"
        preds_df["sport"] = "NBA"
        preds_df.to_csv(RESULTS_PATH, index=False)
        log.info(f"Predictions saved → {RESULTS_PATH}")

    except Exception as e:
        log.warning(f"Could not save predictions: {e}")

    print("\n## INTERVIEW TALKING POINT:")
    print("  • Assists is the prop type with highest team-context dependency.")
    print("  • Future improvement: add a 'key teammate availability' binary feature.")
    print("  • High assist games correlate with blowouts (garbage time dimes) — noisy signal.")


if __name__ == "__main__":
    main()
