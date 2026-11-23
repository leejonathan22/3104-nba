import sqlite3
import numpy as np
import pandas as pd

# Connect and fetch predictions
conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

# Check for required columns
if "model_home_prob" not in df.columns or "is_test" not in df.columns:
    raise SystemExit("Run train_model.py first.")

test = df[df["is_test"] == 1].copy()

STAKE = 100
EDGE = 0.05

def payout(ml):
    """Profit on a winning $100 bet at American odds ml."""
    ml = float(ml)
    return STAKE * ml / 100 if ml > 0 else STAKE * 100 / abs(ml)


# If real home odds are missing, fall back to fair odds from market prob
def fair_ml(p):
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


test["bet_ml"] = test["home_ml"]
test.loc[test["bet_ml"].abs() < 100, "bet_ml"] = np.nan   # 0 or invalid odds -> treat as missing
missing = test["bet_ml"].isna()
test.loc[missing, "bet_ml"] = test.loc[missing, "mkt_home_prob"].apply(fair_ml)
if missing.any():
    print(f"Warning: {missing.sum()} games had no home moneyline; used no-vig fair odds.")

edge = test["model_home_prob"] - test["mkt_home_prob"]
print(f"Edge range: {edge.min():+.3f} to {edge.max():+.3f}")
print(f"Games with edge > 1%: {(edge > 0.01).sum()}, > 2%: {(edge > 0.02).sum()}, > 3%: {(edge > 0.03).sum()}")
bets = test[test["model_home_prob"] > test["mkt_home_prob"] + EDGE].copy()

#ROI using actual odds
bets["profit"] = np.where(bets["home_win"] == 1, bets["bet_ml"].apply(payout), -STAKE)

n = len(bets)
print("=== BACKTEST (test set only) ===")
print(f"Test games:          {len(test)}")
print(f"Min edge:            {EDGE:.0%}")
print(f"Bets placed:         {n}")
if n:
    wins = int(bets["home_win"].sum())
    breakeven = (1 / (1 + bets["bet_ml"].apply(payout) / STAKE)).mean()
    print(f"Bets won:            {wins} ({wins / n:.2%})")
    print(f"Break-even win rate: {breakeven:.2%}")
    print(f"Avg market prob:     {bets['mkt_home_prob'].mean():.3f}")
    print(f"Total profit:        ${bets['profit'].sum():,.0f} on ${n * STAKE:,} wagered")
    print(f"ROI:                 {bets['profit'].sum() / (n * STAKE):.2%}")