import sqlite3
import pandas as pd

# Connect and fetch predictions
conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

# Check for required columns
if "model_home_prob" not in df.columns or "mkt_home_prob" not in df.columns:
    print("Please run train_model.py first to generate model probabilities!")
else:
    # Identify value bets (Model Probability exceeds Market Probability by 5%)
    edge_threshold = 0.05
    df["value_bet_home"] = df["model_home_prob"] > (df["mkt_home_prob"] + edge_threshold)

    value_bets = df[df["value_bet_home"]].copy()
    total_bets = len(value_bets)
    wins = value_bets["home_win"].sum()
    win_rate = wins / total_bets if total_bets > 0 else 0.0

    print("=== BACKTESTING RESULTS ===")
    print(f"Minimum Edge Required: {edge_threshold * 100}%")
    print(f"Total Value Bets Triggered: {total_bets}")
    print(f"Bets Won: {wins}")
    print(f"Model Win Rate on Value Bets: {win_rate:.2%}")