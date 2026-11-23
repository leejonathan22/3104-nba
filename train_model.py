import sqlite3
import pandas as pd
import numpy as np  
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

# Connect and read features table
conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

# time-based split (train on earlier games, test on the most recent 20%)
if "game_date" in df.columns:
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values("game_date").reset_index(drop=True)
cut = int(len(df) * 0.8)
df["is_test"] = 0
df.loc[cut:, "is_test"] = 1
train, test = df[df.is_test == 0], df[df.is_test == 1]
if "game_date" in df.columns:
    print(f"Train: {train.game_date.min().date()} to {train.game_date.max().date()} ({len(train)} games)")
    print(f"Test:  {test.game_date.min().date()} to {test.game_date.max().date()} ({len(test)} games)")

feature_cols = [c for c in ["home_roll_win_rate"] if c in df.columns]

def prep(d):
   return d[feature_cols].fillna(0.5)


model = LogisticRegression()
model.fit(prep(train), train["home_win"])

probs = model.predict_proba(prep(test))[:, 1]
mkt = test["mkt_home_prob"].clip(0.01, 0.99)

#benchmark against the market
print("\n=== TEST SET PERFORMANCE ===")
print(f"Model  accuracy: {accuracy_score(test.home_win, probs > 0.5):.4f}   log loss: {log_loss(test.home_win, probs):.4f}")
print(f"Market accuracy: {accuracy_score(test.home_win, mkt > 0.5):.4f}   log loss: {log_loss(test.home_win, mkt):.4f}")
print("(Model needs LOWER log loss than market to be adding information)")

df["model_home_prob"] = model.predict_proba(prep(df))[:, 1].round(4)
out = df.copy()
if "game_date" in out.columns:
    out["game_date"] = out["game_date"].astype(str)
conn = sqlite3.connect("data/nba_analytics.db")
out.to_sql("nba_game_features", conn, if_exists="replace", index=False)
conn.close()
print("\nPredictions saved (is_test=1 marks held-out games)")