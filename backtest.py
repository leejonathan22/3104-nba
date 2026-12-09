import sqlite3
import numpy as np
import pandas as pd

#betting settings
stake = 100
min_edge = 0.05

conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

if "model_home_prob" not in df.columns:
    print("no model probs found, run train_model.py first")
    raise SystemExit

test = df[df["is_test"] == 1].copy()

#if home odds are missing, use no-vig odds from market prob
p = test["mkt_home_prob"]
fav_odds = -100 * p / (1 - p)
dog_odds = 100 * (1 - p) / p
fair_odds = np.where(p >= 0.5, fav_odds, dog_odds)

bad_odds = test["home_ml"].isna() | (test["home_ml"].abs() < 100)
test["bet_ml"] = np.where(bad_odds, fair_odds, test["home_ml"])
if bad_odds.sum() > 0:
    print("warning:", bad_odds.sum(), "games had bad odds, used fair odds")


def payout(ml):
    #profit on a winning bet at american odds
    if ml > 0:
        return stake * ml / 100
    else:
        return stake * 100 / abs(ml)


test["win_payout"] = test["bet_ml"].apply(payout)

edge = test["model_home_prob"] - test["mkt_home_prob"]
print("edge range:", round(edge.min(), 3), "to", round(edge.max(), 3))

bets = test[edge > min_edge].copy()
bets["profit"] = np.where(bets["home_win"] == 1, bets["win_payout"], -stake)

n = len(bets)
print("\nbacktest results (test set)")
print("test games:", len(test))
print("min edge:", min_edge)
print("bets placed:", n)

if n > 0:
    wins = int(bets["home_win"].sum())
    total_profit = bets["profit"].sum()
    wagered = n * stake
    # win rate needed to break even at the odds we bet
    breakeven = (stake / (stake + bets["win_payout"])).mean()

    print("bets won:", wins, f"({wins / n * 100:.1f}%)")
    print("breakeven win rate:", f"{breakeven * 100:.1f}%")
    print("avg market prob:", round(bets["mkt_home_prob"].mean(), 3))
    print(f"total profit: ${total_profit:.2f} on ${wagered} wagered")
    print("ROI:", round(total_profit / wagered * 100, 2), "%")