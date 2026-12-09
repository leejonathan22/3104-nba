import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss

#colors for slides
navy = "#1B2A41"
orange = "#E8702A"
gray = "#9AA3AE"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 13
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

stake = 100
min_edge = 0.05

conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

test = df[df["is_test"] == 1].copy()

p = test["mkt_home_prob"]
fair_odds = np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)
bad_odds = test["home_ml"].isna() | (test["home_ml"].abs() < 100)
ml = np.where(bad_odds, fair_odds, test["home_ml"])
test["home_pay"] = np.where(ml > 0, stake * ml / 100, stake * 100 / np.abs(ml))


def get_profits(mask):
    b = test[mask]
    return np.where(b["home_win"] == 1, b["home_pay"], -stake)


edge = test["model_home_prob"] - test["mkt_home_prob"]

strategies = {
    "Bet every\nhome team": get_profits(np.ones(len(test), bool)),
    "Bet home when\nmarket favors": get_profits(test["mkt_home_prob"] > 0.5),
    "Our model\n(5-pt edge)": get_profits(edge > min_edge),
}

#bootstrap 95% CI for each strategy's ROI
rng = np.random.default_rng(0)
rois = {}
print("strategy ROI on test set:")
for name, pr in strategies.items():
    boots = []
    for i in range(5000):
        sample = rng.choice(pr, len(pr))
        boots.append(sample.mean() / stake)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    roi = pr.mean() / stake
    rois[name] = (roi, lo, hi)
    print(" ", name.replace("\n", " "), "| n =", len(pr), "| ROI =", round(roi * 100, 2),
          "% | CI:", round(lo * 100, 2), "to", round(hi * 100, 2))

print("\nedge threshold sweep:")
for e in [0.0, 0.02, 0.05, 0.08, 0.10, 0.15]:
    pr = get_profits(edge > e)
    print("  edge >", e, "bets:", len(pr), "ROI:", round(pr.mean() / stake * 100, 2), "%")


#ROI bars with error bars
names = list(rois.keys())
vals = []
err_low = []
err_high = []
for k in names:
    roi, lo, hi = rois[k]
    vals.append(roi * 100)
    err_low.append((roi - lo) * 100)
    err_high.append((hi - roi) * 100)

fig, ax = plt.subplots(figsize=(6, 4.9), dpi=150)
ax.bar(names, vals, color=[gray, gray, orange], width=0.45,
       yerr=[err_low, err_high], capsize=6, ecolor="#555")
for i in range(len(vals)):
    ax.text(i + 0.3, vals[i] / 2, f"{vals[i]:+.1f}%", ha="left", va="center",
            fontsize=13, fontweight="bold")
ax.axhline(0, color="#333", lw=1)
ax.set_ylabel("ROI on test games (%)")
ax.set_title("ROI with 95% bootstrap interval", loc="left", color=navy, fontsize=13)
plt.tight_layout()
plt.savefig("roi.png")
plt.close()


#cumulative profit over time for model bets
model_bets = test[edge > min_edge].sort_values("game_date").copy()
model_bets["profit"] = np.where(model_bets["home_win"] == 1, model_bets["home_pay"], -stake)
model_bets["cum_profit"] = model_bets["profit"].cumsum()
model_bets["date"] = pd.to_datetime(model_bets["game_date"])
final = model_bets["cum_profit"].iloc[-1]

fig, ax = plt.subplots(figsize=(6, 4.9), dpi=150)
ax.plot(model_bets["date"], model_bets["cum_profit"], color=orange, lw=2)
ax.axhline(0, color="#333", lw=1)
ax.set_ylabel("Cumulative profit ($100 per bet)")
ax.set_title(f"Our model: {len(model_bets):,} bets, final ${final:,.0f}",
             loc="left", color=navy, fontsize=13)
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("cumulative_profit.png")
plt.close()
print("\ncumulative profit: min", round(model_bets["cum_profit"].min()),
      "max", round(model_bets["cum_profit"].max()), "final", round(final))


#calibration, model vs sportsbooks
bins = np.linspace(0, 1, 11)
fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=150)
ax.plot([0, 1], [0, 1], "--", color=gray, lw=1, label="Perfect")

print("\ncalibration by predicted prob bin:")
for col, color, label in [("mkt_home_prob", navy, "Sportsbooks"),
                          ("model_home_prob", orange, "Our model")]:
    grouped = test.groupby(pd.cut(test[col], bins), observed=True)
    g = grouped.agg(pred=(col, "mean"), act=("home_win", "mean"), n=("home_win", "size"))
    g = g[g["n"] >= 30]  
    ax.plot(g["pred"], g["act"], "o-", color=color, lw=2, ms=7, label=label)
    print(label)
    print(g.round(3).to_string())

ax.set_xlabel("Predicted home win probability")
ax.set_ylabel("Actual home win rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig("calibration.png")
plt.close()


#how much the model and market disagree
print("\nmean abs diff model vs market:", round(edge.abs().mean(), 3))
print("model bets -> avg model prob:", round(model_bets["model_home_prob"].mean(), 3),
      "avg market prob:", round(model_bets["mkt_home_prob"].mean(), 3),
      "actual win rate:", round(model_bets["home_win"].mean(), 3))
print("overall home win rate (test):", round(test["home_win"].mean(), 3))


#rows before vs after dedupe
odds = pd.read_csv("data/nba_betting_money_line.csv", usecols=["game_id"])
odds_rows = len(odds)
n_games = len(df)
bar_labels = [f"{odds_rows:,}\n(1 row per book)", f"{n_games:,}\n(1 row per game)"]

fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)
bars = ax.bar(["Raw rows", "After cleaning"], [odds_rows, n_games],
              color=[gray, navy], width=0.55)
for bar, text in zip(bars, bar_labels):
    x = bar.get_x() + bar.get_width() / 2
    y = bar.get_height() + odds_rows * 0.02
    ax.text(x, y, text, ha="center", va="bottom", fontsize=12)
ax.set_ylim(0, odds_rows * 1.2)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title(f"Each game appeared ~{odds_rows / n_games:.0f}x", fontsize=13, color=navy, loc="left")
plt.tight_layout()
plt.savefig("dedupe.png")
plt.close()
print("\ndedupe:", odds_rows, "odds rows ->", n_games, "games")


#log loss across model versions
v3_model = log_loss(test["home_win"], test["model_home_prob"])
v3_mkt = log_loss(test["home_win"], test["mkt_home_prob"].clip(0.01, 0.99))

labels = ["v1: odds +\nwin rate", "v2: win rate\nonly", "v3: final\n(8 stats)"]
model_ll = [0.5918, 0.656, v3_model]
mkt_ll = [0.5913, 0.592, v3_mkt]

x = np.arange(len(labels))
w = 0.36
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
ax.bar(x - w / 2, model_ll, w, color=orange, label="Our model")
ax.bar(x + w / 2, mkt_ll, w, color=navy, label="Sportsbooks")
for i in range(len(labels)):
    ax.text(i - w / 2, model_ll[i] + 0.003, f"{model_ll[i]:.3f}", ha="center", fontsize=11)
    ax.text(i + w / 2, mkt_ll[i] + 0.003, f"{mkt_ll[i]:.3f}", ha="center", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0.55, 0.68)
ax.set_ylabel("Log loss (lower = better)")
ax.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig("iterations.png")
plt.close()
print("v3 log loss -> model:", round(v3_model, 4), "market:", round(v3_mkt, 4))