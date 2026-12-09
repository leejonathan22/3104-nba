import sqlite3
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

#split by date so we never train on future games
#first 80% = train, last 20% = test
df = df.sort_values("game_date").reset_index(drop=True)
cutoff = int(len(df) * 0.8)
df["is_test"] = (df.index >= cutoff).astype(int)

train = df[df["is_test"] == 0]
test = df[df["is_test"] == 1]
print("train:", train["game_date"].min(), "to", train["game_date"].max(), "-", len(train), "games")
print("test:", test["game_date"].min(), "to", test["game_date"].max(), "-", len(test), "games")

#only team stats, no odds (want the model to make its own prediction)
features = [
    "home_roll_win_rate", "away_roll_win_rate",
    "home_roll_pt_diff", "away_roll_pt_diff",
    "home_rest_days", "away_rest_days",
    "home_b2b", "away_b2b",
]

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(train[features], train["home_win"])

#model vs market on test games
model_probs = model.predict_proba(test[features])[:, 1]
mkt_probs = test["mkt_home_prob"].clip(0.01, 0.99)

model_acc = accuracy_score(test["home_win"], model_probs > 0.5)
model_ll = log_loss(test["home_win"], model_probs)
mkt_acc = accuracy_score(test["home_win"], mkt_probs > 0.5)
mkt_ll = log_loss(test["home_win"], mkt_probs)

print("\ntest set results:")
print("model  -> accuracy:", round(model_acc, 4), "log loss:", round(model_ll, 4))
print("market -> accuracy:", round(mkt_acc, 4), "log loss:", round(mkt_ll, 4))

#save predictions for every game back to the db
df["model_home_prob"] = model.predict_proba(df[features])[:, 1].round(4)
conn = sqlite3.connect("data/nba_analytics.db")
df.to_sql("nba_game_features", conn, if_exists="replace", index=False)
conn.close()
print("\nsaved predictions (is_test = 1 are the test games)")