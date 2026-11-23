import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

# Connect and read features table
conn = sqlite3.connect("data/nba_analytics.db")
df = pd.read_sql_query("SELECT * FROM nba_game_features", conn)
conn.close()

# Prepare features and target
feature_cols = [c for c in ["mkt_home_prob", "home_roll_win_rate"] if c in df.columns]
X = df[feature_cols].fillna(0.5)
y = df["home_win"]

# Split data into 80% train and 20% test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate model metrics
preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print("=== MODEL PERFORMANCE ===")
print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
print(f"Log Loss: {log_loss(y_test, probs):.4f}")

# Save predicted probabilities back into SQLite database
df["model_home_prob"] = model.predict_proba(X)[:, 1].round(4)
conn = sqlite3.connect("data/nba_analytics.db")
df.to_sql("nba_game_features", conn, if_exists="replace", index=False)
conn.close()

print("Model predictions saved to database table 'nba_game_features'")