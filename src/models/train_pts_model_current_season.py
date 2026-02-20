import numpy as np
import pandas as pd
from google.cloud import bigquery
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import joblib
from pathlib import Path

PROJECT_ID = "nba-prop-predictions"
DATASET = "nba_props"
TABLE = "player_game_logs"
SEASON = "2025-26"

MODEL_PATH = Path("models")
MODEL_PATH.mkdir(exist_ok=True)

def load_and_feature() -> pd.DataFrame:
    client = bigquery.Client(project=PROJECT_ID)
    query = f"""
    SELECT
        p.*,
        t.team_pts_for_5,
        t.team_pts_for_10,
        t.opp_pts_allowed_5,
        t.opp_pts_allowed_10
    FROM `{PROJECT_ID}.{DATASET}.{TABLE}` p
    LEFT JOIN `{PROJECT_ID}.{DATASET}.team_game_features` t
        ON p.game_id = t.game_id
        AND p.team_abbr = t.team_abbr
    WHERE p.season = '{SEASON}'
    ORDER BY p.player_id, p.game_date
    """

    df = client.query(query).to_dataframe(create_bqstorage_client=False)

    league_avg_pts = df["team_pts_for_10"].mean()
    league_std_pts = df["team_pts_for_10"].std()

    df["team_pts_for_10_z"] = (
        df["team_pts_for_10"] - league_avg_pts
    ) / league_std_pts


    league_avg_allowed = df["opp_pts_allowed_10"].mean()
    league_std_allowed = df["opp_pts_allowed_10"].std()

    df["opp_pts_allowed_10_z"] = (
        df["opp_pts_allowed_10"] - league_avg_allowed
    ) / league_std_allowed

    df = df.sort_values(["player_id", "game_date"]).copy()
    g = df.groupby("player_id", group_keys=False)

    # Rolling points
    df["pts_mean_5"]  = g["pts"].apply(lambda s: s.shift(1).rolling(5).mean())
    df["pts_mean_10"] = g["pts"].apply(lambda s: s.shift(1).rolling(10).mean())
    df["pts_std_10"]  = g["pts"].apply(lambda s: s.shift(1).rolling(10).std())

    # Rolling minutes
    df["min_mean_5"]  = g["minutes"].apply(lambda s: s.shift(1).rolling(5).mean())
    df["min_mean_10"] = g["minutes"].apply(lambda s: s.shift(1).rolling(10).mean())

    # Minutes trend
    last5 = g["minutes"].apply(lambda s: s.shift(1).rolling(5).mean())
    prev5 = g["minutes"].apply(lambda s: s.shift(6).rolling(5).mean())
    df["min_trend_5"] = last5 - prev5

    # Rest / B2B
    df["prev_game_date"] = g["game_date"].shift(1)
    df["rest_days"] = (pd.to_datetime(df["game_date"]) - pd.to_datetime(df["prev_game_date"])).dt.days
    df["b2b_flag"] = (df["rest_days"] == 1).astype(int)

    # Readiness proxies
    df["mins_last1"] = g["minutes"].shift(1)
    df["pts_last1"] = g["pts"].shift(1)
    df["games_last10"] = g["minutes"].apply(lambda s: s.shift(1).rolling(10).count())

    df["min_drop_flag"] = (df["mins_last1"] < (df["min_mean_10"] - 8)).astype(int)


    # Model-ready rows
    df = df.dropna(subset=[
    "pts_mean_10","min_mean_10","pts_std_10","rest_days",
    "mins_last1","pts_last1","games_last10", "team_pts_for_5","team_pts_for_10_z",
    "opp_pts_allowed_5","opp_pts_allowed_10_z"]).copy()
    return df

def time_split(df: pd.DataFrame):
    # Simple time split: last 20% of dates as test
    df = df.sort_values("game_date")
    unique_dates = df["game_date"].unique()
    cutoff_idx = int(len(unique_dates) * 0.8)
    cutoff_date = unique_dates[cutoff_idx]

    train = df[df["game_date"] < cutoff_date].copy()
    test  = df[df["game_date"] >= cutoff_date].copy()
    return train, test, cutoff_date

if __name__ == "__main__":
    df = load_and_feature()

    features = [
    "pts_mean_5","pts_mean_10","pts_std_10",
    "min_mean_5","min_mean_10","min_trend_5",
    "rest_days","b2b_flag","is_home",
    "mins_last1","pts_last1","games_last10","min_drop_flag",
    "team_pts_for_5","team_pts_for_10_z",
    "opp_pts_allowed_5","opp_pts_allowed_10_z"
]

    X = df[features].astype(float)
    y = df["pts"].astype(float)

    train, test, cutoff_date = time_split(df)
    X_train, y_train = train[features].astype(float), train["pts"].astype(float)
    X_test, y_test   = test[features].astype(float),  test["pts"].astype(float)

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,          # smaller tree
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,       # L2 regularization
        reg_alpha=0.5,        # L1 regularization
        random_state=42
)


    model.fit(X_train, y_train)

    pred_train = model.predict(X_train)
    pred_test  = model.predict(X_test)

    print("Cutoff date:", cutoff_date)
    print("Train MAE:", mean_absolute_error(y_train, pred_train))
    print("Test  MAE:", mean_absolute_error(y_test, pred_test))

    # Save model + residuals for probability later
    residuals = (y_train - pred_train).values
    joblib.dump(model, MODEL_PATH / "xgb_pts_model.joblib")
    np.save(MODEL_PATH / "train_residuals.npy", residuals)
    joblib.dump(features, MODEL_PATH / "features_list.joblib")

    print("Saved model to models/xgb_pts_model.joblib")
