from google.cloud import bigquery
import pandas as pd
import numpy as np
import joblib

PROJECT_ID = "nba-prop-predictions"
DATASET = "nba_props"
TABLE = "player_game_logs"
SEASON = "2025-26"
MODEL_PATH = "models"

_LEAGUE_STATS = None

def _get_league_env_stats(client):
    global _LEAGUE_STATS

    if _LEAGUE_STATS is None:
        df = client.query(f"""
            SELECT
              AVG(team_pts_for_10) AS m_team,
              STDDEV_SAMP(team_pts_for_10) AS s_team,
              AVG(opp_pts_allowed_10) AS m_opp,
              STDDEV_SAMP(opp_pts_allowed_10) AS s_opp
            FROM `{PROJECT_ID}.{DATASET}.team_game_features`
            WHERE season = '{SEASON}'
        """).to_dataframe(create_bqstorage_client=False)

        _LEAGUE_STATS = (
            float(df.loc[0, "m_team"]),
            float(df.loc[0, "s_team"]) or 1.0,
            float(df.loc[0, "m_opp"]),
            float(df.loc[0, "s_opp"]) or 1.0,
        )

    return _LEAGUE_STATS

def _load_player_recent_games(client: bigquery.Client, player_name: str, n_games: int = 25) -> pd.DataFrame:
    query = f"""
    SELECT *
    FROM `{PROJECT_ID}.{DATASET}.{TABLE}`
    WHERE season = '{SEASON}'
      AND player_name = @player_name
    ORDER BY game_date DESC
    LIMIT {n_games}
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("player_name", "STRING", player_name)]
    )
    df = client.query(query, job_config=job_config).to_dataframe(create_bqstorage_client=False)
    return df.sort_values("game_date")


def _latest_team_pts_for(client: bigquery.Client, team_abbr: str) -> tuple[float, float]:
    query = f"""
    SELECT team_pts_for_5, team_pts_for_10
    FROM `{PROJECT_ID}.{DATASET}.team_game_features`
    WHERE season = '{SEASON}' AND team_abbr = @team
    ORDER BY game_date DESC
    LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("team", "STRING", team_abbr)]
    )
    df = client.query(query, job_config=job_config).to_dataframe(create_bqstorage_client=False)
    return float(df.loc[0, "team_pts_for_5"]), float(df.loc[0, "team_pts_for_10"])


def _latest_opp_allowed(client: bigquery.Client, opp_abbr: str) -> tuple[float, float]:
    query = f"""
    SELECT opp_pts_allowed_5, opp_pts_allowed_10
    FROM `{PROJECT_ID}.{DATASET}.team_game_features`
    WHERE season = '{SEASON}' AND opp_team_abbr = @opp
    ORDER BY game_date DESC
    LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("opp", "STRING", opp_abbr)]
    )
    df = client.query(query, job_config=job_config).to_dataframe(create_bqstorage_client=False)
    return float(df.loc[0, "opp_pts_allowed_5"]), float(df.loc[0, "opp_pts_allowed_10"])

def predict_probability_next_game(player_name: str, line: float, opp_team_abbr: str, is_home: bool):
    client = bigquery.Client(project=PROJECT_ID)

    model = joblib.load(f"{MODEL_PATH}/xgb_pts_model.joblib")
    residuals = np.load(f"{MODEL_PATH}/train_residuals.npy")
    features = joblib.load(f"{MODEL_PATH}/features_list.joblib")

    df = _load_player_recent_games(client, player_name, n_games=25)
    if df.empty or len(df) < 12:
        raise ValueError("Not enough recent games to compute rolling features (need ~12+).")

    # Build rolling features using the latest AVAILABLE game as context
    df = df.sort_values("game_date").copy()

    # Player rolling
    df["pts_mean_5"] = df["pts"].shift(1).rolling(5).mean()
    df["pts_mean_10"] = df["pts"].shift(1).rolling(10).mean()
    df["pts_std_10"] = df["pts"].shift(1).rolling(10).std()

    df["min_mean_5"] = df["minutes"].shift(1).rolling(5).mean()
    df["min_mean_10"] = df["minutes"].shift(1).rolling(10).mean()

    last5 = df["minutes"].shift(1).rolling(5).mean()
    prev5 = df["minutes"].shift(6).rolling(5).mean()
    df["min_trend_5"] = last5 - prev5

    # Readiness proxies
    df["mins_last1"] = df["minutes"].shift(1)
    df["pts_last1"] = df["pts"].shift(1)
    df["games_last10"] = df["minutes"].shift(1).rolling(10).count()
    df["min_drop_flag"] = (df["mins_last1"] < (df["min_mean_10"] - 8)).astype(int)

    # Rest: for "next game", we don't know the date here, so we set conservative defaults:
    # You can upgrade later by adding schedule data.
    rest_days = 2
    b2b_flag = 0

    # Use the latest computed row (most recent game context)
    row = df.iloc[-1].copy()

    # Override matchup inputs for the hypothetical next game
    row["opp_team_abbr"] = opp_team_abbr
    row["is_home"] = bool(is_home)
    row["rest_days"] = rest_days
    row["b2b_flag"] = b2b_flag

    # Pull environment / defense (latest available)
    team_for_5, team_for_10 = _latest_team_pts_for(client, row["team_abbr"])
    opp_allowed_5, opp_allowed_10 = _latest_opp_allowed(client, opp_team_abbr)

    row["team_pts_for_5"] = team_for_5
    row["team_pts_for_10"] = team_for_10
    row["opp_pts_allowed_5"] = opp_allowed_5
    row["opp_pts_allowed_10"] = opp_allowed_10

    # If your model expects z-scored versions, compute them here (optional).
    # For now, only do this if those columns are in your features list.
    if "team_pts_for_10_z" in features or "opp_pts_allowed_10_z" in features:
        # league stats from table (simple, good enough for MVP)
        m_team, s_team, m_opp, s_opp = _get_league_env_stats(client)

        row["team_pts_for_10_z"] = (row["team_pts_for_10"] - m_team) / (s_team if s_team else 1.0)
        row["opp_pts_allowed_10_z"] = (row["opp_pts_allowed_10"] - m_opp) / (s_opp if s_opp else 1.0)

    # Build X in correct order
    missing = [c for c in features if c not in row.index]
    if missing:
        raise ValueError(f"Missing features required by model: {missing}")

    X = row[features].values.reshape(1, -1).astype(float)
    pred_mean = float(model.predict(X)[0])

    # Safety cap (same idea as before)
    pts_mean_10 = float(row["pts_mean_10"])
    cap = pts_mean_10 + 10.0
    pred_mean_capped = min(pred_mean, cap)

    simulated = pred_mean_capped + residuals
    p_over = float((simulated > line).mean())

    if p_over >= 0.57:
        rec = "OVER"
    elif p_over <= 0.43:
        rec = "UNDER"
    else:
        rec = "NO BET"

    return {
    "player": player_name,
    "team": row["team_abbr"],
    "opponent": opp_team_abbr,
    "is_home": bool(is_home),
    "predicted_points": pred_mean_capped,
    "raw_predicted_points": pred_mean,
    "cap": cap,
    "line": float(line),
    "p_over": p_over,
    "p_under": 1 - p_over,
    "recommendation": rec,
    "team_pts_for_5": float(row["team_pts_for_5"]),
    "team_pts_for_10": float(row["team_pts_for_10"]),
    "opp_pts_allowed_5": float(row["opp_pts_allowed_5"]),
    "opp_pts_allowed_10": float(row["opp_pts_allowed_10"]),
    "pts_mean_10": pts_mean_10,
    "min_mean_10": float(row["min_mean_10"]),
    }

