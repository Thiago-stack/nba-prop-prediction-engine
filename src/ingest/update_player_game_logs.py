# src/ingest/update_player_game_logs.py
# Incremental updater: pulls only missing game dates from stats.nba.com, upserts into BigQuery,
# then refreshes team_game_logs + team_game_features for the current season.

import time
from datetime import date, timedelta, datetime
from typing import Optional

import pandas as pd
from requests.exceptions import ReadTimeout, ConnectionError

from nba_api.stats.endpoints import leaguegamelog
from google.cloud import bigquery

PROJECT_ID = "nba-prop-predictions"
DATASET = "nba_props"
TARGET_TABLE = "player_game_logs"
SEASON = "2025-26"

# How aggressively to chunk date-range calls (smaller = more reliable, slower)
CHUNK_DAYS = 3
MAX_RETRIES = 6
TIMEOUT_S = 180

# If your table is empty, where to start (safe buffer before season tip-off)
FALLBACK_START_DATE = date(2025, 10, 1)

# ----------------------------
# BigQuery helpers
# ----------------------------
def get_max_game_date(client: bigquery.Client) -> Optional[date]:
    query = f"""
    SELECT MAX(game_date) AS max_date
    FROM `{PROJECT_ID}.{DATASET}.{TARGET_TABLE}`
    WHERE season = '{SEASON}'
    """
    df = client.query(query).to_dataframe(create_bqstorage_client=False)
    max_date = df.loc[0, "max_date"]
    if pd.isna(max_date):
        return None
    return pd.to_datetime(max_date).date()


def load_to_staging(client: bigquery.Client, df: pd.DataFrame, staging_table_id: str) -> None:
    job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    job = client.load_table_from_dataframe(df, staging_table_id, job_config=job_config)
    job.result()


def merge_staging_into_target(client: bigquery.Client, staging_table_id: str, target_table_id: str) -> None:
    merge_sql = f"""
    MERGE `{target_table_id}` T
    USING `{staging_table_id}` S
      ON T.game_id = S.game_id AND T.player_id = S.player_id
    WHEN MATCHED THEN
      UPDATE SET
        game_date = S.game_date,
        season = S.season,
        player_name = S.player_name,
        team_id = S.team_id,
        team_abbr = S.team_abbr,
        opp_team_abbr = S.opp_team_abbr,
        is_home = S.is_home,
        minutes = S.minutes,
        pts = S.pts,
        reb = S.reb,
        ast = S.ast,
        fg3m = S.fg3m
    WHEN NOT MATCHED THEN
      INSERT (
        game_id, game_date, season,
        player_id, player_name,
        team_id, team_abbr, opp_team_abbr, is_home,
        minutes, pts, reb, ast, fg3m
      )
      VALUES (
        S.game_id, S.game_date, S.season,
        S.player_id, S.player_name,
        S.team_id, S.team_abbr, S.opp_team_abbr, S.is_home,
        S.minutes, S.pts, S.reb, S.ast, S.fg3m
      )
    """
    client.query(merge_sql).result()


def refresh_team_tables(client: bigquery.Client) -> None:
    team_game_logs_sql = f"""
    CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET}.team_game_logs` AS
    SELECT
      game_id,
      game_date,
      season,
      team_abbr,
      ANY_VALUE(opp_team_abbr) AS opp_team_abbr,
      ANY_VALUE(is_home) AS is_home,
      SUM(pts) AS team_pts,
      SUM(ast) AS team_ast,
      SUM(reb) AS team_reb,
      SUM(fg3m) AS team_fg3m,
      SUM(minutes) AS team_minutes_sum
    FROM `{PROJECT_ID}.{DATASET}.{TARGET_TABLE}`
    WHERE season = '{SEASON}'
    GROUP BY game_id, game_date, season, team_abbr;
    """

    team_game_features_sql = f"""
    CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET}.team_game_features` AS
    WITH base AS (
      SELECT *
      FROM `{PROJECT_ID}.{DATASET}.team_game_logs`
    ),
    rolling AS (
      SELECT
        game_id,
        game_date,
        season,
        team_abbr,
        opp_team_abbr,
        is_home,
        team_pts,
        AVG(team_pts) OVER (
          PARTITION BY team_abbr
          ORDER BY game_date
          ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS team_pts_for_10,
        AVG(team_pts) OVER (
          PARTITION BY team_abbr
          ORDER BY game_date
          ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS team_pts_for_5
      FROM base
    ),
    opp_allowed AS (
      SELECT
        r.*,
        o.team_pts AS opp_pts_allowed_in_game
      FROM rolling r
      JOIN base o
        ON r.game_id = o.game_id
       AND r.opp_team_abbr = o.team_abbr
    ),
    opp_rolling_allowed AS (
      SELECT
        game_id,
        game_date,
        season,
        team_abbr,
        opp_team_abbr,
        is_home,
        team_pts,
        team_pts_for_5,
        team_pts_for_10,
        AVG(opp_pts_allowed_in_game) OVER (
          PARTITION BY opp_team_abbr
          ORDER BY game_date
          ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS opp_pts_allowed_10,
        AVG(opp_pts_allowed_in_game) OVER (
          PARTITION BY opp_team_abbr
          ORDER BY game_date
          ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS opp_pts_allowed_5
      FROM opp_allowed
    )
    SELECT * FROM opp_rolling_allowed;
    """

    client.query(team_game_logs_sql).result()
    client.query(team_game_features_sql).result()


# ----------------------------
# NBA API incremental fetch
# ----------------------------
def fetch_player_gamelog_range(season: str, start: date, end: date) -> pd.DataFrame:
    """
    Fetch player game logs for a date range [start, end] inclusive.
    nba_api expects MM/DD/YYYY strings.
    """
    start_str = start.strftime("%m/%d/%Y")
    end_str = end.strftime("%m/%d/%Y")

    resp = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P",
        date_from_nullable=start_str,
        date_to_nullable=end_str,
        timeout=TIMEOUT_S,
    )
    return resp.get_data_frames()[0].copy()


def fetch_missing_since(season: str, start_date: date, end_date: date) -> pd.DataFrame:
    """
    Pull only new games from start_date..end_date in small chunks to avoid timeouts/resets.
    """
    all_chunks = []
    cur = start_date

    while cur <= end_date:
        chunk_end = min(cur + timedelta(days=CHUNK_DAYS - 1), end_date)

        success = False
        last_err = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # Small delay helps avoid rate limits / connection resets
                time.sleep(min(1.5 * attempt, 6))

                df_chunk = fetch_player_gamelog_range(season, cur, chunk_end)
                all_chunks.append(df_chunk)
                print(f"Fetched {len(df_chunk):,} rows for {cur} -> {chunk_end}")
                success = True
                break

            except (ReadTimeout, ConnectionError) as e:
                last_err = e
                wait = min(5 * attempt, 30)
                print(f"[Retry {attempt}/{MAX_RETRIES}] Range {cur}->{chunk_end} failed ({type(e).__name__}). Waiting {wait}s...")
                time.sleep(wait)

        if not success:
            # Try day-by-day before giving up
            print(f"Range {cur}->{chunk_end} failed repeatedly. Falling back to day-by-day...")
            day = cur
            while day <= chunk_end:
                day_success = False
                day_err = None
                for attempt in range(1, MAX_RETRIES + 1):
                    try:
                        time.sleep(min(1.5 * attempt, 6))
                        df_day = fetch_player_gamelog_range(season, day, day)
                        all_chunks.append(df_day)
                        print(f"Fetched {len(df_day):,} rows for {day} (day-by-day fallback)")
                        day_success = True
                        break
                    except (ReadTimeout, ConnectionError) as e:
                        day_err = e
                        wait = min(5 * attempt, 30)
                        print(f"[Retry {attempt}/{MAX_RETRIES}] Day {day} failed ({type(e).__name__}). Waiting {wait}s...")
                        time.sleep(wait)

            if not day_success:
                print(f"⚠️ Skipping day {day} after repeated failures: {day_err}")
            day += timedelta(days=1)

        # Move to next chunk after attempting day-by-day
        cur = chunk_end + timedelta(days=1)
        continue

    if not all_chunks:
        return pd.DataFrame()

    return pd.concat(all_chunks, ignore_index=True)


# ----------------------------
# Transform to your schema
# ----------------------------
def clean_and_select(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Convert nba_api LeagueGameLog schema to your BigQuery schema.
    """
    df = df_raw.copy()

    df["game_date"] = pd.to_datetime(df["GAME_DATE"]).dt.date
    df["season"] = SEASON
    df["player_id"] = df["PLAYER_ID"].astype("int64")
    df["player_name"] = df["PLAYER_NAME"].astype(str)
    df["team_id"] = df["TEAM_ID"].astype("int64")
    df["team_abbr"] = df["TEAM_ABBREVIATION"].astype(str)
    df["game_id"] = df["GAME_ID"].astype(str)

    matchup = df["MATCHUP"].astype(str)
    df["is_home"] = matchup.str.contains("vs")
    df["opp_team_abbr"] = matchup.str.split().str[-1]

    df["minutes"] = pd.to_numeric(df["MIN"], errors="coerce")

    df["pts"] = df["PTS"].astype("int64")
    df["reb"] = df["REB"].astype("int64")
    df["ast"] = df["AST"].astype("int64")
    df["fg3m"] = df["FG3M"].astype("int64")

    keep = [
        "game_id", "game_date", "season",
        "player_id", "player_name",
        "team_id", "team_abbr",
        "opp_team_abbr", "is_home",
        "minutes", "pts", "reb", "ast", "fg3m"
    ]

    df = df[keep].drop_duplicates(subset=["game_id", "player_id"]).reset_index(drop=True)
    return df


# ----------------------------
# Main
# ----------------------------
def main():
    client = bigquery.Client(project=PROJECT_ID)

    max_date = get_max_game_date(client)
    today = date.today()

    if max_date is None:
        start = FALLBACK_START_DATE
    else:
        start = max_date + timedelta(days=1)

    if start > today:
        print("No new dates to fetch. Data is up to date ✅")
        return

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Fetching missing games from {start} to {today}...")

    raw_new = fetch_missing_since(SEASON, start, today)

    if raw_new.empty:
        print("No rows returned from NBA API for that window. Possibly no games.")
        return

    df_new = clean_and_select(raw_new)
    print(f"Cleaned {len(df_new):,} rows (deduped on game_id, player_id)")

    target_table_id = f"{PROJECT_ID}.{DATASET}.{TARGET_TABLE}"
    staging_table_id = f"{PROJECT_ID}.{DATASET}._stg_player_game_logs"

    print("Loading staging table...")
    load_to_staging(client, df_new, staging_table_id)

    print("Merging staging -> target (upsert on game_id, player_id)...")
    merge_staging_into_target(client, staging_table_id, target_table_id)

    print("Refreshing team environment tables...")
    refresh_team_tables(client)

    print("Done ✅")


if __name__ == "__main__":
    main()