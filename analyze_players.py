import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent / "RR - Player list and Instructions (1)" / "Rajasthan Royals - Player List and Instructions"
PLAYER_LIST_PATH = BASE_DIR / "Player List.xlsx"
DATA_PACK_DIR = BASE_DIR / "Hackathon_data_pack"

stats = pd.read_csv(DATA_PACK_DIR / "player_match_stats.csv")
matches = pd.read_csv(DATA_PACK_DIR / "matches.csv")
players_meta = pd.read_csv(DATA_PACK_DIR / "players.csv")

stats = stats.merge(
    matches[["match_id", "match_format"]],
    on="match_id",
    how="left",
)
stats["match_date"] = pd.to_datetime(
    stats["match_date"], format="%d/%m/%y", errors="coerce"
)
stats = stats[stats["match_date"] >= pd.Timestamp("2023-01-01")]
stats = stats[stats["match_format"].isin(["T20I", "T20", "OTHER T20"])]

numeric_cols = [
    "balls_faced",
    "runs_scored",
    "overs_bowled",
    "runs_conceded",
    "wicket_taken",
    "dot_balls_bowled",
    "no_of_fours",
    "no_of_sixes",
]
stats[numeric_cols] = stats[numeric_cols].fillna(0)
stats["Dismissal_Status"] = stats["Dismissal_Status"].fillna(-1)


def overs_to_balls(overs: float) -> int:
    if pd.isna(overs):
        return 0
    whole = int(overs)
    frac = round(overs - whole, 2)
    balls = int(round(frac * 10))
    return whole * 6 + balls


stats["balls_bowled"] = stats["overs_bowled"].apply(overs_to_balls)

agg = (
    stats.groupby("player_name")
    .agg(
        matches=("match_id", "nunique"),
        innings_batted=("balls_faced", lambda x: (x > 0).sum()),
        total_runs=("runs_scored", "sum"),
        balls_faced=("balls_faced", "sum"),
        dismissals=("Dismissal_Status", lambda x: (x == 2).sum()),
        not_outs=("Dismissal_Status", lambda x: (x == 0).sum()),
        fifties=("runs_scored", lambda x: (x >= 50).sum()),
        thirties=("runs_scored", lambda x: ((x >= 30) & (x < 50)).sum()),
        fours=("no_of_fours", "sum"),
        sixes=("no_of_sixes", "sum"),
        innings_bowled=("balls_bowled", lambda x: (x > 0).sum()),
        balls_bowled=("balls_bowled", "sum"),
        wickets=("wicket_taken", "sum"),
        runs_conceded=("runs_conceded", "sum"),
        dot_balls=("dot_balls_bowled", "sum"),
    )
    .reset_index()
)

agg["strike_rate"] = np.where(
    agg["balls_faced"] > 0,
    agg["total_runs"] / agg["balls_faced"] * 100,
    np.nan,
)
agg["batting_average"] = np.where(
    agg["dismissals"] > 0,
    agg["total_runs"] / agg["dismissals"],
    np.nan,
)
agg["boundary_pct"] = np.where(
    agg["balls_faced"] > 0,
    (agg["fours"] + agg["sixes"]) / agg["balls_faced"] * 100,
    np.nan,
)
agg["balls_per_boundary"] = np.where(
    agg["balls_faced"] > 0,
    agg["balls_faced"] / np.maximum(agg["fours"] + agg["sixes"], 1),
    np.nan,
)
agg["economy"] = np.where(
    agg["balls_bowled"] > 0,
    agg["runs_conceded"] / (agg["balls_bowled"] / 6),
    np.nan,
)
agg["bowling_strike_rate"] = np.where(
    agg["wickets"] > 0,
    agg["balls_bowled"] / agg["wickets"],
    np.nan,
)
agg["bowling_average"] = np.where(
    agg["wickets"] > 0,
    agg["runs_conceded"] / agg["wickets"],
    np.nan,
)
agg["dot_ball_pct"] = np.where(
    agg["balls_bowled"] > 0,
    agg["dot_balls"] / agg["balls_bowled"] * 100,
    np.nan,
)

player_list = pd.read_excel(PLAYER_LIST_PATH)
player_list["Player Name"] = player_list["Player Name"].str.strip()
agg["player_name"] = agg["player_name"].str.strip()

merged = player_list.merge(
    agg,
    left_on="Player Name",
    right_on="player_name",
    how="left",
)

merged = merged.merge(
    players_meta[
        [
            "player_name",
            "bowling_type",
            "batting_type",
            "is_wicket_keeper",
            "nationality",
        ]
    ].rename(columns={"player_name": "meta_name"}),
    left_on="Player Name",
    right_on="meta_name",
    how="left",
)

merged.drop(columns=["meta_name"], inplace=True)
output_path = BASE_DIR / "player_metrics.csv"
merged.to_csv(output_path, index=False)

summary = {
    "total_players": len(player_list),
    "with_stats": int(merged["matches"].notna().sum()),
    "without_stats": int(merged["matches"].isna().sum()),
}

print(summary)
print("Top batters by runs")
print(
    merged.sort_values(by="total_runs", ascending=False)
    .head(15)[
        [
            "Player Name",
            "Category",
            "Base Price",
            "total_runs",
            "strike_rate",
            "batting_average",
            "matches",
        ]
    ]
    .to_string(index=False)
)

print("\nTop bowlers by wickets")
print(
    merged.sort_values(by="wickets", ascending=False)
    .head(15)[
        [
            "Player Name",
            "Category",
            "Base Price",
            "wickets",
            "economy",
            "bowling_average",
            "matches",
        ]
    ]
    .to_string(index=False)
)
