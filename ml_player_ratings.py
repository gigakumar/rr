"""Machine learning pipeline to score Rajasthan Royals auction targets.

This script:
1. Loads pre-aggregated player performance metrics (see analyze_players.py).
2. Computes tag-specific ratings (batter, bowler, allrounder, wicketkeeper).
3. Evaluates multiple ensemble regressors (RandomForest, Gradient Boosting variants, stacking) on recent auction outcomes to estimate market value.
4. Generates overall suitability scores, highlights roster gaps for RR, and records model comparison metrics.

Outputs:
- ml_player_scores.csv : per-player ratings & predicted price.
- rr_team_gap_analysis.json : summary of current squad strengths & gaps.
- Prints top recommended domestic & overseas candidates based on constraints.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor,
)
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from difflib import get_close_matches

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "RR - Player list and Instructions (1)" / "Rajasthan Royals - Player List and Instructions"
PLAYER_LIST_PATH = DATA_DIR / "Player List.xlsx"
METRICS_PATH = DATA_DIR / "player_metrics.csv"
AUCTION_SUMMARY_PATH = DATA_DIR / "Hackathon_data_pack" / "auction_summary.csv"
PLAYER_STATS_PATH = DATA_DIR / "Hackathon_data_pack" / "player_match_stats.csv"
MATCHES_PATH = DATA_DIR / "Hackathon_data_pack" / "matches.csv"
PLAYER_META_PATH = DATA_DIR / "Hackathon_data_pack" / "players.csv"
OUTPUT_SCORES = BASE_DIR / "ml_player_scores.csv"
OUTPUT_TEAM_GAPS = BASE_DIR / "rr_team_gap_analysis.json"

CURRENT_RR_SQUAD = [
    "Dhruv Jurel",
    "Donovan Ferreira",
    "Jofra Archer",
    "Kwena Maphaka",
    "Lhuan-Dre Pretorious",
    "Nandre Burger",
    "Ravindra Jadeja",
    "Riyan Parag",
    "Sam Curran",
    "Sandeep Sharma",
    "Shimron Hetmyer",
    "Shubham Dubey",
    "Tushar Deshpande",
    "Vaibhav Suryavanshi",
    "Yashaswi Jaiswal",
    "Yudhvir Charak",
]

Purse_Remaining = 16.05  # Cr as per instructions
MAX_SLOTS = 9
MAX_OVERSEAS_SLOTS = 1


@dataclass
class ModelCandidate:
    name: str
    builder: Callable[[], Any]
    mae: float
    r2: float


def robust_minmax(series: pd.Series, low_quantile: float = 0.05, high_quantile: float = 0.95) -> pd.Series:
    """Scale a numeric series to 0-1 using quantile clipping to reduce outlier impact."""

    col = series.replace([np.inf, -np.inf], np.nan)
    q_low = col.quantile(low_quantile)
    q_high = col.quantile(high_quantile)
    if pd.isna(q_low) or pd.isna(q_high) or q_low == q_high:
        return pd.Series(0.0, index=series.index)
    scaled = (col.clip(q_low, q_high) - q_low) / (q_high - q_low)
    return scaled.fillna(0).clip(0, 1)


def overs_to_balls(overs: float) -> int:
    if pd.isna(overs):
        return 0
    whole = int(overs)
    fractional = round(overs - whole, 2)
    balls = int(round(fractional * 10))
    return whole * 6 + balls


def load_data() -> Dict[str, pd.DataFrame]:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            "Expected player_metrics.csv. Run analyze_players.py first to build the metrics file."
        )

    metrics = pd.read_csv(METRICS_PATH)
    metrics["Player Name"] = metrics["Player Name"].str.strip()
    metrics["Category"] = metrics["Category"].str.strip()

    player_list = pd.read_excel(PLAYER_LIST_PATH)
    player_list["Player Name"] = player_list["Player Name"].str.strip()

    auction_summary = pd.read_csv(AUCTION_SUMMARY_PATH)
    auction_summary["name"] = auction_summary["name"].str.strip()
    auction_summary["role"] = auction_summary["role"].str.strip().str.upper()
    auction_summary["final_price"] = auction_summary["final_price"].fillna(0)
    auction_summary["base_price"] = auction_summary["base_price"].fillna(0)

    # take the most recent (highest year) record per player favouring sold entries
    auction_summary = auction_summary.sort_values(
        by=["name", "final_price", "year"], ascending=[True, False, False]
    )
    auction_latest = auction_summary.groupby("name", as_index=False).first()
    auction_latest.rename(columns={"name": "Player Name", "role": "Auction Role"}, inplace=True)
    auction_latest["final_price_cr"] = auction_latest["final_price"] / 1e7
    auction_latest["base_price_cr"] = auction_latest["base_price"] / 1e7

    player_stats = pd.read_csv(PLAYER_STATS_PATH)
    matches = pd.read_csv(MATCHES_PATH)
    player_meta = pd.read_csv(PLAYER_META_PATH)
    player_meta["player_name"] = player_meta["player_name"].str.strip()

    return {
        "metrics": metrics,
        "player_list": player_list,
        "auction": auction_latest,
        "player_stats": player_stats,
        "matches": matches,
        "player_meta": player_meta,
    }


def aggregate_full_metrics(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    stats = data["player_stats"].copy()
    matches = data["matches"][['match_id', 'match_format']].copy()

    stats = stats.merge(matches, on="match_id", how="left", suffixes=("", "_match"))
    stats["match_date"] = pd.to_datetime(stats["match_date"], format="%d/%m/%y", errors="coerce")
    stats = stats[stats["match_date"] >= pd.Timestamp("2023-01-01")]

    stats["match_format"] = stats["match_format"].str.upper().str.strip()
    stats = stats[stats["match_format"].isin(["T20I", "T20", "OTHER T20"])]

    numeric_cols = [
        "runs_scored",
        "balls_faced",
        "no_of_sixes",
        "no_of_fours",
        "overs_bowled",
        "runs_conceded",
        "wicket_taken",
        "maiden_overs_bowled",
        "dot_balls_bowled",
        "number_of_catches_taken",
        "number_of_stumping",
    ]
    stats[numeric_cols] = stats[numeric_cols].fillna(0)
    stats["Dismissal_Status"] = stats["Dismissal_Status"].fillna(-1)
    stats["balls_bowled"] = stats["overs_bowled"].apply(overs_to_balls)

    grouped = (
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

    grouped["strike_rate"] = np.where(
        grouped["balls_faced"] > 0,
        grouped["total_runs"] / grouped["balls_faced"] * 100,
        0,
    )
    grouped["batting_average"] = np.where(
        grouped["dismissals"] > 0,
        grouped["total_runs"] / grouped["dismissals"],
        0,
    )
    grouped["balls_per_boundary"] = np.where(
        (grouped["fours"] + grouped["sixes"]) > 0,
        grouped["balls_faced"] / (grouped["fours"] + grouped["sixes"]),
        np.nan,
    )
    grouped["economy"] = np.where(
        grouped["balls_bowled"] > 0,
        grouped["runs_conceded"] / (grouped["balls_bowled"] / 6),
        np.nan,
    )
    grouped["bowling_strike_rate"] = np.where(
        grouped["wickets"] > 0,
        grouped["balls_bowled"] / grouped["wickets"],
        np.nan,
    )
    grouped["bowling_average"] = np.where(
        grouped["wickets"] > 0,
        grouped["runs_conceded"] / grouped["wickets"],
        np.nan,
    )
    grouped["dot_ball_pct"] = np.where(
        grouped["balls_bowled"] > 0,
        grouped["dot_balls"] / grouped["balls_bowled"] * 100,
        np.nan,
    )

    grouped.rename(columns={"player_name": "Player Name"}, inplace=True)
    meta = data["player_meta"][
        ["player_name", "nationality", "bowling_type", "batting_type", "is_wicket_keeper"]
    ].copy()
    meta.rename(columns={"player_name": "Player Name"}, inplace=True)
    full_metrics = grouped.merge(meta, on="Player Name", how="left")
    full_metrics["Category"] = np.where(
        full_metrics["nationality"].str.lower().eq("india"), "Indian", "Overseas"
    )

    return engineer_tag_scores(full_metrics)


def engineer_tag_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Safe denominators
    innings_batted = df["innings_batted"].replace(0, np.nan)
    matches = df["matches"].replace(0, np.nan)

    df["runs_per_innings"] = df["total_runs"] / innings_batted
    df["runs_per_match"] = df["total_runs"] / matches
    df["wickets_per_match"] = df["wickets"] / matches
    df["dots_per_over"] = df["dot_balls"] / np.where(df["balls_bowled"] > 0, df["balls_bowled"] / 6, np.nan)

    # Batting-oriented scores
    sr_score = robust_minmax(df["strike_rate"])
    avg_score = robust_minmax(df["batting_average"])
    boundary_score = robust_minmax(1 / df["balls_per_boundary"].replace(0, np.nan))
    volume_score = robust_minmax(df["runs_per_match"])
    finisher_score = robust_minmax(df["strike_rate"] * (df["balls_per_boundary"].replace(0, np.nan) ** -1))

    df["batter_rating"] = (
        0.35 * sr_score + 0.3 * avg_score + 0.2 * boundary_score + 0.15 * volume_score
    ).fillna(0)

    # Bowler scores (lower economy/avg is better)
    wickets_score = robust_minmax(df["wickets_per_match"])
    economy_score = 1 - robust_minmax(df["economy"])
    bowling_avg_score = 1 - robust_minmax(df["bowling_average"])
    dot_ball_score = robust_minmax(df["dot_ball_pct"])

    df["bowler_rating"] = (
        0.4 * wickets_score + 0.3 * economy_score + 0.2 * bowling_avg_score + 0.1 * dot_ball_score
    ).fillna(0)

    # Allrounder emphasises balance
    df["allrounder_rating"] = 0.5 * df["batter_rating"] + 0.5 * df["bowler_rating"]

    # Wicketkeeper rating: batting impact + keeping flag
    keeper_flag = df["is_wicket_keeper"].fillna(0)
    keeper_flag = (keeper_flag > 0).astype(int)
    df["wicketkeeper_rating"] = (0.7 * df["batter_rating"] + 0.3 * keeper_flag).fillna(0)

    # Additional convenience flags
    df["is_domestic"] = df["Category"].str.lower().eq("indian").astype(int)
    df["matches"].fillna(0, inplace=True)
    df["innings_batted"].fillna(0, inplace=True)
    df["innings_bowled"].fillna(0, inplace=True)
    df["wickets"].fillna(0, inplace=True)
    df["total_runs"].fillna(0, inplace=True)
    df["runs_per_match"].fillna(0, inplace=True)
    df["wickets_per_match"].fillna(0, inplace=True)
    df["dots_per_over"].fillna(0, inplace=True)

    return df


def prepare_dataset(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    metrics = engineer_tag_scores(data["metrics"])
    allowed_names = set(data["player_list"]["Player Name"].tolist())
    metrics = metrics[metrics["Player Name"].isin(allowed_names)].copy()

    merged = metrics.merge(data["player_list"], on="Player Name", how="left", suffixes=("", "_list"))
    merged.rename(
        columns={
            "Base Price": "Base Price (Cr)",
            "Category": "Metrics Category",
            "Category_list": "List Category",
        },
        inplace=True,
    )
    merged["Base Price (Cr)"] = merged["Base Price (Cr)"].fillna(0)

    merged = merged.merge(data["auction"], on="Player Name", how="left")

    # Fill missing category from metrics if auction category missing
    merged["Auction Category"] = merged["List Category"].fillna(merged["Metrics Category"])
    merged["Auction Role"] = merged["Auction Role"].fillna("UNKNOWN")

    # Derived features for ML model
    merged["batting_innings_played"] = merged["innings_batted"].fillna(0)
    merged["bowling_innings_played"] = merged["innings_bowled"].fillna(0)
    merged["final_price_cr"] = merged["final_price_cr"].fillna(0)
    merged["base_price_cr"] = merged["Base Price (Cr)"].fillna(merged["base_price_cr"].fillna(0))

    return merged


def train_value_model(dataset: pd.DataFrame, random_state: int = 42) -> Dict[str, object]:
    train_df = dataset[dataset["final_price_cr"] > 0].copy()
    train_df = train_df[(train_df["matches"] >= 5) & (train_df[["batter_rating", "bowler_rating"]].sum(axis=1) > 0)]

    feature_cols = [
        "batter_rating",
        "bowler_rating",
        "allrounder_rating",
        "wicketkeeper_rating",
        "Base Price (Cr)",
        "is_domestic",
        "matches",
        "runs_per_match",
        "wickets_per_match",
        "economy",
        "strike_rate",
    ]

    train_df = train_df.dropna(subset=feature_cols)
    X = train_df[feature_cols]
    y = train_df["final_price_cr"]

    if len(train_df) < 20:
        raise ValueError("Insufficient labelled samples to train value model with advanced estimators.")

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    candidate_builders = {
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=400,
            random_state=random_state,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "ExtraTrees": lambda: ExtraTreesRegressor(
            n_estimators=500,
            random_state=random_state,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            random_state=random_state,
            learning_rate=0.05,
            n_estimators=500,
            max_depth=3,
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
            random_state=random_state,
            max_depth=6,
            learning_rate=0.05,
            max_bins=255,
        ),
    }

    evaluations: List[ModelCandidate] = []
    best_choice: ModelCandidate | None = None

    for name, builder in candidate_builders.items():
        model = builder()
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        mae_val = float(mean_absolute_error(y_valid, preds))
        r2_val = float(r2_score(y_valid, preds))
        candidate = ModelCandidate(name=name, builder=builder, mae=mae_val, r2=r2_val)
        evaluations.append(candidate)
        if best_choice is None or candidate.mae < best_choice.mae:
            best_choice = candidate

    # Attempt stacking with top two performers
    if len(evaluations) >= 2:
        sorted_evals = sorted(evaluations, key=lambda cand: cand.mae)
        top_candidates = tuple(sorted_evals[:2])

        def stacking_builder(top_cands: tuple[ModelCandidate, ...] = top_candidates) -> StackingRegressor:
            estimators = [(cand.name, cand.builder()) for cand in top_cands]
            final_estimator = GradientBoostingRegressor(random_state=random_state)
            return StackingRegressor(
                estimators=estimators,
                final_estimator=final_estimator,
                passthrough=True,
                n_jobs=-1,
            )

        stacking_model = stacking_builder()
        stacking_model.fit(X_train, y_train)
        stacking_preds = stacking_model.predict(X_valid)
        stacking_mae = float(mean_absolute_error(y_valid, stacking_preds))
        stacking_r2 = float(r2_score(y_valid, stacking_preds))
        stack_candidate = ModelCandidate(
            name="Stacking",
            builder=stacking_builder,
            mae=stacking_mae,
            r2=stacking_r2,
        )
        evaluations.append(stack_candidate)
        if best_choice is None or stack_candidate.mae < best_choice.mae:
            best_choice = stack_candidate

    if best_choice is None:
        raise RuntimeError("No viable model candidates were trained.")

    best_builder = best_choice.builder
    final_model = best_builder()
    final_model.fit(X, y)

    return {
        "model": final_model,
        "feature_cols": feature_cols,
        "mae": best_choice.mae,
        "r2": best_choice.r2,
        "selected_model": best_choice.name,
        "all_model_metrics": [
            {"model": cand.name, "mae": cand.mae, "r2": cand.r2} for cand in evaluations
        ],
    }


def score_players(dataset: pd.DataFrame, model_bundle: Dict[str, object]) -> pd.DataFrame:
    model: Any = model_bundle["model"]
    feature_cols: List[str] = model_bundle["feature_cols"]  # type: ignore[arg-type]

    features = dataset[feature_cols].fillna(0)
    dataset["predicted_price_cr"] = model.predict(features)

    # Normalise predicted price to 0-100
    preds = dataset["predicted_price_cr"]
    max_pred = preds.quantile(0.99)
    min_pred = preds.quantile(0.01)
    if max_pred == min_pred:
        dataset["overall_rating"] = 50
    else:
        dataset["overall_rating"] = ((preds.clip(min_pred, max_pred) - min_pred) / (max_pred - min_pred) * 100).round(2)

    # Value for money ratio
    dataset["value_for_money"] = np.where(
        dataset["Base Price (Cr)"] > 0,
        dataset["predicted_price_cr"] / dataset["Base Price (Cr)"],
        np.nan,
    )

    return dataset


def analyse_team_gaps(dataset: pd.DataFrame, full_metrics: pd.DataFrame) -> Dict[str, object]:
    available_names = full_metrics["Player Name"].tolist()
    lower_map = {name.lower(): name for name in available_names}
    matched_names = []
    missing_names = []
    for name in CURRENT_RR_SQUAD:
        key = name.lower()
        if key in lower_map:
            matched_names.append(lower_map[key])
            continue
        matches = get_close_matches(name, available_names, n=1, cutoff=0.6)
        if matches:
            matched_names.append(matches[0])
        else:
            missing_names.append(name)

    roster = full_metrics[full_metrics["Player Name"].isin(matched_names)].copy()
    roster_players = sorted(set(roster["Player Name"].tolist()))
    roster_missing = missing_names

    tag_cols = ["batter_rating", "bowler_rating", "allrounder_rating", "wicketkeeper_rating"]
    team_tag_avg = roster[tag_cols].mean().to_dict() if not roster.empty else {tag: np.nan for tag in tag_cols}

    domestic_pool = dataset[dataset["Auction Category"].str.lower().eq("indian")]
    benchmark = domestic_pool[tag_cols].quantile(0.75).to_dict()

    gaps = {
        tag: {
            "team_avg": round(float(team_tag_avg.get(tag, 0)), 3),
            "domestic_75th": round(float(benchmark.get(tag, 0)), 3),
            "gap": round(float(benchmark.get(tag, 0)) - float(team_tag_avg.get(tag, 0)), 3),
        }
        for tag in tag_cols
    }

    return {
        "tag_gaps": gaps,
        "roster_players_found": roster_players,
        "roster_players_missing": roster_missing,
    }


def export_outputs(dataset: pd.DataFrame, gap_summary: Dict[str, object], model_bundle: Dict[str, object]) -> None:
    key_cols = [
        "Player Name",
        "Auction Category",
        "Auction Role",
        "Base Price (Cr)",
        "batter_rating",
        "bowler_rating",
        "allrounder_rating",
        "wicketkeeper_rating",
        "predicted_price_cr",
        "overall_rating",
        "value_for_money",
        "matches",
        "total_runs",
        "strike_rate",
        "wickets",
        "economy",
    ]

    dataset[key_cols].sort_values(by="overall_rating", ascending=False).to_csv(OUTPUT_SCORES, index=False)

    payload = {
        "model_metrics": {
            "mae_cr": model_bundle["mae"],
            "r2": model_bundle["r2"],
            "selected_model": model_bundle["selected_model"],
            "all_models": model_bundle["all_model_metrics"],
        },
        "team_gap_summary": gap_summary,
        "constraints": {
            "purse_cr": Purse_Remaining,
            "max_slots": MAX_SLOTS,
            "max_overseas_slots": MAX_OVERSEAS_SLOTS,
        },
    }
    OUTPUT_TEAM_GAPS.write_text(json.dumps(payload, indent=2))


def print_recommendations(dataset: pd.DataFrame) -> None:
    domestic_candidates = dataset[(dataset["Auction Category"].str.lower() == "indian")].copy()
    domestic_candidates = domestic_candidates[domestic_candidates["Base Price (Cr)"] > 0]
    domestic_candidates = domestic_candidates.sort_values(by="overall_rating", ascending=False)

    overseas_candidates = dataset[(dataset["Auction Category"].str.lower() != "indian")].copy()
    overseas_candidates = overseas_candidates[overseas_candidates["Base Price (Cr)"] > 0]
    overseas_candidates = overseas_candidates.sort_values(by="overall_rating", ascending=False)

    print("\nTop Indian targets (rating >= 70):")
    print(
        domestic_candidates.loc[domestic_candidates["overall_rating"] >= 70,
                                ["Player Name", "Auction Role", "Base Price (Cr)", "predicted_price_cr", "overall_rating", "batter_rating", "bowler_rating"]
                               ].head(15).to_string(index=False)
    )

    print("\nTop Overseas contingency options (rating >= 70):")
    print(
        overseas_candidates.loc[overseas_candidates["overall_rating"] >= 70,
                                 ["Player Name", "Auction Role", "Base Price (Cr)", "predicted_price_cr", "overall_rating", "batter_rating", "bowler_rating"]
                                ].head(10).to_string(index=False)
    )


def main() -> None:
    data = load_data()
    dataset = prepare_dataset(data)
    full_metrics = aggregate_full_metrics(data)
    model_bundle = train_value_model(dataset)
    scored = score_players(dataset, model_bundle)
    gap_summary = analyse_team_gaps(scored, full_metrics)
    export_outputs(scored, gap_summary, model_bundle)
    print(
        f"Model validation -> MAE: {model_bundle['mae']:.2f} Cr | R2: {model_bundle['r2']:.3f}"
    )
    print(f"Selected estimator: {model_bundle['selected_model']}")
    print_recommendations(scored)
    print(f"\nSaved player scores to {OUTPUT_SCORES}")
    print(f"Saved team gap summary to {OUTPUT_TEAM_GAPS}")


if __name__ == "__main__":
    main()
