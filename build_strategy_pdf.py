from pathlib import Path
from textwrap import wrap
import json

import pandas as pd
from fpdf import FPDF

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "RR - Player list and Instructions (1)" / "Rajasthan Royals - Player List and Instructions"
SHORTLIST_CSV = BASE_DIR / "rr_auction_shortlist.csv"
SHORTLIST_ML_CSV = BASE_DIR / "rr_auction_shortlist_ml.csv"
METRICS_CSV = DATA_DIR / "player_metrics.csv"
OUTPUT_PDF = BASE_DIR / "rr_auction_strategy.pdf"
ML_SCORES_CSV = BASE_DIR / "ml_player_scores.csv"
TEAM_GAP_JSON = BASE_DIR / "rr_team_gap_analysis.json"

current_squad = [
    ("Dhruv Jurel", "wk-batter"),
    ("Donovan Ferreira", "wk-batter (overseas)"),
    ("Jofra Archer", "fast (overseas)"),
    ("Kwena Maphaka", "left-arm fast (overseas)"),
    ("Lhuan-Dre Pretorius", "batting allround (overseas)"),
    ("Nandre Burger", "left-arm fast (overseas)"),
    ("Ravindra Jadeja", "spin allround"),
    ("Riyan Parag", "middle-order bat"),
    ("Sam Curran", "seam allround (overseas)"),
    ("Sandeep Sharma", "swing bowler"),
    ("Shimron Hetmyer", "finisher (overseas)"),
    ("Shubham Dubey", "middle-order bat"),
    ("Tushar Deshpande", "right-arm fast"),
    ("Vaibhav Suryavanshi", "uncapped bat"),
    ("Yashaswi Jaiswal", "opener"),
    ("Yudhvir Charak", "right-arm fast"),
]

def percent(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "-"
    return f"{value:.{digits}f}%"


def number(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "-"
    return f"{value:.{digits}f}"


def fmt_optional(value, digits: int = 2) -> str:
    if isinstance(value, (int, float)) and not pd.isna(value):
        return f"{value:.{digits}f}"
    return "NA"


def split_text(pdf: FPDF, text: str, width: float) -> None:
    wrap_width = int(width)
    for line in text.split("\n"):
        wrapped = wrap(line, width=wrap_width)
        if not wrapped:
            pdf.ln(5)
            continue
        for segment in wrapped:
            pdf.multi_cell(0, 6, segment)
        pdf.ln(1)


class StrategyPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "Rajasthan Royals Auction Strategy - IPL 2026", ln=True)
        self.set_font("Helvetica", size=10)
        self.cell(0, 7, "Prepared by: Auction Analytics Taskforce", ln=True)
        self.ln(3)


if SHORTLIST_ML_CSV.exists():
    shortlist = pd.read_csv(SHORTLIST_ML_CSV)
else:
    shortlist = pd.read_csv(SHORTLIST_CSV)
metrics = pd.read_csv(METRICS_CSV)
metrics_subset = metrics[metrics["Player Name"].isin(shortlist["Player Name"])].copy()

metrics_subset = metrics_subset.merge(
    shortlist[["Player Name", "Max Bid (Cr)"]],
    on="Player Name",
    how="left",
)

total_bid = shortlist["Max Bid (Cr)"].sum()
remaining_purse = 16.05 - total_bid

ml_scores = None
if ML_SCORES_CSV.exists():
    ml_scores = pd.read_csv(ML_SCORES_CSV)
    ml_scores["Player Name"] = ml_scores["Player Name"].str.strip()

gap_summary = None
if TEAM_GAP_JSON.exists():
    gap_summary = json.loads(TEAM_GAP_JSON.read_text())

pdf = StrategyPDF(format="A4")
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Helvetica", "", 11)
page_width = pdf.w - pdf.l_margin - pdf.r_margin

# Constraints summary
constraints = [
    "Squad currently 16 players (9 Indian, 7 overseas); BCCI rules allow 25 max.",
    "Purse remaining: Rs 16.05 Cr; selections must stay within this cap.",
    "Maximum slots available: 9 (minimum 2).", 
    "Only one additional overseas slot is open; plan preserves flexibility by targeting Indian talent.",
]

pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "1. Auction Objectives & Constraints", ln=True)
pdf.set_font("Helvetica", size=11)
for idx, item in enumerate(constraints, start=1):
    pdf.multi_cell(page_width, 6, f"- {item}")
pdf.ln(2)

# Squad needs
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "2. Squad Gap Analysis", ln=True)
pdf.set_font("Helvetica", size=11)
squad_gaps = [
    "Domestic power-hitting depth behind Hetmyer/Riyan Parag remains thin.",
    "Need for a front-line Indian leg spinner to complement Jadeja's left-arm orthodox.",
    "Death-overs pace contingent relies heavily on Archer/Curran; Indian backups required.",
    "Backup Indian wicketkeeper-gloveman to manage workloads for Dhruv Jurel.",
]
for item in squad_gaps:
    pdf.multi_cell(page_width, 6, f"- {item}")
pdf.ln(2)

# Selection table
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "3. Recommended Targets & Bid Ceilings", ln=True)
pdf.cell(0, 6, "Key Rationale", border=1, ln=True)
pdf.set_font("Helvetica", size=10)
player_col = 55
role_col = 22
bid_col = 24
sr_col = 24
econ_col = 24
rationale_col = page_width - (player_col + role_col + bid_col + sr_col + econ_col)
pdf.cell(player_col, 6, "Player", border=1)
pdf.cell(role_col, 6, "Role", border=1)
pdf.cell(bid_col, 6, "Max Bid (Cr)", border=1, align="R")
pdf.cell(sr_col, 6, "Recent SR", border=1, align="R")
pdf.cell(econ_col, 6, "Recent Econ", border=1, align="R")
pdf.cell(rationale_col, 6, "Key Rationale", border=1, ln=True)

role_map = {
    "Rahul Tripathi": "Top-order",
    "Ravi Bishnoi": "Leg-spin",
    "Akash Madhwal": "Death pace",
    "Simarjeet Singh": "PP pace",
    "Atit Sheth": "All-round",
    "Abhinav Manohar": "Finisher",
    "Prerak Mankad": "Floater",
    "Shubhang Hegde": "L-arm spin",
    "BR Sharath": "WK finisher",
}

metric_lookup = metrics_subset.set_index("Player Name")

rationales = {
    "Rahul Tripathi": "151 SR across 65 recent T20s plus proven intent in powerplay; ideal foil to Jaiswal.",
    "Ravi Bishnoi": "91 wickets at 24.8 average since 2023 in data pack with 37.7% dot balls; Jaipur turns for wrist spin.",
    "Akash Madhwal": "40 wickets in sample with yorker-heavy death overs; IPL 2023 Eliminator 5/5 underscores big-match temperament.",
    "Simarjeet Singh": "9.53 economy with 42.7% dots up top; hits the deck hard to complement swing of Sandeep Sharma.",
    "Atit Sheth": "SR 210 and 43 wickets highlight two-way impact; domestic seam allrounder to mirror Curran role when rested.",
    "Abhinav Manohar": "157 SR with nine 30+ cameos; clean hitter of pace to finish alongside Hetmyer and Parag.",
    "Prerak Mankad": "Left-hand option who can bat anywhere 3-6 and offer 9.3 economy medium pace overs for match-ups.",
    "Shubhang Hegde": "6.85 economy and 38% dots; under-25 domestic star giving left-arm spin plus lower-order hitting.",
    "BR Sharath": "Domestic keeper averaging 24/run dismissal with SR 164; keeps Jurel fresh and maintains local core.",
}

ml_lookup = None
if ml_scores is not None:
    ml_lookup = ml_scores.set_index("Player Name")

for _, row in shortlist.iterrows():
    name = row["Player Name"]
    metric = metric_lookup.loc[name]
    sr = metric.get("strike_rate")
    econ = metric.get("economy")
    pdf.cell(player_col, 6, name, border=1)
    pdf.cell(role_col, 6, role_map.get(name, ""), border=1)
    pdf.cell(bid_col, 6, f"{row['Max Bid (Cr)']:.2f}", border=1, align="R")
    pdf.cell(sr_col, 6, number(sr), border=1, align="R")
    econ_text = number(econ) if not pd.isna(econ) else "-"
    pdf.cell(econ_col, 6, econ_text, border=1, align="R")
    detail = rationales.get(name, "")
    if ml_lookup is not None and name in ml_lookup.index:
        ml_row = ml_lookup.loc[name]
        detail += (
            f" | ML rating {ml_row['overall_rating']:.1f} / predicted price {ml_row['predicted_price_cr']:.2f} Cr"
        )
    pdf.multi_cell(rationale_col, 6, detail, border=1)

pdf.ln(2)
pdf.set_font("Helvetica", "B", 12)
pdf.cell(0, 6, "Budget Impact", ln=True)
pdf.set_font("Helvetica", size=11)
financial_summary = (
    f"Total outlay: Rs {total_bid:.2f} Cr (of Rs 16.05 Cr purse); reserve buffer retained: Rs {remaining_purse:.2f} Cr."
)
pdf.multi_cell(page_width, 6, financial_summary)

# Tactical angle
pdf.ln(2)
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "4. Tactical Blueprint", ln=True)
pdf.set_font("Helvetica", size=11)
blueprint = [
    "Powerplay scoring: Tripathi joins Jaiswal to attack seam early, keeping Parag/Curran for middle overs.",
    "Spin choke: Jadeja + Bishnoi + Hegde offer contrasting angles; Parag provides part-time support for slow Jaipur tracks.",
    "Death bowling: Archer/Curran remain frontline with Madhwal as gun #3, while Simarjeet + Atit cover high-pace practice loads.",
    "Lower-order finishing: Hetmyer, Abhinav, Curran, Atit create layered hitting; Sharath covers rest/rotation for Jurel.",
]
for item in blueprint:
    pdf.multi_cell(page_width, 6, f"- {item}")

# Implementation timeline
pdf.ln(2)
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "5. Draft Table Notes", ln=True)
pdf.set_font("Helvetica", size=11)
notes = [
    "Open bidding on Ravi Bishnoi early to test market; walk away beyond Rs 5 Cr to protect buffer.",
    "Pivot list: if Tripathi escalates, switch to Anmolpreet Singh (SR 149) with a Rs 2 Cr ceiling.",
    "For overseas contingency, retain Rs 1+ Cr buffer to re-enter market for low-base specialist (e.g., Jason Holder) if pricing softens.",
]
for item in notes:
    pdf.multi_cell(page_width, 6, f"- {item}")

# Current squad appendix
pdf.add_page()
page_width = pdf.w - pdf.l_margin - pdf.r_margin
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "Appendix A - Existing Squad Snapshot", ln=True)
pdf.set_font("Helvetica", size=11)
for player, role in current_squad:
    pdf.multi_cell(page_width, 6, f"- {player}: {role}")

pdf.ln(2)
totals_text = f"Recommended additions: {len(shortlist)} Indians; overseas slot unused for strategic flexibility."
pdf.multi_cell(page_width, 6, totals_text)

# ML gap insights
if gap_summary:
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "6. ML Model Snapshot", ln=True)
    pdf.set_font("Helvetica", size=11)
    meta = gap_summary.get("model_metrics", {})
    pdf.multi_cell(
        page_width,
        6,
        f"Model MAE: {fmt_optional(meta.get('mae_cr'))} Cr | R2: {fmt_optional(meta.get('r2'), 3)}",
    )

    tag_gaps = gap_summary.get("team_gap_summary", {}).get("tag_gaps", {})
    for tag, values in tag_gaps.items():
        team_avg = fmt_optional(values.get("team_avg"), 3)
        benchmark = fmt_optional(values.get("domestic_75th"), 3)
        gap_val = fmt_optional(values.get("gap"), 3)
        pdf.multi_cell(
            page_width,
            6,
            f"- {tag.replace('_', ' ').title()}: team {team_avg} vs domestic 75th {benchmark} (gap {gap_val})",
        )

pdf.output(str(OUTPUT_PDF))
print(f"Created {OUTPUT_PDF}")
