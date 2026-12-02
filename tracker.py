"""Save, load, and compare per-user HealthGuard AI assessment history."""
import os
from datetime import datetime

import pandas as pd

HISTORY_FILE = "history.csv"
COLUMNS = [
    "user_id", "timestamp", "age", "gender", "bmi", "smoking", "alcohol",
    "activity", "sleep", "chronic", "stress", "predicted_risk", "high_risk_prob",
]


def save_assessment(user_id: str, record: dict) -> None:
    """Append a single assessment record for a specific user."""
    row = {
        "user_id": user_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        **record,
    }
    df_new = pd.DataFrame([row], columns=COLUMNS)
    if os.path.exists(HISTORY_FILE):
        df_new.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
    else:
        df_new.to_csv(HISTORY_FILE, index=False)


def load_history(user_id: str) -> pd.DataFrame:
    """Load saved assessments for the logged-in user."""
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame(columns=COLUMNS)
    try:
        df = pd.read_csv(HISTORY_FILE, keep_default_na=False)
    except pd.errors.ParserError:
        return pd.DataFrame(columns=COLUMNS)
    if "user_id" not in df.columns:
        return pd.DataFrame(columns=COLUMNS)
    return df[df["user_id"].astype(str) == str(user_id)].drop(columns=["user_id"]).reset_index(drop=True)


def compare_progress(hist: pd.DataFrame) -> dict | None:
    """Compare latest assessment with previous assessment. Returns None if < 2 records."""
    if hist is None or len(hist) < 2:
        return None

    prev = hist.iloc[-2]
    curr = hist.iloc[-1]

    improved = []
    not_improved = []
    focus_next = []

    # 1. High-Risk Probability
    p_risk_prev, p_risk_curr = float(prev["high_risk_prob"]), float(curr["high_risk_prob"])
    if p_risk_curr < p_risk_prev - 0.5:
        improved.append(f"High-Risk probability dropped from {p_risk_prev:.1f}% to {p_risk_curr:.1f}%.")
    elif p_risk_curr > p_risk_prev + 0.5:
        not_improved.append(f"High-Risk probability increased from {p_risk_prev:.1f}% to {p_risk_curr:.1f}%.")
        focus_next.append("Prioritize your top SHAP risk drivers to bring High-Risk probability down.")
    else:
        not_improved.append(f"High-Risk probability stayed nearly unchanged ({p_risk_curr:.1f}%).")

    # 2. Physical Activity (higher is better, target >= 2.5 hrs/wk)
    act_prev, act_curr = float(prev["activity"]), float(curr["activity"])
    if act_curr > act_prev:
        improved.append(f"Physical activity increased from {act_prev:.1f} to {act_curr:.1f} hrs/week.")
    elif act_curr < act_prev:
        not_improved.append(f"Physical activity decreased from {act_prev:.1f} to {act_curr:.1f} hrs/week.")
    elif act_curr < 2.5:
        not_improved.append(f"Physical activity stayed below recommended level ({act_curr:.1f} hrs/week).")
    if act_curr < 2.5:
        focus_next.append("Aim for at least 2.5 hours/week of brisk walking or moderate exercise.")

    # 3. Sleep Duration (optimal 7-9 hrs/day)
    slp_prev, slp_curr = float(prev["sleep"]), float(curr["sleep"])
    dist_prev, dist_curr = abs(slp_prev - 7.5), abs(slp_curr - 7.5)
    if dist_curr < dist_prev - 0.1:
        improved.append(f"Sleep moved closer to the 7-9 hr target ({slp_prev:.1f} -> {slp_curr:.1f} hrs/day).")
    elif dist_curr > dist_prev + 0.1:
        not_improved.append(f"Sleep moved away from the 7-9 hr target ({slp_prev:.1f} -> {slp_curr:.1f} hrs/day).")
    elif slp_curr < 7.0 or slp_curr > 9.0:
        not_improved.append(f"Sleep remained outside the optimal 7-9 hr range ({slp_curr:.1f} hrs/day).")
    if slp_curr < 7.0 or slp_curr > 9.0:
        focus_next.append("Maintain a consistent bedtime to stay within 7-9 hours of sleep per night.")

    # 4. Stress Level (lower is better)
    str_prev, str_curr = int(float(prev["stress"])), int(float(curr["stress"]))
    if str_curr < str_prev:
        improved.append(f"Stress level reduced from {str_prev}/10 to {str_curr}/10.")
    elif str_curr > str_prev:
        not_improved.append(f"Stress level rose from {str_prev}/10 to {str_curr}/10.")
    elif str_curr >= 6:
        not_improved.append(f"Stress level remained elevated at {str_curr}/10.")
    if str_curr >= 6:
        focus_next.append("Add 10 minutes of daily breathing exercises, meditation, or screen-free breaks.")

    # 5. BMI (healthy range 18.5-24.9)
    bmi_prev, bmi_curr = float(prev["bmi"]), float(curr["bmi"])
    bmi_dist_prev = 0 if 18.5 <= bmi_prev <= 24.9 else min(abs(bmi_prev - 18.5), abs(bmi_prev - 24.9))
    bmi_dist_curr = 0 if 18.5 <= bmi_curr <= 24.9 else min(abs(bmi_curr - 18.5), abs(bmi_curr - 24.9))
    if bmi_dist_curr < bmi_dist_prev - 0.1:
        improved.append(f"BMI moved closer to the healthy range ({bmi_prev:.1f} -> {bmi_curr:.1f}).")
    elif bmi_dist_curr > bmi_dist_prev + 0.1:
        not_improved.append(f"BMI moved further from the healthy range ({bmi_prev:.1f} -> {bmi_curr:.1f}).")
    elif bmi_curr >= 25.0 or bmi_curr < 18.5:
        not_improved.append(f"BMI remained outside the healthy 18.5-24.9 range ({bmi_curr:.1f}).")
    if bmi_curr >= 25.0:
        focus_next.append("Focus on balanced portions, cutting sugary/fried foods, and regular cardio.")
    elif bmi_curr < 18.5:
        focus_next.append("Add nutrient-dense calories and protein to reach a healthy BMI.")

    # 6. Alcohol (lower is better)
    alc_prev, alc_curr = int(float(prev["alcohol"])), int(float(curr["alcohol"]))
    if alc_curr < alc_prev:
        improved.append(f"Alcohol intake decreased from {alc_prev} to {alc_curr} drinks/week.")
    elif alc_curr > alc_prev:
        not_improved.append(f"Alcohol intake increased from {alc_prev} to {alc_curr} drinks/week.")
    elif alc_curr > 7:
        not_improved.append(f"Alcohol intake remained high at {alc_curr} drinks/week.")
    if alc_curr > 7:
        focus_next.append("Schedule at least 3 alcohol-free days each week and cut weekly drinks by 25-50%.")

    # 7. Smoking
    smoke_rank = {"Current": 2, "Former": 1, "Never": 0}
    smk_prev, smk_curr = str(prev["smoking"]), str(curr["smoking"])
    if smoke_rank.get(smk_curr, 0) < smoke_rank.get(smk_prev, 0):
        improved.append(f"Smoking status improved from {smk_prev} to {smk_curr}.")
    elif smoke_rank.get(smk_curr, 0) > smoke_rank.get(smk_prev, 0):
        not_improved.append(f"Smoking status worsened from {smk_prev} to {smk_curr}.")
    elif smk_curr == "Current":
        not_improved.append("Smoking status remained Current.")
    if smk_curr == "Current":
        focus_next.append("Set a quit date and speak with a doctor about cessation support.")

    if not improved:
        improved.append("No measurable improvements recorded since the last assessment.")
    if not not_improved:
        not_improved.append("No regressions detected—all tracked habits improved or stayed healthy.")
    if not focus_next:
        focus_next.append("Maintain your current healthy routine and re-check in 30 days.")

    return {
        "total_assessments": len(hist),
        "prev_time": str(prev["timestamp"]),
        "curr_time": str(curr["timestamp"]),
        "prev_risk": str(prev["predicted_risk"]),
        "curr_risk": str(curr["predicted_risk"]),
        "improved": improved,
        "not_improved": not_improved,
        "focus_next": focus_next,
    }