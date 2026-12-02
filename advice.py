"""Rule-based personalised recommendations and 30-day action plan."""


def get_advice(age, gender, bmi, smoking, alcohol, activity, sleep, chronic, stress):
    """Return a list of (factor, recommendation) tuples."""
    tips = []

    if smoking == "Current":
        tips.append(("Smoking", "Quit smoking. Ask a doctor about nicotine replacement or a cessation programme."))
    elif smoking == "Former":
        tips.append(("Smoking", "Great that you quit. Stay smoke-free and avoid second-hand smoke."))

    if alcohol > 14:
        tips.append(("Alcohol", "Alcohol intake is high. Cut down gradually and keep several alcohol-free days each week."))
    elif alcohol > 7:
        tips.append(("Alcohol", "Alcohol intake is moderate-to-high. Try to reduce it further."))

    if activity < 2.5:
        tips.append(("Exercise", "You exercise less than the recommended 2.5 hours/week. Start with 30 minutes of brisk walking, 5 days a week."))

    if sleep < 7:
        tips.append(("Sleep", "You sleep less than 7 hours. Keep a fixed bedtime and limit screens before bed."))
    elif sleep > 9:
        tips.append(("Sleep", "You sleep more than 9 hours. Keep a regular schedule and consult a doctor if you still feel tired."))

    if bmi >= 30:
        tips.append(("Weight", "BMI is in the obese range. Aim for gradual weight loss with a balanced diet and regular activity."))
    elif bmi >= 25:
        tips.append(("Weight", "BMI is in the overweight range. Reduce sugary and fried foods and increase activity."))
    elif bmi < 18.5:
        tips.append(("Weight", "BMI is underweight. Consider a nutrition check-up and a balanced, calorie-adequate diet."))

    if stress >= 7:
        tips.append(("Stress", "Stress is high. Try meditation, breathing exercises or hobbies, and talk to a counsellor if it persists."))
    elif stress >= 5:
        tips.append(("Stress", "Stress is moderate. Schedule short breaks and relaxation time every day."))

    if chronic != "None":
        tips.append(("Chronic condition", f"You have {chronic}. Get regular check-ups, take medicines as prescribed and monitor key readings."))

    if age >= 45:
        tips.append(("Age", "Get routine screening (blood pressure, blood sugar, cholesterol) at least once a year."))

    if not tips:
        tips.append(("Overall", "Your lifestyle looks healthy. Keep it up!"))
    return tips


def get_30_day_plan(age, bmi, smoking, alcohol, activity, sleep, chronic, stress):
    """Generate a structured 4-week (30-day) preventive health action plan."""
    w1, w2, w3, w4 = [], [], [], []

    # Week 1: Baseline & Quick Wins
    w1.append("Log your daily sleep, water intake, and meals for 7 days to build awareness.")
    if sleep < 7 or sleep > 9:
        w1.append("Set a fixed bedtime and wake-up alarm; avoid screens 30 minutes before sleep.")
    if smoking == "Current":
        w1.append("Identify your top smoking triggers and set a target quit date.")
    if alcohol > 7:
        w1.append("Schedule at least 3 alcohol-free days this week.")

    # Week 2: Movement & Nutrition
    if activity < 2.5:
        w2.append("Walk briskly for 20-30 minutes, 4 days this week.")
    else:
        w2.append("Maintain your current activity and add 1 light stretching or mobility session.")
    if bmi >= 25:
        w2.append("Replace sugary drinks and fried snacks with water, fruits, and whole grains.")
    elif bmi < 18.5:
        w2.append("Add nutrient-dense snacks (nuts, yogurt, eggs) between main meals.")
    else:
        w2.append("Keep balanced portions with protein, vegetables, and complex carbs.")

    # Week 3: Stress & Habit Strengthening
    if stress >= 5:
        w3.append("Practice 10 minutes of deep breathing, meditation, or a screen-free break daily.")
    if smoking == "Current":
        w3.append("Consult a doctor or helpline about nicotine replacement or cessation support.")
    if alcohol > 7:
        w3.append("Cut weekly alcohol intake by 25-50% compared to Week 1.")
    if activity < 2.5:
        w3.append("Increase brisk walking to 30 minutes, 5 days a week (WHO 150 min/week target).")

    # Week 4: Review & Preventive Check-in
    w4.append("Re-enter your updated metrics in HealthGuard AI to compare progress.")
    if chronic != "None" or age >= 45:
        w4.append("Book a routine health check-up (blood pressure, blood sugar, lipid profile).")
    w4.append("Review which habits stuck best and lock in your routine for the next 30 days.")

    return {
        "Week 1 (Days 1-7): Foundation & Awareness": w1,
        "Week 2 (Days 8-14): Activity & Nutrition": w2,
        "Week 3 (Days 15-21): Stress & Habit Building": w3,
        "Week 4 (Days 22-30): Review & Long-Term Routine": w4,
    }

def get_30_day_targets(inputs: dict) -> dict:
    """Compute realistic 30-day target metrics for the AI What-If simulator."""
    target = dict(inputs)

    if target["activity"] < 2.5:
        target["activity"] = 2.5
    if target["sleep"] < 7.0:
        target["sleep"] = 7.5
    elif target["sleep"] > 9.0:
        target["sleep"] = 8.0
    if target["stress"] >= 5:
        target["stress"] = max(3, int(target["stress"]) - 2)
    if target["alcohol"] > 7:
        target["alcohol"] = max(0, round(target["alcohol"] * 0.5))
    if target["bmi"] >= 25.0:
        target["bmi"] = round(max(24.5, target["bmi"] - 1.5), 1)
    elif target["bmi"] < 18.5:
        target["bmi"] = round(min(19.0, target["bmi"] + 1.0), 1)
    if target["smoking"] == "Current":
        target["smoking"] = "Former"

    return target