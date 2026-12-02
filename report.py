"""Generate a downloadable PDF Health Assessment & Progress Report."""
from datetime import datetime

from fpdf import FPDF
from urllib.parse import quote


def _clean(text: str) -> str:
    """Ensure text is Latin-1 safe for standard PDF fonts."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _write_line(pdf: FPDF, text: str, h: float = 6) -> None:
    """Reset cursor to left margin and write wrapped text safely."""
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, h, _clean(text))


def build_pdf_report(
    inputs: dict,
    pred: str,
    probs: dict,
    top_factors: list,
    advice: list,
    plan: dict,
    user_id: str = "",
    progress: dict | None = None,
) -> bytes:
    """Return PDF file content as bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(pdf.epw, 10, "HealthGuard AI - Health Assessment Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "", 10)
    meta = f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    if user_id:
        meta = f"User ID: {user_id}  |  {meta}"
    pdf.cell(pdf.epw, 6, _clean(meta), new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(6)

    # 1. User Profile
    pdf.set_font("Helvetica", "B", 13)
    _write_line(pdf, "1. Personal Health Profile", h=8)
    pdf.set_font("Helvetica", "", 10)
    profile_line = (
        f"Age: {inputs['age']} | Gender: {inputs['gender']} | BMI: {inputs['bmi']} | "
        f"Chronic Condition: {inputs['chronic']}\n"
        f"Smoking: {inputs['smoking']} | Alcohol: {inputs['alcohol']} drinks/wk | "
        f"Activity: {inputs['activity']} hrs/wk | Sleep: {inputs['sleep']} hrs/day | "
        f"Stress: {inputs['stress']}/10"
    )
    _write_line(pdf, profile_line, h=6)
    pdf.ln(4)

    # 2. AI Prediction
    pdf.set_font("Helvetica", "B", 13)
    _write_line(pdf, "2. AI Health Risk Prediction", h=8)
    pdf.set_font("Helvetica", "B", 11)
    _write_line(pdf, f"Predicted Risk Category: {pred.upper()}", h=7)
    pdf.set_font("Helvetica", "", 10)
    prob_text = " | ".join(f"{k}: {v * 100:.1f}%" for k, v in probs.items())
    _write_line(pdf, f"Class Scores: {prob_text}", h=6)
    pdf.ln(4)

    # 3. Explainable AI (SHAP)
    pdf.set_font("Helvetica", "B", 13)
    _write_line(pdf, "3. Key Contributing Factors (Explainable AI)", h=8)
    pdf.set_font("Helvetica", "", 10)
    for feat, val in top_factors:
        direction = "increases risk" if val > 0 else "reduces risk"
        _write_line(pdf, f"- {feat}: {val:+.4f} ({direction})", h=6)
    pdf.ln(4)

    # 4. Personalized Recommendations
    pdf.set_font("Helvetica", "B", 13)
    _write_line(pdf, "4. Personalized Lifestyle Recommendations", h=8)
    pdf.set_font("Helvetica", "", 10)
    for factor, tip in advice:
        _write_line(pdf, f"- {factor}: {tip}", h=6)
    pdf.ln(4)

    # 5. 30-Day Action Plan
    pdf.set_font("Helvetica", "B", 13)
    _write_line(pdf, "5. Personalized 30-Day Action Plan", h=8)
    for week, goals in plan.items():
        pdf.set_font("Helvetica", "B", 10)
        _write_line(pdf, week, h=6)
        pdf.set_font("Helvetica", "", 10)
        for g in goals:
            _write_line(pdf, f"  * {g}", h=5.5)
        pdf.ln(2)

    # 6. Past Assessment & Progress Comparison
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 13)
    _write_line(pdf, "6. Progress & Past Assessment Comparison", h=8)
    if not progress:
        pdf.set_font("Helvetica", "", 10)
        _write_line(
            pdf,
            "This is your first saved assessment. Complete another assessment later to track improvements and areas needing attention.",
            h=6,
        )
    else:
        pdf.set_font("Helvetica", "I", 10)
        _write_line(
            pdf,
            f"Comparing Previous ({progress['prev_time']} - {progress['prev_risk']}) "
            f"vs. Current ({progress['curr_time']} - {progress['curr_risk']}) "
            f"| Total Assessments: {progress['total_assessments']}",
            h=6,
        )
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 10)
        _write_line(pdf, "What Improved:", h=6)
        pdf.set_font("Helvetica", "", 10)
        for item in progress["improved"]:
            _write_line(pdf, f"  + {item}", h=5.5)
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 10)
        _write_line(pdf, "What Did Not Improve / Needs Attention:", h=6)
        pdf.set_font("Helvetica", "", 10)
        for item in progress["not_improved"]:
            _write_line(pdf, f"  - {item}", h=5.5)
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 10)
        _write_line(pdf, "What You Should Focus On Next:", h=6)
        pdf.set_font("Helvetica", "", 10)
        for item in progress["focus_next"]:
            _write_line(pdf, f"  * {item}", h=5.5)

    # Disclaimer
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    _write_line(
        pdf,
        "Disclaimer: HealthGuard AI is an educational preventive-health project and does not provide medical advice or diagnosis.",
        h=5,
    )
    return bytes(pdf.output())
from urllib.parse import quote


def build_whatsapp_url(
    phone: str,
    user_id: str,
    pred: str,
    probs: dict,
    top_factors: list,
    advice: list,
    progress: dict | None = None,
) -> str:
    """Create a WhatsApp Click-to-Chat URL with a formatted HealthGuard AI report."""
    digits = "".join(ch for ch in phone if ch.isdigit())
    # Default to India country code (+91) if a 10-digit number is entered
    if len(digits) == 10:
        digits = "91" + digits

    lines = [
        "*HealthGuard AI - Health Assessment Report*",
        f"User: {user_id}",
        f"*Predicted Risk:* {pred.upper()}",
        "Scores: " + " | ".join(f"{k}: {v * 100:.1f}%" for k, v in probs.items()),
        "",
        "*Top Contributing Factors (SHAP):*",
    ]
    for feat, val in top_factors[:4]:
        direction = "increases risk" if val > 0 else "reduces risk"
        lines.append(f"- {feat} ({direction})")

    lines.append("")
    lines.append("*Key Recommendations:*")
    for factor, tip in advice[:4]:
        lines.append(f"- {factor}: {tip}")

    if progress:
        lines.append("")
        lines.append(f"*Progress ({progress['prev_risk']} -> {progress['curr_risk']}):*")
        lines.append(f"+ Improved: {progress['improved'][0]}")
        lines.append(f"- Needs Attention: {progress['not_improved'][0]}")
        lines.append(f"* Next Focus: {progress['focus_next'][0]}")

    lines.append("")
    lines.append("_Generated by HealthGuard AI (Educational project, not medical advice)._")

    message = "\n".join(lines)
    return f"https://wa.me/{digits}?text={quote(message)}"