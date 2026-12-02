"""HealthGuard AI: Login + Next-Gen 7-Step Wizard UI."""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from advice import get_30_day_plan, get_30_day_targets, get_advice
from auth import authenticate_user, register_user
from report import build_pdf_report, build_whatsapp_url
from tracker import compare_progress, load_history, save_assessment

st.set_page_config(
    page_title="HealthGuard AI",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------- MODERN CSS ----------------
st.markdown(
"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp {
    background: radial-gradient(circle at top left, #eff6ff 0%, #f8fafc 45%, #f1f5f9 100%);
    color: #0f172a;
}
.block-container {
    max-width: 860px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.brand-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.2rem;
}
.brand-title {
    font-size: 1.45rem;
    font-weight: 800;
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}
.brand-badge {
    background: #e0e7ff;
    color: #3730a3;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 999px;
}

.login-hero {
    text-align: center;
    padding: 24px 16px 14px 16px;
}
.login-hero h1 {
    font-size: 2rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.login-hero p {
    color: #475569;
    font-size: 0.95rem;
    margin-top: 6px;
}

.stepper {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #ffffff;
    padding: 14px 18px;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.5rem;
    gap: 6px;
}
.step-item { flex: 1; text-align: center; }
.step-dot {
    width: 28px;
    height: 28px;
    line-height: 28px;
    border-radius: 50%;
    margin: 0 auto 5px auto;
    font-size: 0.8rem;
    font-weight: 700;
}
.step-done .step-dot   { background: #10b981; color: white; }
.step-active .step-dot { background: #2563eb; color: white; box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.18); }
.step-todo .step-dot   { background: #e2e8f0; color: #64748b; }
.step-label { font-size: 0.7rem; font-weight: 600; color: #64748b; }
.step-active .step-label { color: #1d4ed8; font-weight: 700; }
.step-done .step-label   { color: #059669; }

.module-header {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
}
.module-tag {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #2563eb;
    margin-bottom: 4px;
}
.module-title { font-size: 1.5rem; font-weight: 800; color: #0f172a; margin: 0; }
.module-sub { font-size: 0.92rem; color: #475569; margin-top: 4px; }

.risk-card {
    border-radius: 18px;
    padding: 28px 24px;
    text-align: center;
    color: white;
    margin: 12px 0 20px 0;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
}
.risk-Low      { background: linear-gradient(135deg, #059669, #10b981); }
.risk-Moderate { background: linear-gradient(135deg, #d97706, #f59e0b); }
.risk-High     { background: linear-gradient(135deg, #dc2626, #ef4444); }
.risk-card .label { font-size: 0.9rem; opacity: 0.92; font-weight: 500; }
.risk-card .value { font-size: 2.5rem; font-weight: 800; letter-spacing: 1px; margin-top: 4px; }

.prob-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
.prob-row { display: flex; align-items: center; margin: 10px 0; }
.prob-name { width: 95px; font-weight: 600; color: #334155; font-size: 0.92rem; }
.prob-track { flex: 1; background: #f1f5f9; border-radius: 999px; height: 14px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }
.prob-val { width: 58px; text-align: right; font-weight: 700; color: #0f172a; font-size: 0.9rem; }

.tip {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #2563eb;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 10px 0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
.tip-good { border-left-color: #10b981; background: #f0fdf4; }
.tip-warn { border-left-color: #f59e0b; background: #fffbeb; }
.tip-bad  { border-left-color: #ef4444; background: #fef2f2; }
.tip-title { font-weight: 700; color: #0f172a; margin-bottom: 3px; font-size: 0.98rem; }
.tip-body  { color: #334155; font-size: 0.9rem; line-height: 1.45; }

div.stButton > button {
    border-radius: 12px;
    font-weight: 600;
    padding: 0.6rem 1.2rem;
    border: 1px solid #cbd5e1;
    transition: all 0.15s ease;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563eb, #4f46e5);
    color: white;
    border: none;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
}
div.stButton > button[kind="primary"]:hover { filter: brightness(1.06); }

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 0.8rem;
    margin-top: 2.5rem;
}
</style>""",
unsafe_allow_html=True,
)


# ---------------- AUTH GATE ----------------
if "user_id" not in st.session_state:
    st.session_state.user_id = None

if not st.session_state.user_id:
    st.markdown(
        '<div class="login-hero">'
        '<h1>🛡️ HealthGuard AI</h1>'
        '<p>Sign in to access your personalized health risk assessment and progress tracker</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([0.6, 2.2, 0.6])
    with center:
        with st.container(border=True):
            tab_login, tab_signup = st.tabs(["🔐 Login", "✨ Create Account"])

            with tab_login:
                with st.form("login_form"):
                    uid = st.text_input("User ID", placeholder="Enter your user ID")
                    pwd = st.text_input("Password", type="password", placeholder="Enter your password")
                    submitted = st.form_submit_button("Login →", type="primary", use_container_width=True)
                    if submitted:
                        if authenticate_user(uid, pwd):
                            st.session_state.user_id = uid.strip()
                            st.session_state.step = 1
                            st.rerun()
                        else:
                            st.error("Invalid User ID or password.")

            with tab_signup:
                with st.form("signup_form"):
                    new_uid = st.text_input("Choose a User ID", placeholder="e.g. santosh24")
                    new_pwd = st.text_input("Choose a Password", type="password", placeholder="Min 4 characters")
                    confirm_pwd = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    created = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                    if created:
                        if new_pwd != confirm_pwd:
                            st.error("Passwords do not match.")
                        else:
                            ok, msg = register_user(new_uid, new_pwd)
                            if ok:
                                st.success(msg)
                            else:
                                st.error(msg)

    st.markdown(
        '<div class="footer">HealthGuard AI — Educational project only. Not a substitute for professional medical advice.</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------- MODEL & SHAP ----------------
@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


@st.cache_resource
def load_shap_explainer(_pipe):
    df = pd.read_csv("data/healthcare_real_time_dataset.csv", keep_default_na=False)
    df.columns = ["age", "gender", "bmi", "smoking", "alcohol", "activity",
                  "sleep", "chronic", "stress", "risk"]
    X = df.drop(columns="risk").drop_duplicates()

    pre, clf = _pipe.named_steps["pre"], _pipe.named_steps["clf"]
    Xt = pre.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    Xt = np.asarray(Xt, dtype=float)
    names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]

    kind = clf.__class__.__name__
    if kind in ("RandomForestClassifier", "XGBClassifier"):
        explainer = shap.TreeExplainer(clf)
    elif kind == "LogisticRegression":
        explainer = shap.LinearExplainer(clf, Xt)
    else:
        background = shap.sample(Xt, 30, random_state=42)
        explainer = shap.KernelExplainer(clf.predict_proba, background)
    return explainer, names


def compute_local_shap(pipe, explainer, row_df, pred_idx):
    pre = pipe.named_steps["pre"]
    xt = pre.transform(row_df)
    if hasattr(xt, "toarray"):
        xt = xt.toarray()
    xt = np.asarray(xt, dtype=float)

    sv = explainer.shap_values(xt)
    if isinstance(sv, list):
        return np.asarray(sv[pred_idx])[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[0, :, pred_idx]
    return sv[0]


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()

model, labels = bundle["model"], bundle["labels"]
explainer, feature_names = load_shap_explainer(model)

# ---------------- SESSION STATE ----------------
if "step" not in st.session_state:
    st.session_state.step = 1
if "form_data" not in st.session_state:
    st.session_state.form_data = {
        "age": 30, "gender": "Male", "bmi": 24.0, "chronic": "None",
        "smoking": "Never", "alcohol": 0, "activity": 3.0, "sleep": 7.0, "stress": 5,
    }

STEPS = [
    (1, "Assessment"),
    (2, "Risk Score"),
    (3, "Explain AI"),
    (4, "Advice"),
    (5, "30-Day Plan"),
    (6, "Progress"),
    (7, "PDF Report"),
]

RISK_COLOURS = {"Low": "#10b981", "Moderate": "#f59e0b", "High": "#ef4444"}
RISK_ICONS = {"Low": "✅", "Moderate": "⚠️", "High": "🚨"}
FACTOR_ICONS = {
    "Smoking": "🚭", "Alcohol": "🍺", "Exercise": "🏋️", "Sleep": "😴",
    "Weight": "⚖️", "Stress": "🧘", "Chronic condition": "💊",
    "Age": "📅", "Overall": "🌟",
}


def tip_class(factor, tip):
    if factor == "Overall" or tip.startswith("Great"):
        return "tip-good"
    if factor in ("Smoking", "Chronic condition") or "high" in tip.lower() or "obese" in tip.lower():
        return "tip-bad"
    return "tip-warn"


def render_stepper(current_step: int):
    items = []
    for num, label in STEPS:
        if num < current_step:
            cls, icon = "step-done", "✓"
        elif num == current_step:
            cls, icon = "step-active", str(num)
        else:
            cls, icon = "step-todo", str(num)
        items.append(
            f'<div class="step-item {cls}">'
            f'<div class="step-dot">{icon}</div>'
            f'<div class="step-label">{label}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="stepper">{"".join(items)}</div>', unsafe_allow_html=True)


def render_module_header(step_num: int, title: str, subtitle: str):
    st.markdown(
        f'<div class="module-header">'
        f'<div class="module-tag">Module {step_num} of 7</div>'
        f'<div class="module-title">{title}</div>'
        f'<div class="module-sub">{subtitle}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def nav_buttons(step: int):
    st.markdown("<br>", unsafe_allow_html=True)
    col_prev, _, col_next = st.columns([1.2, 2, 1.2])
    with col_prev:
        if step > 1:
            if st.button("← Previous", use_container_width=True):
                st.session_state.step -= 1
                st.rerun()
    with col_next:
        if step < 7:
            if st.button("Next Module →", type="primary", use_container_width=True):
                st.session_state.step += 1
                st.rerun()
        else:
            if st.button("🔄 New Assessment", type="primary", use_container_width=True):
                st.session_state.step = 1
                st.rerun()


# ---------------- HEADER & LOGOUT ----------------
h1, h2 = st.columns([3.5, 1])
with h1:
    st.markdown(
        f'<div class="brand-bar" style="margin-bottom:0;">'
        f'<div class="brand-title">🛡️ HealthGuard AI</div>'
        f'<div class="brand-badge">👤 {st.session_state.user_id}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with h2:
    if st.button("Logout", use_container_width=True):
        st.session_state.user_id = None
        st.session_state.step = 1
        st.session_state.pop("last_result", None)
        st.rerun()

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
render_stepper(st.session_state.step)

step = st.session_state.step

# ---------------- MODULE 1: PERSONAL HEALTH ASSESSMENT ----------------
if step == 1:
    render_module_header(
        1,
        "Personal Health Assessment",
        "Enter your demographic and lifestyle details to begin your AI-powered health evaluation.",
    )
    fd = st.session_state.form_data

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 10, 100, int(fd["age"]))
        gender = c2.selectbox(
            "Gender", ["Male", "Female", "Other"],
            index=["Male", "Female", "Other"].index(fd["gender"]),
        )
        bmi = c3.number_input("BMI", 10.0, 50.0, float(fd["bmi"]), step=0.1)

        c4, c5, c6 = st.columns(3)
        chronic_opts = ["None", "Diabetes", "Hypertension", "Heart Disease"]
        chronic = c4.selectbox(
            "Chronic Disease History", chronic_opts,
            index=chronic_opts.index(fd["chronic"]),
        )
        smoke_opts = ["Never", "Former", "Current"]
        smoking = c5.selectbox(
            "Smoking Status", smoke_opts,
            index=smoke_opts.index(fd["smoking"]),
        )
        alcohol = c6.number_input("Alcohol (drinks/week)", 0, 80, int(fd["alcohol"]))

        c7, c8 = st.columns(2)
        activity = c7.number_input("Physical Activity (hours/week)", 0.0, 20.0, float(fd["activity"]), step=0.5)
        sleep = c8.number_input("Sleep Duration (hours/day)", 2.0, 14.0, float(fd["sleep"]), step=0.5)

        stress = st.slider("Stress Level (1 = Very Low, 10 = Very High)", 1, 10, int(fd["stress"]))
        save_hist = st.checkbox("Save this assessment to Progress History", value=True)

    st.markdown("<br>", unsafe_allow_html=True)
    _, col_cta = st.columns([2.2, 1.5])
    with col_cta:
        if st.button("Analyze & Next →", type="primary", use_container_width=True):
            inputs = {
                "age": age, "gender": gender, "bmi": bmi, "smoking": smoking,
                "alcohol": alcohol, "activity": activity, "sleep": sleep,
                "chronic": chronic, "stress": stress,
            }
            st.session_state.form_data = inputs
            row = pd.DataFrame([inputs])

            with st.spinner("Running HealthGuard AI & computing SHAP explanations..."):
                proba = model.predict_proba(row)[0]
                pred_idx = int(proba.argmax())
                pred = labels[pred_idx]
                probs_dict = {name: float(p) for name, p in zip(labels, proba)}
                shap_vals = compute_local_shap(model, explainer, row, pred_idx)
                advice = get_advice(age, gender, bmi, smoking, alcohol, activity, sleep, chronic, stress)
                plan = get_30_day_plan(age, bmi, smoking, alcohol, activity, sleep, chronic, stress)

            st.session_state["last_result"] = {
                "inputs": inputs, "pred": pred, "probs": probs_dict,
                "shap_vals": shap_vals, "advice": advice, "plan": plan,
            }
            if save_hist:
                save_assessment(
                    st.session_state.user_id,
                    {
                        **inputs,
                        "predicted_risk": pred,
                        "high_risk_prob": round(probs_dict.get("High", 0.0) * 100, 1),
                    },
                )

            st.session_state.step = 2
            st.rerun()

# ---------------- MODULE 2: AI HEALTH RISK PREDICTION ----------------
elif step == 2:
    render_module_header(
        2,
        "AI Health Risk Prediction",
        f"Predicted risk category and class confidence scores generated by {bundle.get('name', 'ML Model')}.",
    )
    res = st.session_state["last_result"]
    pred, probs = res["pred"], res["probs"]

    st.markdown(
        f'<div class="risk-card risk-{pred}">'
        f'<div class="label">Predicted Health Risk Level</div>'
        f'<div class="value">{RISK_ICONS.get(pred, "")} {pred.upper()}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    bars = []
    for name, p in sorted(probs.items(), key=lambda x: -x[1]):
        colour = RISK_COLOURS.get(name, "#2563eb")
        bars.append(
            f'<div class="prob-row">'
            f'<div class="prob-name">{name}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{p * 100:.1f}%; background:{colour};"></div></div>'
            f'<div class="prob-val">{p * 100:.1f}%</div>'
            f'</div>'
        )
    st.markdown(f'<div class="prob-card">{"".join(bars)}</div>', unsafe_allow_html=True)
    nav_buttons(step)

# ---------------- MODULE 3: EXPLAINABLE AI ----------------
elif step == 3:
    render_module_header(
        3,
        "Explainable AI (SHAP Analysis)",
        "See which personal and lifestyle factors had the strongest impact on your prediction.",
    )
    res = st.session_state["last_result"]
    sv = res["shap_vals"]
    top_idx = np.argsort(np.abs(sv))[-8:]

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        colors = ["#ef4444" if v > 0 else "#10b981" for v in sv[top_idx]]
        ax.barh(np.array(feature_names)[top_idx], sv[top_idx], color=colors, height=0.6)
        ax.axvline(0, color="#64748b", linewidth=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel(f"SHAP Impact on '{res['pred']}' Risk Probability", fontsize=10, color="#334155")
        ax.set_title("Red = Pushes Toward Predicted Risk  |  Green = Pushes Away", fontsize=10, color="#475569", pad=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if os.path.exists("shap_importance.png"):
        with st.expander("View Global Feature Importance (Dataset-Wide)"):
            st.image("shap_importance.png", use_container_width=True)

    nav_buttons(step)

# ---------------- MODULE 4: PERSONALIZED RECOMMENDATIONS ----------------
elif step == 4:
    render_module_header(
        4,
        "Personalized Recommendation Engine",
        "Targeted, practical lifestyle improvements tailored to your health profile.",
    )
    res = st.session_state["last_result"]
    for factor, tip in res["advice"]:
        icon = FACTOR_ICONS.get(factor, "•")
        st.markdown(
            f'<div class="tip {tip_class(factor, tip)}">'
            f'<div class="tip-title">{icon} {factor}</div>'
            f'<div class="tip-body">{tip}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    nav_buttons(step)

# ---------------- MODULE 5: 30-DAY ACTION PLAN ----------------
# ---------------- MODULE 5: 30-DAY ACTION PLAN ----------------
elif step == 5:
    render_module_header(
        5,
        "Personalized 30-Day Action Plan",
        "Your 4-week roadmap paired with an AI What-If simulation of your projected 30-day outcome.",
    )
    res = st.session_state["last_result"]
    curr = res["inputs"]
    target = get_30_day_targets(curr)

    # AI What-If Simulation
    target_proba = model.predict_proba(pd.DataFrame([target]))[0]
    target_pred = labels[int(target_proba.argmax())]
    curr_high = res["probs"].get("High", 0.0) * 100
    proj_high = float(target_proba[labels.index("High")]) * 100 if "High" in labels else 0.0
    diff_high = proj_high - curr_high

    if diff_high < -0.5:
        sim_msg = (
            f"Completing this 30-day plan could reduce your High-Risk probability from "
            f"<b>{curr_high:.1f}%</b> to <b>{proj_high:.1f}%</b> "
            f"(projected category: <b>{target_pred.upper()}</b>)."
        )
    else:
        sim_msg = (
            f"Following this 30-day plan helps stabilize your health profile "
            f"(projected category: <b>{target_pred.upper()}</b>, High-Risk score: <b>{proj_high:.1f}%</b>)."
        )

    st.markdown(
        '<div style="background:linear-gradient(135deg,#1e3a8a,#4f46e5);color:white;'
        'padding:18px 22px;border-radius:16px;margin-bottom:16px;'
        'box-shadow:0 6px 18px rgba(37,99,235,0.2);">'
        '<div style="font-size:0.78rem;text-transform:uppercase;letter-spacing:0.8px;opacity:0.85;font-weight:700;">'
        '✨ AI What-If Outcome Simulator</div>'
        f'<div style="font-size:1.02rem;margin-top:6px;line-height:1.5;">{sim_msg}</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Before vs. 30-Day Target Metric Cards
    with st.container(border=True):
        st.markdown("**🎯 Current vs. 30-Day Targets**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Exercise (hrs/wk)",
            f"{target['activity']:.1f}",
            f"{target['activity'] - curr['activity']:+.1f} vs now",
        )
        m2.metric(
            "Sleep (hrs/day)",
            f"{target['sleep']:.1f}",
            f"{target['sleep'] - curr['sleep']:+.1f} vs now",
        )
        m3.metric(
            "Stress (1-10)",
            f"{target['stress']}/10",
            f"{target['stress'] - curr['stress']:+d} vs now",
            delta_color="inverse",
        )
        m4.metric(
            "Alcohol (drinks/wk)",
            f"{target['alcohol']}",
            f"{target['alcohol'] - curr['alcohol']:+d} vs now",
            delta_color="inverse",
        )

    # 4-Week Roadmap
    for week, goals in res["plan"].items():
        with st.container(border=True):
            st.markdown(f"**{week}**")
            for g in goals:
                st.markdown(f"- {g}")

    nav_buttons(step)
# ---------------- MODULE 6: HEALTH PROGRESS TRACKING ----------------
elif step == 6:
    render_module_header(
        6,
        "Health Progress Tracking",
        f"Saved assessment history and lifestyle trends for {st.session_state.user_id}.",
    )
    hist = load_history(st.session_state.user_id)
    if hist.empty:
        st.info("No saved assessments found yet for your account.")
    else:
        with st.container(border=True):
            st.markdown("**Recent Assessments**")
            st.dataframe(hist.tail(15), use_container_width=True, hide_index=True)

        if len(hist) >= 2:
            with st.container(border=True):
                st.markdown("**Lifestyle & High-Risk Probability Trends**")
                chart_df = hist.set_index("timestamp")[["bmi", "activity", "sleep", "stress", "high_risk_prob"]]
                st.line_chart(chart_df)
    nav_buttons(step)


# ---------------- MODULE 7: HEALTH ASSESSMENT REPORT ----------------
elif step == 7:
    render_module_header(
        7,
        "Health Assessment & Progress Report",
        "Review your progress compared to past assessments, download your PDF report, or send it directly to WhatsApp.",
    )
    res = st.session_state["last_result"]
    sv = res["shap_vals"]
    top_idx = np.argsort(np.abs(sv))[::-1][:6]
    top_factors = [(feature_names[i], float(sv[i])) for i in top_idx]

    hist = load_history(st.session_state.user_id)
    progress = compare_progress(hist)

    if progress:
        st.caption(
            f"Comparing **{progress['prev_time']}** ({progress['prev_risk']}) → "
            f"**{progress['curr_time']}** ({progress['curr_risk']}) • "
            f"Total Assessments: **{progress['total_assessments']}**"
        )
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("**✅ What Improved**")
                for item in progress["improved"]:
                    st.markdown(f"- {item}")
        with c2:
            with st.container(border=True):
                st.markdown("**⚠️ What Did Not Improve**")
                for item in progress["not_improved"]:
                    st.markdown(f"- {item}")

        with st.container(border=True):
            st.markdown("**🎯 What You Should Focus On Next**")
            for item in progress["focus_next"]:
                st.markdown(f"- {item}")
    else:
        st.info(
            "This is your first saved assessment. Run a second assessment later to see "
            "a side-by-side breakdown of what improved, what didn't, and what to do next."
        )

    pdf_bytes = build_pdf_report(
        inputs=res["inputs"],
        pred=res["pred"],
        probs=res["probs"],
        top_factors=top_factors,
        advice=res["advice"],
        plan=res["plan"],
        user_id=st.session_state.user_id,
        progress=progress,
    )

    with st.container(border=True):
        st.success("Your personalized HealthGuard AI PDF report (with progress summary) is ready.")
        st.download_button(
            label="⬇️ Download HealthGuard AI Report (PDF)",
            data=pdf_bytes,
            file_name=f"HealthGuard_AI_{st.session_state.user_id}_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    with st.container(border=True):
        st.markdown("**💬 Send Report Directly on WhatsApp**")
        wa_phone = st.text_input(
            "WhatsApp Number (10-digit or with country code)",
            placeholder="e.g. 9876543210 or +919876543210",
        )
        digits_only = "".join(ch for ch in wa_phone if ch.isdigit())
        if len(digits_only) >= 10:
            wa_url = build_whatsapp_url(
                phone=wa_phone,
                user_id=st.session_state.user_id,
                pred=res["pred"],
                probs=res["probs"],
                top_factors=top_factors,
                advice=res["advice"],
                progress=progress,
            )
            st.link_button(
                "📲 Open & Send Report on WhatsApp",
                wa_url,
                type="primary",
                use_container_width=True,
            )
        else:
            st.caption("Enter a valid 10-digit mobile number to enable the WhatsApp send button.")

    nav_buttons(step)