"""SHAP feature-importance plots for the saved model.

Uses the fastest suitable explainer:
  - tree models (Random Forest, XGBoost) -> TreeExplainer
  - Logistic Regression                  -> LinearExplainer
  - anything else (KNN, ANN, sklearn gradient boosting) -> KernelExplainer (slower, 60 samples)

Run:  python explain.py
Outputs: shap_importance.png (bar chart) and shap_summary.png (beeswarm, class 'High').
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

bundle = joblib.load("model.joblib")
pipe, labels = bundle["model"], bundle["labels"]

df = pd.read_csv("data/healthcare_real_time_dataset.csv", keep_default_na=False)
df.columns = ["age", "gender", "bmi", "smoking", "alcohol", "activity",
              "sleep", "chronic", "stress", "risk"]
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="risk")

pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
Xt = pre.transform(X)
if hasattr(Xt, "toarray"):
    Xt = Xt.toarray()
Xt = np.asarray(Xt, dtype=float)
names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]

kind = clf.__class__.__name__
if kind in ("RandomForestClassifier", "XGBClassifier"):
    sample = Xt[:300]
    sv = shap.TreeExplainer(clf).shap_values(sample)
elif kind == "LogisticRegression":
    sample = Xt[:300]
    sv = shap.LinearExplainer(clf, Xt).shap_values(sample)
else:
    background = shap.sample(Xt, 50, random_state=42)
    sample = Xt[:60]
    sv = shap.KernelExplainer(clf.predict_proba, background).shap_values(sample)

# Normalise to shape (classes, samples, features)
if isinstance(sv, list):
    sv = np.stack(sv)
else:
    sv = np.asarray(sv)
    if sv.ndim == 3:            # (samples, features, classes)
        sv = np.transpose(sv, (2, 0, 1))
    else:                       # binary-style (samples, features)
        sv = sv[None]

# Overall importance = mean |SHAP| over classes and samples
imp = np.abs(sv).mean(axis=(0, 1))
order = np.argsort(imp)
plt.figure(figsize=(8, 6))
plt.barh(np.array(names)[order], imp[order], color="#4a78a8")
plt.xlabel("Mean |SHAP value| (average over the three risk classes)")
plt.title(f"Feature importance ({bundle['name']})")
plt.tight_layout()
plt.savefig("shap_importance.png", dpi=150)
plt.close()
print("Saved shap_importance.png")

# Beeswarm for the 'High' class
cls = labels.index("High") if "High" in labels else 0
shap.summary_plot(sv[cls], sample, feature_names=names, show=False)
plt.title(f"SHAP summary for class '{labels[cls]}'")
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
plt.close()
print("Saved shap_summary.png")

print("\nTop features:")
for i in np.argsort(imp)[::-1][:8]:
    print(f"  {names[i]:30s} {imp[i]:.4f}")
