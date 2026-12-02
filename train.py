"""Train, tune (GridSearchCV) and compare models; save the best pipeline.

Models: Logistic Regression, KNN, Random Forest, Gradient Boosting
(XGBoost if it can be loaded, otherwise scikit-learn HistGradientBoosting), ANN (MLP).
Selection of the best model uses 5-fold cross-validated macro F1 on the training set;
the held-out test set is used only for the final reported scores.
"""
import json
import time
import warnings

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

DATA_PATH = "data/healthcare_real_time_dataset.csv"

# ---------------- Load and clean ----------------
# keep_default_na=False: "None" in Chronic Disease History is a real category
df = pd.read_csv(DATA_PATH, keep_default_na=False)
df.columns = ["age", "gender", "bmi", "smoking", "alcohol", "activity",
              "sleep", "chronic", "stress", "risk"]
df = df.drop_duplicates().reset_index(drop=True)

le = LabelEncoder()
y = le.fit_transform(df["risk"])  # classes: High, Low, Moderate
X = df.drop(columns="risk")

num_cols = ["age", "bmi", "alcohol", "activity", "sleep", "stress"]
cat_cols = ["gender", "smoking", "chronic"]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Train: {len(X_tr)}  Test: {len(X_te)}  XGBoost available: {HAS_XGB}\n")

# ---------------- Models and hyperparameter grids ----------------
candidates = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {"clf__C": [0.01, 0.1, 1, 10]},
    ),
    "KNN": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": [5, 11, 21, 31], "clf__weights": ["uniform", "distance"]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {"clf__n_estimators": [200, 400],
         "clf__max_depth": [None, 5, 10],
         "clf__min_samples_leaf": [1, 5]},
    ),
    "ANN (MLP)": (
        MLPClassifier(max_iter=1000, random_state=42),
        {"clf__hidden_layer_sizes": [(32, 16), (64, 32)],
         "clf__alpha": [0.0001, 0.01]},
    ),
}

if HAS_XGB:
    candidates["XGBoost"] = (
        XGBClassifier(eval_metric="mlogloss", random_state=42),
        {"clf__n_estimators": [100, 300],
         "clf__max_depth": [3, 5],
         "clf__learning_rate": [0.05, 0.1]},
    )
else:
    candidates["Gradient Boosting (sklearn)"] = (
        HistGradientBoostingClassifier(random_state=42),
        {"clf__max_depth": [3, None],
         "clf__learning_rate": [0.05, 0.1],
         "clf__max_iter": [100, 200]},
    )

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results, best = [], {"cv": -1}

print(f"{'Model':28s} {'CV F1':>6s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'AUC':>6s}  time")
for name, (clf, grid) in candidates.items():
    t0 = time.time()
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    model = gs.best_estimator_
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    m = {
        "model": name,
        "best_params": {k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v)
                        for k, v in gs.best_params_.items()},
        "cv_f1": gs.best_score_,
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, average="macro", zero_division=0),
        "recall": recall_score(y_te, pred, average="macro", zero_division=0),
        "f1": f1_score(y_te, pred, average="macro"),
        "roc_auc": roc_auc_score(y_te, proba, multi_class="ovr"),
    }
    results.append(m)
    print(f"{name:28s} {m['cv_f1']:6.3f} {m['accuracy']:6.3f} {m['precision']:6.3f} "
          f"{m['recall']:6.3f} {m['f1']:6.3f} {m['roc_auc']:6.3f}  {time.time() - t0:.0f}s")
    if m["cv_f1"] > best["cv"]:
        best = {"cv": m["cv_f1"], "model": model, "name": name}

print("\nBest hyperparameters:")
for m in results:
    print(f"  {m['model']}: {m['best_params']}")

print(f"\nBest model (highest cross-validated F1): {best['name']}")
joblib.dump({"model": best["model"], "labels": list(le.classes_), "name": best["name"]},
            "model.joblib")
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved model.joblib and results.json")
