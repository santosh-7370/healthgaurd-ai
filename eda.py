"""Data cleaning checks and exploratory data analysis (EDA).

Run:  python eda.py
Outputs: printed summary, eda_summary.txt and PNG plots in the eda/ folder.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = "data/healthcare_real_time_dataset.csv"
OUT = "eda"
os.makedirs(OUT, exist_ok=True)
lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


# ---------------- Cleaning checks ----------------
# keep_default_na=False: the text "None" in Chronic Disease History is a real category
df = pd.read_csv(DATA_PATH, keep_default_na=False)
df.columns = ["age", "gender", "bmi", "smoking", "alcohol", "activity",
              "sleep", "chronic", "stress", "risk"]

log("=== CLEANING CHECKS ===")
log(f"Shape: {df.shape}")
log(f"Missing values per column:\n{df.isna().sum().to_string()}")
log(f"Empty-string cells: {(df.astype(str).apply(lambda c: c.str.strip() == '')).sum().sum()}")
log(f"Duplicate rows: {df.duplicated().sum()}")
n_before = len(df)
df = df.drop_duplicates()
log(f"Rows after dropping duplicates: {len(df)} (removed {n_before - len(df)})")

log("\nData types:")
log(df.dtypes.to_string())

log("\nValue ranges (sanity check):")
log(df[["age", "bmi", "alcohol", "activity", "sleep", "stress"]].agg(["min", "max"]).T.to_string())

# Outliers by the 1.5 x IQR rule (reported, not removed)
log("\nOutliers by 1.5 x IQR rule (kept in data):")
for c in ["age", "bmi", "alcohol", "activity", "sleep", "stress"]:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    log(f"  {c:9s}: {n_out}")

# ---------------- EDA ----------------
num_cols = ["age", "bmi", "alcohol", "activity", "sleep", "stress"]
cat_cols = ["gender", "smoking", "chronic"]
order = ["Low", "Moderate", "High"]

log("\n=== EDA ===")
log("\nSummary statistics:")
log(df[num_cols].describe().round(2).T.to_string())

log("\nClass distribution (Health Risk Level):")
log(df["risk"].value_counts().reindex(order).to_string())

for c in cat_cols:
    log(f"\n{c} vs risk (row %):")
    log((pd.crosstab(df[c], df["risk"], normalize="index")[order] * 100).round(1).to_string())

log("\nMean of numeric features by risk level:")
log(df.groupby("risk")[num_cols].mean().reindex(order).round(2).to_string())

corr = df[num_cols].corr()
log("\nCorrelation between numeric features:")
log(corr.round(2).to_string())

# Correlation of each feature with the risk level (ordinal 0/1/2) for reference
df["risk_ord"] = df["risk"].map({"Low": 0, "Moderate": 1, "High": 2})
log("\nCorrelation of numeric features with risk level (Low=0, Moderate=1, High=2):")
log(df[num_cols + ["risk_ord"]].corr()["risk_ord"].drop("risk_ord").round(3).to_string())

# ---------------- Plots ----------------
# 1. Class distribution
plt.figure(figsize=(5, 4))
counts = df["risk"].value_counts().reindex(order)
plt.bar(counts.index, counts.values, color=["#4c9a6a", "#e0a030", "#c0504d"])
for i, v in enumerate(counts.values):
    plt.text(i, v + 5, str(v), ha="center")
plt.title("Health Risk Level distribution")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig(f"{OUT}/01_class_distribution.png", dpi=150)
plt.close()

# 2. Histograms of numeric features
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, c in zip(axes.ravel(), num_cols):
    ax.hist(df[c], bins=20, color="#4a78a8", edgecolor="white")
    ax.set_title(c)
plt.suptitle("Distribution of numeric features")
plt.tight_layout()
plt.savefig(f"{OUT}/02_numeric_histograms.png", dpi=150)
plt.close()

# 3. Boxplots of numeric features by risk level
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, c in zip(axes.ravel(), num_cols):
    data = [df.loc[df["risk"] == r, c] for r in order]
    ax.boxplot(data)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(order)
    ax.set_title(f"{c} by risk level")
plt.tight_layout()
plt.savefig(f"{OUT}/03_boxplots_by_risk.png", dpi=150)
plt.close()

# 4. Categorical features vs risk (stacked percentage bars)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, c in zip(axes, cat_cols):
    ct = pd.crosstab(df[c], df["risk"], normalize="index")[order] * 100
    ct.plot(kind="bar", stacked=True, ax=ax, color=["#4c9a6a", "#e0a030", "#c0504d"])
    ax.set_title(f"{c} vs risk (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig(f"{OUT}/04_categorical_vs_risk.png", dpi=150)
plt.close()

# 5. Correlation heatmap
plt.figure(figsize=(6, 5))
plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(num_cols)), num_cols, rotation=45, ha="right")
plt.yticks(range(len(num_cols)), num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        plt.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.title("Correlation of numeric features")
plt.tight_layout()
plt.savefig(f"{OUT}/05_correlation_heatmap.png", dpi=150)
plt.close()

with open("eda_summary.txt", "w") as f:
    f.write("\n".join(lines))
print(f"\nSaved eda_summary.txt and 5 plots in the '{OUT}/' folder")
