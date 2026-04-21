"""
Module 5 Week B — Stretch 5B-S1 (Improved Version)
Hyperparameter Tuning & Nested Cross-Validation

Key idea:
- Demonstrate selection bias using nested CV
- Compare Random Forest (small grid) vs Decision Tree (large grid)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import f1_score

# ─────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen",
    "has_partner", "has_dependents", "contract_months",
]

# ─────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────
df = pd.read_csv("data/telecom_churn.csv")
X = df[FEATURES]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(f"Train: {len(X_train)} | Test: {len(X_test)} | Churn rate: {y_train.mean():.2%}")


# =============================================
# PART 1 — GridSearchCV
# =============================================
print("\n" + "=" * 60)
print("PART 1 — GridSearchCV")
print("=" * 60)

param_grid_rf = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
}

inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

grid = GridSearchCV(
    rf,
    param_grid_rf,
    scoring="f1",
    cv=inner_cv,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

print("\nBest Params:", grid.best_params_)
print("Best Inner CV F1:", round(grid.best_score_, 4))


# ─────────────────────────────────────────────
# Heatmap
# ─────────────────────────────────────────────
best_mss = grid.best_params_["min_samples_split"]

results = pd.DataFrame(grid.cv_results_)
filtered = results[results["param_min_samples_split"] == best_mss]

filtered["depth"] = filtered["param_max_depth"].astype(str)

heatmap = filtered.pivot_table(
    index="depth",
    columns="param_n_estimators",
    values="mean_test_score"
).reindex(["3", "5", "10", "20", "None"])

plt.figure(figsize=(8, 5))
sns.heatmap(
    heatmap,
    annot=True,
    fmt=".3f",
    cmap="YlOrRd",
    linewidths=0.5
)
plt.title("Random Forest GridSearch (F1 Score)")
plt.xlabel("n_estimators")
plt.ylabel("max_depth")
plt.tight_layout()
plt.savefig("results/gridsearch_heatmap.png", dpi=120)
plt.close()

print("Saved: results/gridsearch_heatmap.png")


# =============================================
# PART 2 — Nested Cross Validation
# =============================================
print("\n" + "=" * 60)
print("PART 2 — Nested Cross-Validation")
print("=" * 60)

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=99)
inner_cv_nested = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ─────────────────────────────────────────────
# Models + grids
# ─────────────────────────────────────────────

rf_grid = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5, 10],
}  # 18 combos

dt_grid = {
    "max_depth": [3, 5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}  # 135 combos


def nested_cv(model, grid, name):
    inner_scores, outer_scores = [], []

    for i, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), 1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        gs = GridSearchCV(
            model,
            grid,
            scoring="f1",
            cv=inner_cv_nested,
            n_jobs=-1
        )

        gs.fit(X_tr, y_tr)

        preds = gs.best_estimator_.predict(X_te)
        outer_f1 = f1_score(y_te, preds)

        inner_scores.append(gs.best_score_)
        outer_scores.append(outer_f1)

        print(f"{name} Fold {i}: inner={gs.best_score_:.4f} | outer={outer_f1:.4f}")

    return np.array(inner_scores), np.array(outer_scores)


# Run models
print("\n--- Random Forest (small grid) ---")
rf_inner, rf_outer = nested_cv(
    RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
    rf_grid,
    "RF"
)

print("\n--- Decision Tree (large grid) ---")
dt_inner, dt_outer = nested_cv(
    DecisionTreeClassifier(class_weight="balanced", random_state=42),
    dt_grid,
    "DT"
)


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
rf_gap = (rf_inner - rf_outer).mean()
dt_gap = (dt_inner - dt_outer).mean()


summary = pd.DataFrame({
    "Model": ["Random Forest", "Decision Tree"],
    "Inner CV F1": [rf_inner.mean(), dt_inner.mean()],
    "Outer CV F1": [rf_outer.mean(), dt_outer.mean()],
    "Gap (Bias)": [rf_gap, dt_gap]
})

print("\n" + summary.to_string(index=False))


summary.to_csv("results/nested_cv_results.csv", index=False)


# =============================================
# Visualization
# =============================================

# Inner vs Outer per fold
plt.figure(figsize=(10,5))
plt.plot(rf_inner, label="RF Inner", marker="o")
plt.plot(rf_outer, label="RF Outer", marker="o")
plt.plot(dt_inner, label="DT Inner", marker="o")
plt.plot(dt_outer, label="DT Outer", marker="o")
plt.title("Nested CV: Inner vs Outer Scores")
plt.legend()
plt.tight_layout()
plt.savefig("results/nested_cv_lines.png", dpi=120)
plt.close()

# Gap comparison
plt.figure(figsize=(6,4))
plt.bar(["RF", "DT"], [rf_gap, dt_gap], color=["green", "red"])
plt.title("Selection Bias (Inner - Outer)")
plt.axhline(0, linestyle="--")
plt.tight_layout()
plt.savefig("results/gap.png", dpi=120)
plt.close()

print("\nSaved all plots in /results")