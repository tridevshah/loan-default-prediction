"""Train the deployed model and write the files the app reads.

Run once, locally, with the Kaggle CSV saved as data/Loan_Default.csv:

    python train_model.py        # takes a few minutes

Writes models/model.joblib and models/report.json, and pins scikit-learn in requirements.txt to the
version used here so the saved model loads on Streamlit Cloud. Commit all three.

What it trains:
  * "leaky" version  - the notebook's pipeline, including the property_value / LTV missing-flags.
  * "clean" version  - only loans where every application field is recorded (see the leak page in the app).
    No blank is ever filled in, so there are no stand-in values for the model to latch onto. The five
    models are compared on this version and the best one is the deployed model.
"""
import json
import re
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import loan_pipeline as lp

RS = lp.RANDOM_STATE
NEEDS_SCALING = {"Logistic Regression", "K-Nearest Neighbors"}
# Best parameters found by RandomizedSearchCV in the notebook (Gradient Boosting)
TUNED_GB = dict(subsample=0.85, n_estimators=200, max_depth=3, learning_rate=0.1, random_state=RS)
FORM_CATEGORICAL = ["loan_limit", "Gender", "approv_in_adv", "loan_type", "loan_purpose", "Credit_Worthiness",
                    "open_credit", "business_or_commercial", "Neg_ammortization", "interest_only",
                    "lump_sum_payment", "construction_type", "occupancy_type", "total_units", "credit_type",
                    "co-applicant_credit_type", "age", "submission_of_application", "Region"]
FORM_NUMERIC = ["loan_amount", "property_value", "income", "Credit_Score", "dtir1", "term"]
# Application fields that have blanks in the raw data. The clean version keeps only complete loans.
COMPLETE_CASE_COLS = ["loan_limit", "approv_in_adv", "loan_purpose", "Neg_ammortization", "term", "property_value",
                      "income", "age", "submission_of_application", "dtir1"]
LEAK_FIELDS = ["rate_of_interest", "Interest_rate_spread", "Upfront_charges", "property_value", "dtir1", "income", "term"]


def py(obj):
    """Make numpy types JSON-friendly."""
    if isinstance(obj, dict):
        return {k: py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [py(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def score(y, pred, prob):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, prob)}


def split(df):
    X, y = df.drop(columns="Status"), df["Status"]
    return train_test_split(X, y, test_size=0.30, random_state=RS, stratify=y)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


df = pd.read_csv(lp.DATA_PATH)
log(f"Loaded {df.shape[0]:,} rows from {lp.DATA_PATH}")

# ------------------------------------------------------------------ the leak
leak = {"base_rate_all": float(df["Status"].mean()), "fields": []}
for field in LEAK_FIELDS:
    miss = df[field].isna()
    if miss.any():
        leak["fields"].append({"field": field, "n_missing": int(miss.sum()),
                               "rate_missing": float(df.loc[miss, "Status"].mean()),
                               "rate_present": float(df.loc[~miss, "Status"].mean())})

log("Leaky version (notebook pipeline, missing-flags kept) ...")
Xtr, Xte, ytr, yte = split(df)
Ftr, state_leaky = lp.preprocess(Xtr, flags=True)
Fte, _ = lp.preprocess(Xte, state_leaky)
gb_leaky = GradientBoostingClassifier(n_estimators=200, random_state=RS).fit(Ftr, ytr)
prob = gb_leaky.predict_proba(Fte)[:, 1]
m = score(yte, (prob >= 0.5).astype(int), prob)
imp = pd.Series(gb_leaky.feature_importances_, index=Ftr.columns)
leak.update({
    "auc_with_flags": m["ROC-AUC"], "recall_with_flags": m["Recall"], "accuracy_with_flags": m["Accuracy"],
    "flag_importance_share": float(imp[["property_value_missing", "LTV_missing"]].sum()),
    "n_features_with_flags": int(Ftr.shape[1]),
})
log(f"  ROC-AUC {m['ROC-AUC']:.4f}; the two flags hold {leak['flag_importance_share']:.0%} of the importance")

# ------------------------------------------------------------- clean version
dfc = df.dropna(subset=COMPLETE_CASE_COLS).reset_index(drop=True)
log(f"Clean version: {len(dfc):,} of {len(df):,} loans have every application field recorded")
Xtr, Xte, ytr, yte = split(dfc)
Ftr, state = lp.preprocess(Xtr, flags=False)
Fte, _ = lp.preprocess(Xte, state)
scaler = StandardScaler().fit(Ftr)
Ftr_s = pd.DataFrame(scaler.transform(Ftr), columns=Ftr.columns, index=Ftr.index)
Fte_s = pd.DataFrame(scaler.transform(Fte), columns=Fte.columns, index=Fte.index)

candidates = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RS),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=RS),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RS),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=RS),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
}
rows = []
for name, model in candidates.items():
    log(f"  training {name} ...")
    A, B = (Ftr_s, Fte_s) if name in NEEDS_SCALING else (Ftr, Fte)
    model.fit(A, ytr)
    prob = model.predict_proba(B)[:, 1]
    rows.append({"Model": name, **score(yte, model.predict(B), prob)})
comparison = sorted(rows, key=lambda r: r["ROC-AUC"], reverse=True)
best_name = comparison[0]["Model"]
log(f"Best baseline: {best_name} (ROC-AUC {comparison[0]['ROC-AUC']:.4f})")

if best_name == "Gradient Boosting":
    final, params = GradientBoostingClassifier(**TUNED_GB), TUNED_GB
else:
    final = candidates[best_name]
    params = final.get_params()
use_scaler = best_name in NEEDS_SCALING
A, B = (Ftr_s, Fte_s) if use_scaler else (Ftr, Fte)
final.fit(A, ytr)
prob = final.predict_proba(B)[:, 1]
pred = final.predict(B)
final_metrics = score(yte, pred, prob)
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()

if hasattr(final, "feature_importances_"):
    values = final.feature_importances_
elif hasattr(final, "coef_"):
    values = np.abs(final.coef_[0]) / np.abs(final.coef_[0]).sum()
else:
    values = np.zeros(len(Ftr.columns))
importance = sorted(zip(Ftr.columns, values), key=lambda t: -t[1])[:15]

# the leaky model's AUC on the same footing, plus what's left in dtir1
leak["auc_after_fix"] = comparison[[r["Model"] for r in comparison].index("Gradient Boosting")]["ROC-AUC"]

# ------------------------------------------------- reference values for the app form
order = {"age": list(lp.AGE_MAP), "total_units": list(lp.UNITS_MAP)}
inputs = {"ranges": {}, "defaults": {}, "categories": {}}
for col in FORM_NUMERIC:
    s = dfc[col].dropna()
    inputs["ranges"][col] = {"min": float(s.min()), "max": float(s.max()), "p01": float(s.quantile(0.01)),
                             "p99": float(s.quantile(0.99))}
    inputs["defaults"][col] = float(s.median())
for col in FORM_CATEGORICAL:
    s = dfc[col].dropna()
    inputs["defaults"][col] = s.mode()[0]
    levels = sorted(s.unique())
    inputs["categories"][col] = [v for v in order[col] if v in set(levels)] if col in order else levels

report = py({
    "sklearn_version": sklearn.__version__,
    "n_rows_total": len(df), "n_rows_used": len(dfc), "n_train": len(ytr), "n_test": len(yte),
    "base_rate": float(dfc["Status"].mean()), "n_features": int(Ftr.shape[1]),
    "leak": leak, "comparison": comparison,
    "final": {"name": best_name, "params": {k: v for k, v in params.items() if k != "random_state"},
              "metrics": final_metrics, "confusion": [[tn, fp], [fn, tp]], "importance": importance},
    "inputs": inputs,
})
lp.MODEL_PATH.parent.mkdir(exist_ok=True)
# Models trained with class_weight="balanced" overstate default probabilities (they act as if 50% of loans
# default). The app corrects for that with the true training default rate.
prior = float(ytr.mean()) if getattr(final, "class_weight", None) == "balanced" else None
joblib.dump({"model": final, "state": state, "scaler": scaler if use_scaler else None, "prior": prior},
            lp.MODEL_PATH, compress=3)
lp.REPORT_PATH.write_text(json.dumps(report, indent=1), encoding="utf-8")

# pin scikit-learn so the pickle loads on Streamlit Cloud
req = (lp.ROOT / "requirements.txt")
lines = [l for l in req.read_text().splitlines() if l.strip() and not re.match(r"scikit-learn|joblib", l)]
req.write_text("\n".join(lines + [f"scikit-learn=={sklearn.__version__}", "joblib"]) + "\n")

log(f"Saved {lp.MODEL_PATH.name} ({lp.MODEL_PATH.stat().st_size / 1e6:.1f} MB) and {lp.REPORT_PATH.name}")
print("\nPaste into the README:\n")
print("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |\n|---|---|---|---|---|---|")
for r in comparison:
    print(f"| {r['Model']} | {r['Accuracy']:.3f} | {r['Precision']:.3f} | {r['Recall']:.3f} | {r['F1']:.3f} | {r['ROC-AUC']:.3f} |")
print(f"\nWith the missing-flag leak: ROC-AUC {leak['auc_with_flags']:.3f}  ->  after the fix: {leak['auc_after_fix']:.3f}")
