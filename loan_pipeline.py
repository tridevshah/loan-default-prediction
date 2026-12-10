"""Preprocessing shared by train_model.py and the Streamlit app.

Mirrors blocks 6-10 of the notebook (imputation, encoding, ratio features, dropped columns), so the
app scores a loan with exactly the same steps the model was trained with.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "Loan_Default.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORT_PATH = ROOT / "models" / "report.json"
RANDOM_STATE = 42

BINARY_MAPS = {
    "Credit_Worthiness": {"l1": 0, "l2": 1},
    "open_credit": {"nopc": 0, "opc": 1},
    "business_or_commercial": {"nob/c": 0, "b/c": 1},
    "Neg_ammortization": {"not_neg": 0, "neg_amm": 1},
    "interest_only": {"not_int": 0, "int_only": 1},
    "lump_sum_payment": {"not_lpsm": 0, "lpsm": 1},
    "construction_type": {"sb": 0, "mh": 1},
    "Secured_by": {"home": 0, "land": 1},
    "co-applicant_credit_type": {"CIB": 0, "EXP": 1},
    "submission_of_application": {"to_inst": 0, "not_inst": 1},
    "loan_limit": {"cf": 0, "ncf": 1},
    "approv_in_adv": {"nopre": 0, "pre": 1},
    "Security_Type": {"direct": 0, "Indriect": 1},  # spelling as in the original dataset
}
ONEHOT_COLS = ["Gender", "loan_type", "loan_purpose", "occupancy_type", "credit_type", "Region"]
AGE_MAP = {"<25": 0, "25-34": 1, "35-44": 2, "45-54": 3, "55-64": 4, "65-74": 5, ">74": 6}
UNITS_MAP = {"1U": 1, "2U": 2, "3U": 3, "4U": 4}
MEDIAN_COLS = ["dtir1", "property_value", "income", "term"]
MODE_COLS = ["loan_limit", "approv_in_adv", "submission_of_application", "age", "loan_purpose", "Neg_ammortization"]
RATIO_COLS = ["loan_to_income_ratio", "property_to_income_ratio", "property_to_loan_ratio"]
# Not used for prediction: identifiers, constants, and the columns that leak the outcome.
# "EQUI" is the credit_type dummy, dropped in the notebook as well.
DROP_COLS = ["ID", "year", "Secured_by", "Security_Type", "rate_of_interest",
             "Interest_rate_spread", "Upfront_charges", "EQUI"]


def preprocess(raw: pd.DataFrame, state: dict | None = None, flags: bool = False):
    """Fit (state=None) or apply (state given) the preprocessing. Returns (features, state).

    flags=True adds the two 'was it missing' indicator columns the original notebook used. They are
    kept only so the leak can be demonstrated; the deployed model is trained with flags=False.
    """
    fit = state is None
    if fit:
        state = {"flags": flags, "medians": {}, "modes": {}, "dummies": {}, "ratio_medians": {}}
    X = raw.copy()
    if "LTV" not in X:
        X["LTV"] = np.nan

    if state["flags"]:
        X["property_value_missing"] = X["property_value"].isna().astype(int)
        X["LTV_missing"] = X["LTV"].isna().astype(int)

    for col in MEDIAN_COLS:
        if fit:
            state["medians"][col] = float(X[col].median())
        X[col] = X[col].fillna(state["medians"][col])
    # LTV is loan_amount / property_value * 100, so it is calculated rather than median-filled
    X["LTV"] = X["LTV"].fillna(X["loan_amount"] / X["property_value"] * 100)

    for col in MODE_COLS:
        if fit:
            state["modes"][col] = X[col].mode()[0]
        X[col] = X[col].fillna(state["modes"][col])

    for col, mapping in BINARY_MAPS.items():
        if col in X:
            X[col] = X[col].map(mapping)

    for col in ONEHOT_COLS:
        if fit:
            state["dummies"][col] = pd.get_dummies(X[col], drop_first=True, dtype=int).columns.tolist()
        dummies = pd.get_dummies(X[col], dtype=int).reindex(columns=state["dummies"][col], fill_value=0)
        X = pd.concat([X.drop(columns=col), dummies], axis=1)

    X["age"] = X["age"].map(AGE_MAP)
    X["total_units"] = X["total_units"].map(UNITS_MAP)

    X["loan_to_income_ratio"] = X["loan_amount"] / X["income"].replace(0, np.nan)
    X["property_to_income_ratio"] = X["property_value"] / X["income"].replace(0, np.nan)
    X["property_to_loan_ratio"] = X["property_value"] / X["loan_amount"].replace(0, np.nan)
    for col in RATIO_COLS:
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
        if fit:
            state["ratio_medians"][col] = float(X[col].median())
        X[col] = X[col].fillna(state["ratio_medians"][col])

    X = X.drop(columns=[c for c in DROP_COLS if c in X.columns])
    if fit:
        state["columns"] = X.columns.tolist()
    return X[state["columns"]], state
