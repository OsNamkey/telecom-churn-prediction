"""Shared data preparation used by the prediction script and the GUI.

The steps here are the same steps shown (one by one) in Notebook/project.ipynb.
"""
import numpy as np
import pandas as pd

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

# Every allowed category. Any other spelling is mapped back to one of these.
CATEGORIES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes"],
    "OnlineBackup": ["No", "Yes"],
    "DeviceProtection": ["No", "Yes"],
    "TechSupport": ["No", "Yes"],
    "StreamingTV": ["No", "Yes"],
    "StreamingMovies": ["No", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)",
                      "Electronic check", "Mailed check"],
    "Churn": ["No", "Yes"],
}
ALIASES = {"m": "male", "f": "female", "y": "yes", "n": "no", "1": "yes", "0": "no",
           "no internet service": "no", "no phone service": "no",
           "monthly": "month-to-month", "month to month": "month-to-month"}
REQUIRED = [c for c in CATEGORIES if c != "Churn"] + ["tenure", "MonthlyCharges"]


def standardize(series, allowed):
    """Fix spaces, capital letters and short forms such as M / F."""
    lookup = {a.lower(): a for a in allowed}

    def fix(value):
        if pd.isna(value):
            return np.nan
        key = " ".join(str(value).split()).lower()
        if key.endswith(".0"):
            key = key[:-2]
        if key in lookup:
            return lookup[key]
        return lookup.get(ALIASES.get(key, key), np.nan)

    return series.map(fix).astype(object)


def to_number(series):
    """Turn text such as '$70.35' or '12 months' into numbers."""
    text = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(text, errors="coerce")


def clean(raw):
    """Return (clean table, list of (step, rows or cells affected))."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("These required columns are missing: " + ", ".join(missing))

    df, log = raw.copy(), []
    if "DataSource" in df.columns:
        df = df.drop(columns="DataSource")
        log.append(("Removed the useless DataSource column", len(raw)))

    changed = 0
    for col, allowed in CATEGORIES.items():
        if col in df.columns:
            new = standardize(df[col], allowed)
            changed += int(((new.astype(str) != df[col].astype(str)) & df[col].notna()).sum())
            df[col] = new
    log.append(("Standardized category labels", changed))

    if "TotalCharges" not in df.columns:
        df["TotalCharges"] = np.nan
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        df[col] = to_number(df[col])
    log.append(("Converted charge and tenure columns to numbers", 3))

    bad_tenure = df["tenure"].notna() & ~df["tenure"].between(0, 72)
    bad_monthly = df["MonthlyCharges"].notna() & ~df["MonthlyCharges"].between(15, 150)
    df.loc[bad_tenure, "tenure"] = np.nan
    df.loc[bad_monthly, "MonthlyCharges"] = np.nan
    log.append(("Removed impossible tenure / monthly charge values",
                int(bad_tenure.sum() + bad_monthly.sum())))

    if "customerID" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset="customerID", keep="first")
        log.append(("Removed duplicate customers", before - len(df)))
        df = df.drop(columns="customerID")

    log.append(("Filled missing values", int(df[REQUIRED].isna().sum().sum()
                                              + df["TotalCharges"].isna().sum())))
    for col in CATEGORIES:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0] if df[col].notna().any()
                                     else CATEGORIES[col][0])
    group_median = df.groupby(["InternetService", "PhoneService"])["MonthlyCharges"].transform("median")
    df["MonthlyCharges"] = (df["MonthlyCharges"].fillna(group_median)
                            .fillna(df["MonthlyCharges"].median()).fillna(64.76))
    # tenure can be rebuilt from TotalCharges / MonthlyCharges
    estimate = (df["TotalCharges"] / df["MonthlyCharges"]).round().clip(0, 72)
    df["tenure"] = df["tenure"].fillna(estimate).fillna(df["tenure"].median()).fillna(0)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    df["tenure"] = df["tenure"].astype(int)
    return df.reset_index(drop=True), log


def add_features(df):
    """Create the new features used by the models."""
    out = df.copy()
    out["NumServices"] = (out[SERVICES] == "Yes").sum(axis=1) + (out["InternetService"] != "No")
    out["AvgMonthlySpend"] = np.where(out["tenure"] > 0,
                                      out["TotalCharges"] / out["tenure"].clip(lower=1),
                                      out["MonthlyCharges"])
    out["AutoPay"] = out["PaymentMethod"].str.contains("automatic").astype(int)
    out["LogTotalCharges"] = np.log1p(out["TotalCharges"])
    out["TenureGroup"] = pd.cut(out["tenure"], [-1, 12, 24, 48, 72],
                                labels=["0-1 year", "1-2 years", "2-4 years", "4-6 years"]).astype(str)
    return out


def encode(featured, columns=None):
    """One-hot encode. `columns` forces the same columns as in training."""
    x = featured.drop(columns=["Churn", "TotalCharges"], errors="ignore")
    cats = x.select_dtypes(exclude="number").columns
    x = pd.get_dummies(x, columns=list(cats), dtype=int)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x


def predict_all(df_clean, models, prep):
    """Run the four saved models on cleaned rows."""
    featured = add_features(df_clean)
    # one-hot with the full category list, then align to the training columns
    x = encode(featured, prep["columns"])
    x[prep["scaled_columns"]] = prep["scaler"].transform(x[prep["scaled_columns"]])
    z = prep["cluster_scaler"].transform(featured[prep["cluster_features"]])

    out = pd.DataFrame(index=df_clean.index)
    for key, name in [("problem1_lecture", "Logistic Regression"),
                      ("problem1_selfstudy", "Random Forest")]:
        prob = models[key].predict_proba(x)[:, 1]
        out[name] = np.where(models[key].predict(x) == 1, "Will leave", "Will stay")
        out[name + " - risk %"] = (prob * 100).round(1)
    out["K-Means group"] = [prep["kmeans_names"][i] for i in models["problem2_lecture"].predict(z)]
    out["Gaussian Mixture group"] = [prep["gmm_names"][i] for i in models["problem2_selfstudy"].predict(z)]
    return out


def load_models(folder):
    import joblib
    from pathlib import Path
    folder = Path(folder)
    names = ["problem1_lecture", "problem1_selfstudy", "problem2_lecture", "problem2_selfstudy"]
    missing = [n for n in names + ["preprocessors"] if not (folder / f"{n}.joblib").exists()]
    if missing:
        raise FileNotFoundError("Model files not found: " + ", ".join(missing)
                                + ". Run the notebook first.")
    models = {n: joblib.load(folder / f"{n}.joblib") for n in names}
    return models, joblib.load(folder / "preprocessors.joblib")
