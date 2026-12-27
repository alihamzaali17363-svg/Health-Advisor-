"""Heart-risk estimate from heart-disease.csv (educational, 302 patients)."""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .paths import MODELS, PROJECT

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
CATEGORY = ["cp", "restecg", "slope", "thal"]
FEATURES = NUMERIC + BINARY + CATEGORY

# Fields the form accepts: (lowest, highest) allowed value.
LIMITS = {"age": (18, 100), "sex": (0, 1), "trestbps": (70, 250), "chol": (80, 600), "fbs": (0, 1),
          "exang": (0, 1), "thalach": (50, 230), "cp": (0, 3), "oldpeak": (0, 10), "ca": (0, 3),
          "restecg": (0, 2), "slope": (0, 2), "thal": (1, 3)}
REQUIRED = ("age", "sex")
# What a person can fill in without a hospital test.
HOME_FIELDS = ["age", "sex", "trestbps", "chol", "fbs", "exang"]


def load():
    """Features and labels, where label 1 means heart disease.

    This copy of the data has its labels inverted: the target=1 group is younger,
    reaches higher heart rates and has less exercise angina. So target=0 is disease.
    """
    d = pd.read_csv(PROJECT / "heart-disease.csv").drop_duplicates().astype(float)
    d.loc[d.ca == 4, "ca"] = np.nan
    d.loc[d.thal == 0, "thal"] = np.nan
    return d[FEATURES], (d.target == 0).astype(int)


def build(kind="logistic", features=FEATURES):
    def keep(columns):
        return [c for c in columns if c in features]
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), keep(NUMERIC)),
        ("binary", SimpleImputer(strategy="most_frequent"), keep(BINARY)),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), keep(CATEGORY)),
    ])
    model = (LogisticRegression(alpha=3, max_iter=2000) if kind == "logistic" else
             RandomForestClassifier(300, min_samples_leaf=5, random_state=0))
    return make_pipeline(prepare, model)


def train():
    """One model for the everyday fields, one for when clinical results are given."""
    x, y = load()
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"home": build(features=HOME_FIELDS).fit(x[HOME_FIELDS], y), "full": build().fit(x, y)},
                MODELS / "heart.joblib")


def validate(values):
    """Clean the submitted form or raise ValueError naming the bad field."""
    clean = {}
    for name, value in values.items():
        if name not in LIMITS:
            raise ValueError(f"unknown field: {name}")
        if value is None or value == "":
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(name) from None
        low, high = LIMITS[name]
        if not low <= number <= high:
            raise ValueError(name)
        clean[name] = number
    for name in REQUIRED:
        if name not in clean:
            raise ValueError(name)
    return clean


def predict(values, models=None):
    clean = validate(values)
    models = models or joblib.load(MODELS / "heart.joblib")
    clinical = [f for f in clean if f not in HOME_FIELDS]
    which = "full" if len(clinical) >= 3 else "home"
    fields = FEATURES if which == "full" else HOME_FIELDS
    row = pd.DataFrame([{f: clean.get(f, np.nan) for f in fields}])
    p = float(models[which].predict_proba(row)[0, 1])
    return {"probability": round(p, 3), "band": "low" if p < 0.35 else "medium" if p < 0.65 else "high",
            "model": which, "missing": [f for f in fields if f not in clean]}
