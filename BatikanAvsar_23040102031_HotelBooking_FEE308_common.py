"""Shared data foundation and evaluation protocol (FEE308, team Hotel Booking).

Both members import this module, so cleaning, split, folds, metrics and threshold
rule are identical. Everything that LEARNS from data is a scikit-learn step and is
fitted inside the training folds only.
"""
import hashlib
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, PredefinedSplit, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)

SEED = 42
N_FOLDS = 5
TARGET = "is_canceled"
N_JOBS = int(os.environ.get("HOTEL_N_JOBS", "-1"))   # set to limit CPU use
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "hotel_bookings.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _folder in (RESULTS, FIGURES):
    _folder.mkdir(exist_ok=True)
SPLIT_FILE = RESULTS / "split_indices.csv"
METRICS = ["PR-AUC", "F1", "Recall", "ROC-AUC"]      # PR-AUC is the primary metric

# Not usable at booking time (leakage) or excluded by design.
EXCLUDED = {
    "reservation_status": "leaks the target",
    "reservation_status_date": "leaks the target",
    "assigned_room_type": "known only at check-in (leakage)",
    "company": "94.3% missing; replaced by has_company",
    "arrival_date_year": "only three years; does not generalise",
    "arrival_date_week_number": "redundant with arrival month",
}

# ---------------------------------------------------------------- data and split
def load_raw():
    if not DATA.exists():
        raise FileNotFoundError(f"{DATA} is missing - see 'Data' in README.md")
    return pd.read_csv(DATA)


def make_split(df):
    """Stratified 80/20 split plus 5 stratified folds; stored for every member."""
    train, _ = train_test_split(df.index, test_size=0.20, stratify=df[TARGET],
                                random_state=SEED)
    train = np.sort(train)
    fold = pd.Series(-1, index=df.index, name="fold")          # -1 = test set
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(cv.split(train, df.loc[train, TARGET])):
        fold.loc[train[val]] = k
    fold.rename_axis("row_id").to_csv(SPLIT_FILE)
    return fold


def load_fold():
    return pd.read_csv(SPLIT_FILE, index_col="row_id")["fold"]


def load_train():
    """Training rows only: X, y and the shared CV splitter."""
    df, fold = load_raw(), load_fold()
    part = df[fold >= 0]
    return part.drop(columns=TARGET), part[TARGET], PredefinedSplit(fold[fold >= 0])


def load_test():
    """Held-out rows. Call once, after every choice has been made."""
    df, fold = load_raw(), load_fold()
    part = df[fold < 0]
    return part.drop(columns=TARGET), part[TARGET]

# ------------------------------------------------- cleaning, features, encoding
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
SKEWED = ["lead_time", "adr"]
COUNTS = ["arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
          "adults", "children", "babies", "previous_cancellations",
          "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
          "required_car_parking_spaces", "total_of_special_requests",
          "total_nights", "total_guests", "prev_cancel_share"]
READY = ["is_city_hotel", "is_repeated_guest", "has_company", "month_sin", "month_cos"]
MEAL = ["SC", "BB", "HB", "FB"]
NOMINAL = ["market_segment", "distribution_channel", "deposit_type", "customer_type",
           "reserved_room_type"]
HIGH_CARD = ["country", "agent"]


def build_features(X):
    """Row-wise cleaning and feature construction (learns nothing from the data)."""
    out = X.copy()
    out["is_city_hotel"] = (X["hotel"] == "City Hotel").astype(int)
    out["has_company"] = X["company"].notna().astype(int)
    out["agent"] = ["none" if pd.isna(a) else str(int(a)) for a in X["agent"]]
    out["meal"] = X["meal"].replace("Undefined", "SC")        # both mean "no package" [1]
    month = X["arrival_date_month"].map({m: i for i, m in enumerate(MONTHS)}).astype(float)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["total_nights"] = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    out["total_guests"] = X["adults"] + X["children"] + X["babies"]
    past = X["previous_cancellations"] + X["previous_bookings_not_canceled"]
    out["prev_cancel_share"] = (X["previous_cancellations"] / past.where(past > 0)).fillna(0.0)
    for c in NOMINAL + HIGH_CARD + ["meal"]:
        col = out[c].astype(object)
        # LightGBM does not accept spaces in feature names, so "Online TA" -> "Online_TA"
        out[c] = col.where(col.notna(), np.nan).str.replace(" ", "_")
    return out


class QuantileCapper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each column to percentiles learned on the data passed to fit."""

    def __init__(self, low=0.001, high=0.999):
        self.low, self.high = low, high

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.lower_ = X.quantile(self.low).to_numpy()
        self.upper_ = X.quantile(self.high).to_numpy()
        return self

    def transform(self, X):
        return pd.DataFrame(X).clip(self.lower_, self.upper_, axis=1)


def _log1p(X):
    return np.log1p(X.clip(lower=0))


def make_preprocessor(scale, drop=()):
    keep = lambda cols: [c for c in cols if c not in drop]
    tail = [("scale", StandardScaler())] if scale else []
    freq = lambda: SimpleImputer(strategy="most_frequent")
    return ColumnTransformer([
        ("skewed", Pipeline([("cap", QuantileCapper()),
                             ("log", FunctionTransformer(_log1p, feature_names_out="one-to-one"))]
                            + tail), keep(SKEWED)),
        ("counts", Pipeline([("impute", freq()), ("cap", QuantileCapper())] + tail), keep(COUNTS)),
        ("ready", "passthrough", keep(READY)),
        ("meal", Pipeline([("order", OrdinalEncoder(categories=[MEAL]))] + tail), keep(["meal"])),
        ("nominal", OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist",
                                  sparse_output=False), keep(NOMINAL)),
        ("high_card", Pipeline([("impute", freq()),
                                ("onehot", OneHotEncoder(min_frequency=0.01,
                                                         handle_unknown="infrequent_if_exist",
                                                         sparse_output=False))]), keep(HIGH_CARD)),
    ], verbose_feature_names_out=False)


def mutual_info_sampled(X, y):
    """Mutual information on at most 20,000 rows of the training fold (for speed)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if len(y) > 20_000:
        X, _, y, _ = train_test_split(X, y, train_size=20_000, stratify=y, random_state=SEED)
    binary = np.array([len(np.unique(c)) <= 2 for c in X.T])
    X[:, binary] = X[:, binary] > X[:, binary].min(axis=0)      # scaled 0/1 back to 0/1
    return mutual_info_classif(X, y, discrete_features=binary, random_state=SEED)


# The folder name depends on this file, so results cached by an older version are never reused.
_VERSION = hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:8]
CACHE = Memory(Path(tempfile.gettempdir()) / f"hotel_cache_{_VERSION}", verbose=0)


def make_pipeline(model, scale=False, selector=None, drop=(), cache=False):
    steps = [("build", FunctionTransformer(build_features)),
             ("prep", make_preprocessor(scale, drop))]
    if selector is not None:
        steps.append(("select", clone(selector)))
    steps.append(("model", clone(model)))
    pipe = Pipeline(steps, memory=CACHE if cache else None)
    return pipe.set_output(transform="pandas")

# ------------------------------------------------------------------- evaluation
def tune(pipe, grid, X, y, cv, rows=None):
    """GridSearchCV on PR-AUC over the shared folds. rows = optional row subsample."""
    if rows is not None:
        idx, _ = train_test_split(np.arange(len(y)), train_size=rows, stratify=y,
                                  random_state=SEED)
        idx = np.sort(idx)
        X, y, cv = X.iloc[idx], y.iloc[idx], PredefinedSplit(cv.test_fold[idx])
    gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=N_JOBS,
                      refit=False, error_score="raise")
    gs.fit(X, y)
    table = pd.DataFrame(gs.cv_results_["params"])
    table["PR-AUC mean"] = gs.cv_results_["mean_test_score"]
    table["PR-AUC sd"] = gs.cv_results_["std_test_score"]
    return gs.best_params_, table.sort_values("PR-AUC mean", ascending=False)


def predict_cancelled(p, threshold):
    """0/1 decision. Rounding keeps parallel summation noise (~1e-16) from flipping ties."""
    return (np.round(p, 12) >= round(threshold, 12)).astype(int)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, np.round(p, 12))
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[np.argmax(f1)])


def score(y, p, threshold):
    hat = predict_cancelled(p, threshold)
    return {"PR-AUC": average_precision_score(y, p), "F1": f1_score(y, hat, zero_division=0),
            "Recall": recall_score(y, hat, zero_division=0), "ROC-AUC": roc_auc_score(y, p)}


def cross_validate_model(pipe, X, y, cv, fixed_threshold=None):
    """Shared 5-fold evaluation.

    F1/recall of a fold use the F1-optimal threshold of the OTHER folds' out-of-fold
    predictions; the threshold kept for the test set uses all of them.
    """
    y_arr, folds = y.to_numpy(), cv.test_fold
    oof, train_ap, seconds, n_feat = np.zeros(len(y)), [], [], []
    rng = np.random.default_rng(SEED)
    for tr, va in cv.split():
        m = clone(pipe)
        t = time.perf_counter()
        m.fit(X.iloc[tr], y.iloc[tr])
        seconds.append(time.perf_counter() - t)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        sub = rng.choice(tr, 10_000, replace=False) if len(tr) > 10_000 else tr
        train_ap.append(average_precision_score(y_arr[sub], m.predict_proba(X.iloc[sub])[:, 1]))
        n_feat.append(m[:-1].transform(X.iloc[va[:5]]).shape[1])
    rows = []
    for k in np.unique(folds):
        va = folds == k
        thr = fixed_threshold if fixed_threshold is not None else \
            best_f1_threshold(y_arr[~va], oof[~va])
        rows.append(score(y_arr[va], oof[va], thr))
    per_fold = pd.DataFrame(rows)
    res = {"n_features": int(np.median(n_feat))}
    for met in METRICS:
        res[f"{met} mean"], res[f"{met} sd"] = per_fold[met].mean(), per_fold[met].std()
    res["train PR-AUC"] = float(np.mean(train_ap))
    res["overfit gap"] = res["train PR-AUC"] - res["PR-AUC mean"]
    res["fit time (s)"] = float(np.mean(seconds))
    res["threshold"] = fixed_threshold if fixed_threshold is not None else \
        best_f1_threshold(y_arr, oof)
    return res, oof


def comparison_table(results):
    """Table required by the criteria: mean ± sd, test scores, best value per metric in bold."""
    out = results[["model", "feature set", "n_features"]].copy()
    best = {}
    for met in METRICS:
        out[f"{met} (CV)"] = [f"{a:.3f} ± {b:.3f}" for a, b in
                              zip(results[f"{met} mean"], results[f"{met} sd"])]
        best[f"{met} (CV)"] = results[f"{met} mean"].idxmax()
    for met in METRICS:
        out[f"{met} (test)"] = results[f"{met} test"].map("{:.3f}".format)
        best[f"{met} (test)"] = results[f"{met} test"].idxmax()
    out["overfit gap"] = results["overfit gap"].map("{:.3f}".format)
    out["fit time (s)"] = results["fit time (s)"].map("{:.1f}".format)

    def bold(col):
        return ["font-weight:bold;background:#d9ead3;color:#000" if best.get(col.name) == i else ""
                for i in col.index]
    return out.style.apply(bold).hide(axis="index")


def savefig(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
