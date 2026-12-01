"""
TRAIN SCRIPT  (run from the main folder)
    uv run python model/Psychometric-Item-Response-Assessment-Evaluator-train.py

What it does
  1. Reads the response-level dataset from data/ and turns it into ONE ROW PER ITEM (observable statistics only).
  2. Reads data/truth_items.csv to get the true item parameters (used only as training TARGETS).
  3. Trains 5 Random-Forest models:
        difficulty_b, discrimination_a, guessing_c   -> regressors
        flawed                                       -> binary classifier
        validity                                     -> 3-class classifier (Valid / Questionable / Invalid)
  4. Saves everything in model/ as a pickle file (the test script and app.py load this file).
"""
# ------------------------------------------------------------------ imports
import pickle                                    # to save the trained models in .pkl format
from datetime import datetime                    # to store the training time inside the pickle
from pathlib import Path                         # clean, OS-independent file paths (works on Windows)

import numpy as np                               # numeric helpers (log, nan, where)
import pandas as pd                              # tables / CSV reading
import sklearn                                   # only used to store the sklearn version in the pickle
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor   # the ML algorithms
from sklearn.impute import SimpleImputer         # fills missing feature values (median)
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split   # hold-out split + CV
from sklearn.pipeline import Pipeline            # imputer + model packed together as one object

# ------------------------------------------------------------------ path configuration
MODEL_DIR = Path(__file__).resolve().parent      # .../main/model  (folder of this script)
ROOT_DIR = MODEL_DIR.parent                      # .../main        (project root)
DATA_DIR = ROOT_DIR / "data"                     # .../main/data
DATASET_CSV = DATA_DIR / "psychometric-item-response-assessment-evaluator-synthetic-dataset.csv"   # responses table
TRUTH_ITEMS_CSV = DATA_DIR / "truth_items.csv"   # true a / b / c / flawed values (targets only)
MODEL_PKL = MODEL_DIR / "psychometric-item-response-assessment-evaluator-model.pkl"                # output pickle

# ------------------------------------------------------------------ settings
SEED = 42                                        # fixed random seed -> same result every run
TEST_SIZE = 0.2                                  # 20% of items are kept aside for the test script
MIN_RT_MS = 1000                                 # response faster than 1 sec = rapid guess -> row dropped
MIN_STUDENT_ITEMS = 5                            # student needs >= 5 answers to build a reliable rest-score
VALIDITY_MIN_SLOPE = 0.75                        # non-flawed item with true slope below this = "Questionable"

# Columns the model sees (all are observable from real assessment logs, nothing from the truth file)
FEATURES = [
    "n_responses", "p_value", "final_correct_rate", "hint_first_rate",
    "mean_log_rt", "sd_log_rt", "rt_gap_wrong_minus_right",
    "item_rest_corr", "prior_score_corr", "p_lower", "p_upper", "discrimination_index",
    "text_length", "n_options", "is_choose_1", "is_fill_in_1", "is_algebra",
    "n_skill_dims", "Q_dim1", "Q_dim2", "Q_dim3",
]

# target name -> model type
TARGETS = {
    "difficulty_b": "regression",                # 1. Item Difficulty Analysis
    "discrimination_a": "regression",            # 2. Item Discrimination Analysis
    "guessing_c": "regression",                  # 3. Guessing Analysis
    "flawed": "classification",                  # 4. Assessment Quality Audit (flawed item?)
    "validity": "classification",                # 5. Item Validity Report (Valid / Questionable / Invalid)
}


# ------------------------------------------------------------------ helper: fast per-item correlation
def group_corr(df, col_a, col_b):
    """Correlation of col_a and col_b inside every item (vectorised, no slow apply)."""
    tmp = df.assign(_ab=df[col_a] * df[col_b], _aa=df[col_a] ** 2, _bb=df[col_b] ** 2)   # products needed for cov
    m = tmp.groupby("problem_id")[[col_a, col_b, "_ab", "_aa", "_bb"]].mean()            # per-item means
    cov = m["_ab"] - m[col_a] * m[col_b]                                                  # covariance = E[ab]-E[a]E[b]
    var = (m["_aa"] - m[col_a] ** 2) * (m["_bb"] - m[col_b] ** 2)                         # product of variances
    return (cov / np.sqrt(var)).replace([np.inf, -np.inf], np.nan)                        # inf (no variance) -> NaN


# ------------------------------------------------------------------ step 1: response rows -> item rows
def build_item_features(df):
    df = df.dropna(subset=["first_attempt_correct"]).copy()           # drop unscored rows (no outcome)
    df = df[~(df["first_response_time_ms"] < MIN_RT_MS)].copy()       # drop rapid guesses
    df["y"] = df["first_attempt_correct"].astype(float)               # IRT outcome = first attempt (0/1)
    df["rt"] = df["first_response_time_ms"]                            # generator no longer injects 7-day placeholder times
    df["log_rt"] = np.log(df["rt"])                                   # response time is skewed -> use log

    g = df.groupby("user_id")["y"]                                    # group rows by student
    df["stu_n"] = g.transform("count")                                # how many answers each student has
    df["stu_sum"] = g.transform("sum")                                # how many each student got right
    df = df[df["stu_n"] >= MIN_STUDENT_ITEMS].copy()                  # keep students with enough answers
    df["rest"] = (df["stu_sum"] - df["y"]) / (df["stu_n"] - 1)        # student's accuracy on the OTHER items (ability proxy)
    df["hint_first"] = (df["first_action"] == "hint").astype(float)   # 1 if student asked a hint before answering

    # ---- simple per-item aggregates
    items = df.groupby("problem_id").agg(
        n_responses=("y", "size"),                                    # number of answers to this item
        p_value=("y", "mean"),                                        # proportion correct (classical difficulty)
        final_correct_rate=("final_correct", "mean"),                 # correct after retries
        hint_first_rate=("hint_first", "mean"),                       # help-seeking rate
        mean_log_rt=("log_rt", "mean"),                               # average log response time
        sd_log_rt=("log_rt", "std"),                                  # spread of log response time
        text_length=("text_length", "first"),                         # item metadata (same for all rows of the item)
        n_options=("n_options", "first"),
        problem_type=("problem_type", "first"),
        Q_dim1=("Q_dim1", "first"), Q_dim2=("Q_dim2", "first"), Q_dim3=("Q_dim3", "first"),
    )

    # ---- psychometric statistics
    items["item_rest_corr"] = group_corr(df, "y", "rest")             # item-rest correlation (point-biserial style)
    items["prior_score_corr"] = group_corr(df, "y", "prior_year_math_score")   # criterion validity vs last year's score
    lo, hi = df["rest"].quantile(0.20), df["rest"].quantile(0.80)     # bottom 20% / top 20% ability cut-offs
    items["p_lower"] = df[df["rest"] <= lo].groupby("problem_id")["y"].mean()  # p-value of low-ability students (guessing signal)
    items["p_upper"] = df[df["rest"] >= hi].groupby("problem_id")["y"].mean()  # p-value of high-ability students
    items["discrimination_index"] = items["p_upper"] - items["p_lower"]        # classical discrimination index
    rt = df.groupby(["problem_id", "y"])["log_rt"].mean().unstack()   # mean log RT for wrong (0) and right (1)
    items["rt_gap_wrong_minus_right"] = rt[0.0] - rt[1.0]             # wrong answers usually take longer

    # ---- encode metadata as numbers
    items["is_choose_1"] = (items["problem_type"] == "choose_1").astype(int)
    items["is_fill_in_1"] = (items["problem_type"] == "fill_in_1").astype(int)
    items["is_algebra"] = (items["problem_type"] == "algebra").astype(int)
    items["n_skill_dims"] = items[["Q_dim1", "Q_dim2", "Q_dim3"]].sum(axis=1)   # how many skills the item loads on
    return items[FEATURES]                                            # one row per item, only model columns


# ------------------------------------------------------------------ step 2: targets from the truth file
def build_targets(truth_path):
    truth = pd.read_csv(truth_path).set_index("problem_id")           # true item parameters
    t = pd.DataFrame(index=truth.index)
    t["difficulty_b"] = truth["b_design"]                             # true difficulty (logit scale)
    t["discrimination_a"] = truth[["a1", "a2", "a3"]].sum(axis=1)     # true total slope on loaded skills (signed)
    t["guessing_c"] = truth["c"]                                      # true guessing parameter
    t["flawed"] = truth["flawed_item"].astype(int)                    # 1 = near-zero / negative discrimination
    t["validity"] = np.where(truth["flawed_item"], "Invalid",         # flawed -> Invalid
                    np.where(t["discrimination_a"] < VALIDITY_MIN_SLOPE, "Questionable", "Valid"))   # weak slope -> Questionable
    return t


# ------------------------------------------------------------------ model factories
def make_regressor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),   # fill NaN with column median
        ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
    ])


def make_classifier():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",   # rare classes get more weight
                                         random_state=SEED, n_jobs=-1)),
    ])


# ------------------------------------------------------------------ choose the flawed-item cut-off using TRAIN data only
def choose_flawed_threshold(train):
    """Flawed items are rare (6%), so 0.5 is too strict. Pick the cut-off with the best F1 on 5-fold CV predictions."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)                    # keeps the flawed ratio in every fold
    oof = cross_val_predict(make_classifier(), train[FEATURES], train["flawed"], cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.10, 0.61, 0.05)                                                   # candidate cut-offs
    scores = [f1_score(train["flawed"], (oof >= t).astype(int), zero_division=0) for t in grid]
    return float(round(grid[int(np.argmax(scores))], 2))                                 # cut-off with highest F1


# ------------------------------------------------------------------ quick hold-out metrics (stored in the pickle)
def holdout_metrics(models, test, flawed_threshold):
    X = test[FEATURES]
    out = {}
    for name, kind in TARGETS.items():
        y_true, pred = test[name], models[name].predict(X)
        if name == "flawed":                                          # use the CV-selected cut-off instead of 0.5
            pred = (models[name].predict_proba(X)[:, 1] >= flawed_threshold).astype(int)
        if kind == "regression":
            out[name] = {"MAE": round(float(mean_absolute_error(y_true, pred)), 4),
                         "R2": round(float(r2_score(y_true, pred)), 4)}
        else:
            m = {"accuracy": round(float(accuracy_score(y_true, pred)), 4),
                 "f1_macro": round(float(f1_score(y_true, pred, average="macro")), 4)}
            if y_true.nunique() == 2:                                 # ROC-AUC needs both classes in the test part
                m["roc_auc"] = round(float(roc_auc_score(y_true, models[name].predict_proba(X)[:, 1])), 4)
            out[name] = m
    return out


# ------------------------------------------------------------------ main
def main():
    for p in (DATASET_CSV, TRUTH_ITEMS_CSV):                          # make sure the data exists first
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run the generator script inside data/ first.")

    print("Reading dataset ...")
    responses = pd.read_csv(DATASET_CSV)                              # response-level table
    features = build_item_features(responses)                         # -> one row per item
    targets = build_targets(TRUTH_ITEMS_CSV)                          # -> true labels per item
    data = features.join(targets, how="inner")                        # join on problem_id
    print(f"Item table: {data.shape[0]} items x {len(FEATURES)} features")
    print("Validity classes:", data["validity"].value_counts().to_dict())

    strat = data["validity"] if data["validity"].value_counts().min() >= 2 else None   # keep class ratio in both parts
    train_idx, test_idx = train_test_split(data.index, test_size=TEST_SIZE, random_state=SEED, stratify=strat)
    train, test = data.loc[train_idx], data.loc[test_idx]             # train items / held-out items
    print(f"Train items: {len(train)} | Test items: {len(test)}")

    models = {}
    for name, kind in TARGETS.items():                                # train one model per target
        model = make_regressor() if kind == "regression" else make_classifier()
        model.fit(train[FEATURES], train[name])                       # learn from TRAIN items only
        models[name] = model
        print(f"  trained: {name} ({kind})")

    flawed_threshold = choose_flawed_threshold(train)                 # cut-off for the flawed classifier
    print(f"  flawed-item probability cut-off (from CV): {flawed_threshold}")
    metrics = holdout_metrics(models, test, flawed_threshold)         # quick score on unseen items
    for name, m in metrics.items():
        print(f"  {name:18s} {m}")

    bundle = {                                                        # everything the test script and API need
        "models": models,
        "features": FEATURES,
        "targets": TARGETS,
        "test_data": test,                                            # held-out items (features + true labels)
        "metrics": metrics,
        "flawed_threshold": flawed_threshold,                         # used by test script and app.py
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "algorithm": "RandomForest (scikit-learn) on item-level psychometric features",
        "sklearn_version": sklearn.__version__,
        "dataset_file": DATASET_CSV.name,
        "n_items_total": int(len(data)),
        "n_train_items": int(len(train)),
        "n_test_items": int(len(test)),
    }
    with open(MODEL_PKL, "wb") as f:                                  # "wb" = write binary
        pickle.dump(bundle, f)                                        # save as pickle
    print(f"\nModel saved -> {MODEL_PKL}")


if __name__ == "__main__":                                            # run main() only when executed directly
    main()
