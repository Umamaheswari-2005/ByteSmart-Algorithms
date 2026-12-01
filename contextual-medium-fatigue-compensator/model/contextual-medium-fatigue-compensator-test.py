r"""
Contextual Medium Fatigue Compensator - Model Testing (CatBoost)

Commands:
    python model/test.py

What this code does:
    1. Loads Contextual-Medium-Fatigue-Compensator-model.pkl from the folder of this script.
    2. Loads ../data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset.csv and keeps only
       the rows of the held-out TEST students (never used for training or threshold tuning).
    3. Checks that no test student appears in the training student list.
    4. Evaluates the fatigue classifier: ROC-AUC, PR-AUC, accuracy, precision, recall, F1,
       confusion matrix, and the fatigue-label rate vs predicted rate for each current medium.
    5. Evaluates the medium recommender: accuracy and macro-F1.
    6. Prints a few sample predictions (actual label vs predicted probability and action).
"""

import pickle  # loads the saved model bundle
import sys  # lets the script stop with a clear message
from pathlib import Path  # builds file paths that work on Windows and Linux

import numpy as np  # numbers and arrays
import pandas as pd  # tables (DataFrames)
from sklearn.metrics import (  # evaluation metrics
    accuracy_score,  # share of correct predictions
    average_precision_score,  # PR-AUC
    classification_report,  # precision / recall / F1 per class
    confusion_matrix,  # counts of right and wrong predictions
    f1_score,  # F1 score
    roc_auc_score,  # ROC-AUC
)

MODEL_DIR = Path(__file__).resolve().parent  # folder of this script (model/)
DATA_FILE = MODEL_DIR.parent / "data" / "contextual-medium-fatigue-compensator-synthetic-dataset.csv"  # dataset path
MODEL_FILE = MODEL_DIR / "contextual-medium-fatigue-compensator-model.pkl"  # saved model path
FATIGUE_TARGET = "medium_fatigue_label"  # target 1: fatigue yes/no
MEDIUM_TARGET = "recommended_medium"  # target 2: best medium


def main() -> None:  # entry point of the script
    if not MODEL_FILE.exists():  # model missing
        sys.exit("Model file not found. Train first:\n"  # stop with instructions
                 "  python model/train.py")  # command
    if not DATA_FILE.exists():  # dataset missing
        sys.exit("Dataset not found. Run the generator first.")  # stop

    with open(MODEL_FILE, "rb") as f:  # open the pickle file
        bundle = pickle.load(f)  # load models, threshold and metadata

    df = pd.read_csv(DATA_FILE)  # load the dataset
    test_ids = set(bundle["test_student_ids"])  # held-out students
    if test_ids & set(bundle["train_student_ids"]):  # any overlap with training students
        sys.exit("Leakage: a test student is also in the training list.")  # stop
    test_df = df[df["student_id"].isin(test_ids)].reset_index(drop=True)  # keep only test students
    if test_df.empty:  # nothing found
        sys.exit("No test rows found. Was the dataset regenerated after training? Re-run the train script.")  # stop

    features = bundle["feature_columns"]  # input columns in training order
    threshold = bundle["threshold"]  # decision threshold saved during training
    X = test_df[features]  # model inputs (CatBoost reads the text columns directly)

    # ---------------- fatigue classifier ----------------
    y = test_df[FATIGUE_TARGET].to_numpy()  # actual fatigue labels
    prob = bundle["fatigue_model"].predict_proba(X)[:, 1]  # predicted fatigue probabilities
    pred = (prob >= threshold).astype(int)  # probabilities -> 0/1 predictions

    print(f"Test rows: {len(test_df)} | test students: {test_df['student_id'].nunique()} "  # test set size
          f"| fatigue rate: {y.mean() * 100:.1f}% | threshold: {threshold}")  # class balance and threshold
    print("\nFatigue classifier (held-out students)")  # section title
    print(f"  ROC-AUC  : {roc_auc_score(y, prob):.3f}")  # ranking quality
    print(f"  PR-AUC   : {average_precision_score(y, prob):.3f}  (no-skill level = {y.mean():.3f})")  # PR quality
    print(f"  Accuracy : {accuracy_score(y, pred):.3f}")  # overall accuracy
    print(f"  F1       : {f1_score(y, pred):.3f}")  # F1 score
    print("\nConfusion matrix (rows = actual, columns = predicted):")  # section title
    print(pd.DataFrame(confusion_matrix(y, pred), index=["actual 0", "actual 1"],  # matrix as a table
                       columns=["pred 0", "pred 1"]).to_string())  # print it
    print("\n" + classification_report(y, pred, target_names=["no fatigue", "fatigue"], digits=3))  # per-class report

    by_medium = (  # fatigue rate and predicted rate for every current medium
        test_df.assign(pred=pred, prob=prob)  # add predictions to the table
        .groupby("current_medium")  # group by medium
        .agg(rows=(FATIGUE_TARGET, "size"), actual_rate=(FATIGUE_TARGET, "mean"),  # counts and actual rate
             predicted_rate=("pred", "mean"), mean_probability=("prob", "mean"))  # predicted rate and mean probability
        .round(3)  # three decimals
    )
    print("By current medium:")  # section title
    print(by_medium.to_string())  # print the table

    # ---------------- medium recommender ----------------
    m_true = test_df[MEDIUM_TARGET].to_numpy()  # actual recommended mediums
    m_pred = np.asarray(bundle["recommender_model"].predict(X)).ravel()  # predicted mediums
    print("\nMedium recommender (held-out students)")  # section title
    print(f"  Accuracy : {accuracy_score(m_true, m_pred):.3f}  (4 classes; random guess = 0.250)")  # accuracy
    print(f"  Macro-F1 : {f1_score(m_true, m_pred, average='macro'):.3f}")  # macro F1

    # ---------------- sample predictions ----------------
    sample = test_df.sample(8, random_state=1)  # eight random test sessions
    idx = sample.index.to_numpy()  # their row positions
    out = pd.DataFrame({  # small results table
        "current_medium": sample["current_medium"].to_numpy(),  # medium used
        "time_of_day": sample["local_time_of_day"].to_numpy(),  # time of day
        "actual_fatigue": y[idx],  # actual label
        "fatigue_probability": prob[idx].round(3),  # predicted probability
        "action": np.where(pred[idx] == 1, "switch_format", "continue"),  # recommended action
    })
    print("\nSample predictions:")  # section title
    print(out.to_string(index=False))  # print the table


if __name__ == "__main__":  # run main() only when executed directly
    main()  # start testing
