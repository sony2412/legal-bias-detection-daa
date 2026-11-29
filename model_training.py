"""
model_training.py — FIXED version.

What changed (and why):
1. De-duplicate: files such as "Vikash_Kumar ... (1).PDF" are copies of the same judgment.
   Copies in both train and test inflate accuracy.
2. Split BY DOCUMENT (GroupShuffleSplit): the model is tested on judgments it never saw.
3. Honest warning: the labels come from heuristic_bias_score() which is a formula over the
   SAME features, so accuracy here measures "can the forest relearn the formula", NOT
   "can it detect real bias". Real evaluation = evaluate_gold.py on human labels.
"""
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

FEATS = ['Word_Count', 'Evidence_Count', 'Reasoning_Count', 'Prosecution_Mentions', 'Defence_Mentions',
         'Contradiction_Count', 'Certainty_Count', 'Subjective_Count', 'Certainty_Support_Ratio', 'Contextual_Imbalance']


def base_doc(name):
    """'Vikash_Kumar_...2026 (1).PDF' and '... (2).PDF' -> same judgment."""
    return re.sub(r"\s*\(\d+\)", "", str(name)).lower()


def train_model(in_path, out_path):
    df = pd.read_csv(in_path)
    df["Group"] = df["Document"].map(base_doc)
    before = len(df)
    df = df.drop_duplicates(subset=["Group", "Sentence_Text"]).reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate rows from copied judgments "
          f"({df['Group'].nunique()} distinct judgments remain).")

    df["Risk"] = df["Bias_Risk_Score"].apply(lambda s: 0 if s == 0 else (1 if 1 <= s <= 2 else 2))
    if df["Risk"].nunique() < 2:
        print("Not enough classes to train.")
        return

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(df[FEATS], df["Risk"], groups=df["Group"]))
    X_train, X_test = df.loc[train_idx, FEATS], df.loc[test_idx, FEATS]
    y_train, y_test = df.loc[train_idx, "Risk"], df.loc[test_idx, "Risk"]
    print(f"Train: {len(train_idx)} rows / {df.loc[train_idx, 'Group'].nunique()} judgments | "
          f"Test: {len(test_idx)} rows / {df.loc[test_idx, 'Group'].nunique()} judgments")

    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced").fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    names = {0: "Low", 1: "Med", 2: "High"}
    present = sorted(set(y_test) | set(y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n",
          classification_report(y_test, y_pred, labels=present, target_names=[names[i] for i in present], zero_division=0))
    print("NOTE: labels are heuristic (see module docstring). Validate with evaluate_gold.py.")
    joblib.dump(rf, out_path)
    print(f"Model saved to {out_path}")


if __name__ == "__main__":
    train_model("bias_dataset.csv", "bias_model.pkl")
