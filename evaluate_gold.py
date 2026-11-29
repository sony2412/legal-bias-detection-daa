"""
evaluate_gold.py — precision / recall / F1 against YOUR human labels.

    python evaluate_gold.py                   (after filling gold_sheet.csv)

Compares three detectors on the same labelled sentences:
  1. heuristic   : Bias_Risk_Score > 0            (dataset_prep.py formula)
  2. lexicon     : any certainty / subjective cue (word lists only)
  3. forest      : RandomForest from model_training.py (if bias_model.pkl exists)
Add your NLI pipeline as a 4th row by joining main.py's CSV output on Sentence text.
"""
import os
import joblib
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

gold = pd.read_csv("gold_sheet.csv")
gold = gold[gold["Human_Label"].astype(str).str.strip().isin(["0", "1"])].copy()
if gold.empty:
    raise SystemExit("No labelled rows found. Fill the Human_Label column first.")
gold["Human_Label"] = gold["Human_Label"].astype(int)

data = pd.read_csv("bias_dataset.csv")
df = gold.merge(data.drop(columns=["Sentence_Text"]), on=["Document", "Sentence_ID"], how="left")

preds = {
    "heuristic (formula)": (df["Bias_Risk_Score"] > 0).astype(int),
    "lexicon cues only": ((df["Certainty_Count"] > 0) | (df["Subjective_Count"] > 0)).astype(int),
}
if os.path.exists("bias_model.pkl"):
    from model_training import FEATS
    preds["random forest"] = (joblib.load("bias_model.pkl").predict(df[FEATS]) > 0).astype(int)

print(f"{len(df)} labelled sentences, {df['Human_Label'].sum()} marked as biased\n")
print(f"{'detector':<22}{'precision':>10}{'recall':>9}{'F1':>8}")
for name, p in preds.items():
    pr, rc, f1, _ = precision_recall_fscore_support(df["Human_Label"], p, average="binary", zero_division=0)
    print(f"{name:<22}{pr:>10.2f}{rc:>9.2f}{f1:>8.2f}")
