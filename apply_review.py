"""
apply_review.py -- merge review_sheet.csv back into gold_sheet.csv and record who labelled what.

Rows you reviewed  -> Human_Label = your answer, Label_Source = 'Human reviewed (<name>)'.
Rows you did not   -> keep the AI draft, Label_Source stays 'AI draft (Claude); not reviewed'.
Prints the draft-vs-human agreement (Cohen's kappa) on the reviewed rows, which is itself a result:
it says how reliable the AI drafts are, and the spot-check rows estimate how many positives were missed.

    python apply_review.py --name "Sony"
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--gold", default="gold_sheet.csv")
ap.add_argument("--review", default="review_sheet.csv")
ap.add_argument("--name", required=True, help="who did the review (goes into Label_Source)")
a = ap.parse_args()

g = pd.read_csv(a.gold)
r = pd.read_csv(a.review, dtype=str, keep_default_na=False)
r = r[r["Reviewer_Label"].isin(["0", "1"])]
if r.empty:
    raise SystemExit("No rows with Reviewer_Label 0/1 yet.")
r["Reviewer_Label"] = r["Reviewer_Label"].astype(int)
r["Sentence_ID"] = r["Sentence_ID"].astype(int)
key = ["Document", "Sentence_ID"]
g = g.merge(r[key + ["Reviewer_Label"]], on=key, how="left")
done = g["Reviewer_Label"].notna()

draft, human = g.loc[done, "Claude_Draft_Label"].astype(int), g.loc[done, "Reviewer_Label"].astype(int)
n = len(draft)
po = (draft == human).mean()
pe = sum(((draft == k).mean()) * ((human == k).mean()) for k in (0, 1))
kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
print(f"{n} rows reviewed by {a.name}; agreement with AI draft {po:.2f}, Cohen's kappa {kappa:.2f}")
flip10 = int(((draft == 1) & (human == 0)).sum())
flip01 = int(((draft == 0) & (human == 1)).sum())
print(f"  draft positive -> you said neutral: {flip10};  draft negative -> you said positive: {flip01}")

g.loc[done, "Human_Label"] = g.loc[done, "Reviewer_Label"].astype(int)
g["Label_Source"] = "AI draft (Claude); not reviewed"
g.loc[done, "Label_Source"] = f"Human reviewed ({a.name})"
g = g.drop(columns=["Reviewer_Label"])
g.to_csv(a.gold, index=False)
print(f"Saved {a.gold}. Human_Label now has {int(g['Human_Label'].sum())} positives; "
      f"{int(done.sum())} rows human-reviewed, {int((~done).sum())} still AI draft.")
