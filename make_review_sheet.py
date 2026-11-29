"""
make_review_sheet.py -- build a SHORT sheet (about 45 rows, ~20 minutes) from gold_sheet.csv.

Why: the 300 gold labels are AI drafts. Reviewing all of them takes hours, but the draft is only
doubtful on a few rows, so a human reviews those plus a random spot-check of the confident ones:
  * every draft positive                       (17 rows: the whole evaluation depends on them)
  * every row the draft marked low/medium conf (uncertain rows)
  * a random sample of confident negatives     (spot-check: does the draft miss real positives?)

Fill the Reviewer_Label column with 1 (reasoning/bias risk) or 0 (neutral). The AI draft is hidden
so it cannot anchor you.   Then run:  python apply_review.py
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--gold", default="gold_sheet.csv")
ap.add_argument("--spot", type=int, default=20, help="confident negatives to spot-check")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

g = pd.read_csv(a.gold)
need = (g["Claude_Draft_Label"] == 1) | (g["Claude_Confidence"] != "high")
rest = g[~need & (g["Claude_Draft_Label"] == 0)]
pick = pd.concat([g[need], rest.sample(min(a.spot, len(rest)), random_state=a.seed)])
pick = pick.sample(frac=1, random_state=a.seed)          # shuffle so row order gives nothing away
out = pick[["Document", "Sentence_ID", "Sentence_Readable"]].copy()
out["Reviewer_Label"] = ""
out.to_csv("review_sheet.csv", index=False)
print(f"review_sheet.csv: {len(out)} rows ({int(need.sum())} uncertain/positive + "
      f"{len(out) - int(need.sum())} spot-checks). Fill Reviewer_Label with 1 or 0.")
