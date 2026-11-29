"""
make_gold_sheet.py — create a sheet of sentences for YOU (and a friend) to label by hand.

    python make_gold_sheet.py                 -> gold_sheet.csv

Open it in Excel and fill Human_Label:   1 = shows bias risk   0 = neutral / well-reasoned
Bias risk here means: overconfident or unsupported conclusion, emotive wording, one-sided framing.
Label WITHOUT looking at the model's scores. Aim for 300 labelled rows; have a second person label
the same sheet and report their agreement (Cohen's kappa) in your report.
"""
import re
import pandas as pd

df = pd.read_csv("bias_dataset.csv")
df["Group"] = df["Document"].map(lambda n: re.sub(r"\s*\(\d+\)", "", str(n)).lower())
df = df.drop_duplicates(subset=["Group", "Sentence_Text"])
df = df[df["Word_Count"] >= 8]                              # skip headings / fragments
sheet = df.sample(n=min(300, len(df)), random_state=7)[["Document", "Sentence_ID", "Sentence_Text"]]
sheet["Human_Label"] = ""
sheet["Human_Label_2"] = ""    # friend's labels, for Cohen's kappa
sheet.to_csv("gold_sheet.csv", index=False, encoding="utf-8-sig")
print(f"Wrote gold_sheet.csv with {len(sheet)} sentences. Fill the Human_Label column (1 or 0).")
