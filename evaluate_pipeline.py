"""
evaluate_pipeline.py -- evaluate the REAL detector (NLI + lexicon, 'Combined_Risk') against gold_sheet.csv.

evaluate_gold.py scores the older heuristic and lexicon detectors.  This script scores what the pipeline
actually outputs.  It needs the *_bias_report.csv files that main.py wrote next to your PDFs
(forensic_dataset/*_bias_report.csv), and matches gold sentences to them by normalised text.

    python evaluate_pipeline.py
    python evaluate_pipeline.py --reports forensic_dataset --gold gold_sheet.csv
"""
import argparse
import glob
import math
import os
import re

import pandas as pd


def norm(t):
    t = str(t).replace("\\r\\n", " ").replace("\\n", " ")
    return re.sub(r"\s+", " ", t).strip().lower()


def auc(scores, labels):
    """P(score of a random positive > score of a random negative); ties count 1/2. Rank-sum formulation."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    pos = [r for r, y in zip(ranks, labels) if y == 1]
    n1, n0 = len(pos), len(labels) - len(pos)
    return (sum(pos) - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def prf(flag, labels):
    tp = sum(1 for f, y in zip(flag, labels) if f and y == 1)
    fp = sum(1 for f, y in zip(flag, labels) if f and y == 0)
    fn = sum(1 for f, y in zip(flag, labels) if not f and y == 1)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, tp + fp


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="forensic_dataset")
    ap.add_argument("--gold", default="gold_sheet.csv")
    a = ap.parse_args()

    gold = pd.read_csv(a.gold, dtype=str, keep_default_na=False)
    gold = gold[gold["Human_Label"].isin(["0", "1"])].copy()
    gold["y"] = gold["Human_Label"].astype(int)
    gold["key"] = gold["Sentence_Text"].map(norm)

    files = glob.glob(os.path.join(a.reports, "*_bias_report.csv"))
    if not files:
        print(f"No *_bias_report.csv files in {a.reports}. Run main.py on the PDFs first.")
        return
    rep = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rep["key"] = rep["Sentence"].map(norm)
    col = "Combined_Risk" if "Combined_Risk" in rep.columns else "Bias_Risk_Score"
    rep = rep.groupby("key", as_index=False).agg({col: "max", "Final_Label": "first"})

    m = gold.merge(rep, on="key", how="left")
    # fallback for sentences segmented differently in the gold sheet and the pipeline: containment match
    pool = list(zip(rep["key"], rep[col], rep["Final_Label"]))
    for idx in m.index[m[col].isna()]:
        k = m.at[idx, "key"]
        if len(k) < 30:
            continue
        cand = [(sc, fl) for rk, sc, fl in pool if len(rk) >= 30 and (k in rk or rk in k)]
        if cand:
            best = max(cand, key=lambda c: c[0])
            m.at[idx, col], m.at[idx, "Final_Label"] = best
    found = m[col].notna()
    print(f"{len(gold)} gold sentences, {int(found.sum())} found in the pipeline reports "
          f"({int((~found).sum())} not found: run main.py on their documents or check the text).")
    m = m[found]
    y, s = m["y"].tolist(), m[col].astype(float).tolist()
    pos = sum(y)
    print(f"{pos} positives out of {len(y)} (base rate {pos / len(y):.3f}); score column: {col}\n")
    if pos == 0 or pos == len(y):
        print("Need both labels present to evaluate.")
        return

    print(f"ROC-AUC of {col}: {auc(s, y):.3f}   (0.5 = random ranking, 1.0 = perfect)\n")
    order = sorted(range(len(s)), key=lambda i: s[i], reverse=True)
    print("precision at top-k (how many of the k highest-scored sentences are real positives):")
    for k in (10, 20, 30, 50):
        if k <= len(y):
            hit = sum(y[i] for i in order[:k])
            lo, hi = wilson(hit, k)
            print(f"  top {k:>3}: {hit}/{k} = {hit / k:.2f}   (95% CI {lo:.2f}-{hi:.2f});  chance = {pos / len(y):.2f}")

    print(f"\n{'detector':<34}{'flagged':>8}{'precision':>11}{'recall':>8}{'F1':>7}")
    base = prf([True] * len(y), y)
    print(f"{'flag everything (baseline)':<34}{base[4]:>8}{base[0]:>11.2f}{base[1]:>8.2f}{base[2]:>7.2f}")
    for t in (0.2, 0.25, 0.3):
        p, r, f, tp, fl = prf([v >= t for v in s], y)
        print(f"{col + ' >= ' + str(t):<34}{fl:>8}{p:>11.2f}{r:>8.2f}{f:>7.2f}")
    flag = m["Final_Label"].fillna("").str.contains("Biased|Overconfident").tolist()
    p, r, f, tp, fl = prf(flag, y)
    print(f"{'Final_Label = Biased/Overconfident':<34}{fl:>8}{p:>11.2f}{r:>8.2f}{f:>7.2f}")
    print("\nWith so few positives the intervals are wide: report these numbers with that caveat.")

    missed = m[(m["y"] == 1)].assign(score=lambda d: d[col].astype(float)).sort_values("score")
    print("\nGold positives and the score the pipeline gave them (lowest first = what it misses):")
    for _, r in missed.iterrows():
        print(f"  {r['score']:.3f}  {r['Sentence_Text'][:100].replace(chr(92) + 'r' + chr(92) + 'n', ' ')}")


if __name__ == "__main__":
    main()
