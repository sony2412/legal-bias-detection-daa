"""
run_reports.py -- run the pipeline once on every document that appears in gold_sheet.csv and save
<document>_bias_report.csv next to it, so evaluate_pipeline.py can score the real detector.

    python run_reports.py                    (smallest documents first; identical documents run once)
    python run_reports.py --positives-only   (only documents that contain at least one gold label 1)
    python run_reports.py --max-n 600        (skip very long judgments)
    python run_reports.py --order name       (alphabetical instead of smallest-first)
    python run_reports.py --no-dedupe        (run identical documents separately)

Safe to stop with Ctrl+C: finished documents are kept, and a second run skips them.

Identical judgments (same text saved under different file names) are detected by comparing their
extracted sentences. The pipeline runs on one copy and its report is copied for the others.
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import time

import pandas as pd


def find_pdf(folder, name):
    exact = os.path.join(folder, name)
    if os.path.exists(exact):
        return exact
    plain = re.sub(r"\s*\(\d+\)", "", name)              # 'xxx (1).PDF' -> 'xxx.PDF'
    for cand in (os.path.join(folder, plain),):
        if os.path.exists(cand):
            return cand
    hits = glob.glob(os.path.join(folder, plain.rsplit(".", 1)[0] + "*"))
    return next((h for h in hits if not h.endswith("_bias_report.csv")), None)


def report_path(pdf_path):
    return os.path.splitext(pdf_path)[0] + "_bias_report.csv"


def text_digest(sentences):
    """Same sentences (ignoring spacing and case) -> same digest."""
    norm = "\n".join(re.sub(r"\s+", " ", s).strip().lower() for s in sentences)
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="forensic_dataset")
    ap.add_argument("--gold", default="gold_sheet.csv")
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--order", choices=["size", "name"], default="size")
    ap.add_argument("--positives-only", action="store_true")
    ap.add_argument("--no-dedupe", action="store_true")
    a = ap.parse_args()

    gold = pd.read_csv(a.gold, dtype=str, keep_default_na=False)
    gold["Doc"] = gold["Document"].map(lambda d: re.sub(r"\s*\(\d+\)", "", d))
    docs = sorted(set(gold["Doc"]))
    if a.positives_only:
        docs = sorted(set(gold.loc[gold["Human_Label"].str.strip() == "1", "Doc"]))
    print(f"{len(docs)} distinct documents to cover.")

    paths = []
    for name in docs:
        p = find_pdf(a.folder, name)
        if p is None:
            print(f"NOT FOUND in {a.folder}: {name}")
        elif p not in paths:
            paths.append(p)
    if a.order == "size":
        paths.sort(key=os.path.getsize)

    from pdf_parser import extract_sentences
    print("Reading documents (to spot identical ones and long ones) ...")
    info = {}
    for p in paths:
        s = extract_sentences(p)
        info[p] = (len(s), text_digest(s))

    groups, seen = [], {}                                   # groups of identical documents
    for p in paths:
        key = info[p][1] if not a.no_dedupe else p
        if key in seen:
            groups[seen[key]].append(p)
        else:
            seen[key] = len(groups)
            groups.append([p])

    run_pipeline = None
    t_all = time.perf_counter()
    for gi, members in enumerate(groups, 1):
        label = f"[{gi}/{len(groups)}]"
        have = next((m for m in members if os.path.exists(report_path(m))), None)
        if have is None:
            first = members[0]
            n = info[first][0]
            if a.max_n and n > a.max_n:
                print(f"{label} skipped ({n} sentences > --max-n {a.max_n}): {os.path.basename(first)}")
                continue
            if run_pipeline is None:
                from main import run_pipeline
            print(f"{label} running ({n} sentences): {os.path.basename(first)}", flush=True)
            t0 = time.perf_counter()
            run_pipeline(file_path=first, top_k=3, output_csv=report_path(first), verbose=False)
            print(f"{label} done in {time.perf_counter() - t0:6.0f}s", flush=True)
            have = first
        else:
            print(f"{label} already done: {os.path.basename(have)}")
        for m in members:                                   # identical documents share the report
            if m != have and not os.path.exists(report_path(m)):
                shutil.copyfile(report_path(have), report_path(m))
                print(f"        copied report to identical document: {os.path.basename(m)}")
    print(f"finished in {(time.perf_counter() - t_all) / 60:.1f} minutes. Now run: python evaluate_pipeline.py")


if __name__ == "__main__":
    main()
