"""
scaling_study.py -- empirical complexity across real judgments.   (run: python benchmarks/scaling_study.py)

Runs main.run_pipeline on every PDF/DOCX/TXT in forensic_dataset/ (or a folder you pass), records the
number of sentences n and the time of every DAA stage plus the whole pipeline, then writes
benchmarks/results/scaling.csv and scaling.png.

Expected shape: the NLI/model stages dominate and grow roughly linearly with the number of claims;
the DAA stages together stay in the millisecond range. Put the table + plot in the complexity chapter.
"""
import csv
import glob
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def collect(folder):
    files = []
    for ext in ("pdf", "PDF", "docx", "txt"):
        files += glob.glob(os.path.join(folder, f"*.{ext}"))
    return sorted(set(files))


def run_all(folder, run_pipeline):
    rows = []
    for path in collect(folder):
        t0 = time.perf_counter()
        df = run_pipeline(file_path=path, top_k=3, output_csv=None, verbose=False)
        total = time.perf_counter() - t0
        if df.empty or "daa" not in df.attrs:
            print("skipped (no sentences):", path)
            continue
        d = df.attrs["daa"]
        stage_ms = sum(d["timings_ms"].values())
        rows.append({"file": os.path.basename(path), "sentences": d["n_sentences"], "claims": d["n_claims"],
                     "pipeline_s": round(total, 2), "daa_total_ms": round(stage_ms, 2),
                     **{k: v for k, v in d["timings_ms"].items()}})
        print(f"{rows[-1]['file'][:45]:45s} n={rows[-1]['sentences']:5d}  pipeline={total:7.1f}s  DAA={stage_ms:8.2f}ms")
    return sorted(rows, key=lambda r: r["sentences"])


def save(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("file", "sentences", "claims"), k))
    with open(os.path.join(out_dir, "scaling.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: CSV saved, plot skipped")
        return
    n = [r["sentences"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(n, [r["pipeline_s"] for r in rows], "o-", label="whole pipeline (models dominate)")
    ax[0].set_xlabel("sentences n"); ax[0].set_ylabel("seconds"); ax[0].legend(); ax[0].set_title("Pipeline time")
    for k in sorted({k for r in rows for k in r if k.endswith("_ms") and k != "daa_total_ms"}):
        ax[1].plot(n, [r.get(k, 0) for r in rows], "o-", label=k.replace("_ms", ""))
    ax[1].set_xlabel("sentences n"); ax[1].set_ylabel("milliseconds"); ax[1].legend(fontsize=7)
    ax[1].set_title("DAA stages (hand-written algorithms)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scaling.png"), dpi=150)
    print("saved", os.path.join(out_dir, "scaling.csv"), "and scaling.png")


if __name__ == "__main__":
    from main import run_pipeline
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "forensic_dataset")
    rows = run_all(folder, run_pipeline)
    if len(rows) < 3:
        print("Only", len(rows), "documents found: add more files to get a meaningful scaling curve.")
    if rows:
        save(rows, os.path.join(ROOT, "benchmarks", "results"))
