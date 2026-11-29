"""
compare_samples.py -- sanity check on synthetic forensic examiner reports.   (run: python compare_samples.py)

forensic_samples/ holds three pairs of short examiner reports (fingerprint, handwriting, ballistics).
In each pair the 'neutral' version reports method, limits and independent review; the 'biased' version
adds task-irrelevant context (criminal record, confession, victim sympathy), over-certain wording and no
independent check.  We run the full pipeline on both and compare the DAA outputs.

HONEST LIMIT: the biased files were written to contain the cues that our lexicon looks for, so this is a
SANITY CHECK that the tool reacts in the right direction, not independent evidence of accuracy.
That needs the hand-labelled gold sheet.
"""
import glob
import os

from main import run_pipeline


def summarise(path):
    df = run_pipeline(file_path=path, top_k=3, output_csv=None, verbose=False)
    if df.empty or "daa" not in df.attrs:
        return None
    d = df.attrs["daa"]
    scored = df[df["Sentence_Type"].isin({"Claim or Conclusion", "Legal Argument"})]
    mean_combined = float(scored["Combined_Risk"].mean()) if len(scored) else 0.0
    return {"sentences": d["n_sentences"], "contextual": d["blinding"]["contextual"],
            "blinding_set": len(d["blinding"]["sentences"]),
            "mean_combined_risk": round(mean_combined, 3),
            "bias_types": len(d["bias_types_detected"]),
            "mitigations": len(d["mitigations"])}


if __name__ == "__main__":
    folder = os.path.join(os.path.dirname(__file__), "forensic_samples")
    names = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(os.path.join(folder, "*_*.txt"))})
    header = f"{'report':<13}{'version':<9}{'sent':>5}{'context':>9}{'blind set':>10}{'mean risk':>10}{'bias types':>11}"
    print(header + "\n" + "-" * len(header))
    for name in names:
        for version in ("neutral", "biased"):
            r = summarise(os.path.join(folder, f"{name}_{version}.txt"))
            if r:
                print(f"{name:<13}{version:<9}{r['sentences']:>5}{r['contextual']:>9}{r['blinding_set']:>10}"
                      f"{r['mean_combined_risk']:>10}{r['bias_types']:>11}")
