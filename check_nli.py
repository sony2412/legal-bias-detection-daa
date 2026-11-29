"""
check_nli.py — is the NLI step working?  Run:   python check_nli.py

Your last run had 936 claim-evidence pairs and ALL were 'neutral'. This feeds the NLI model three
obvious sentence pairs. Expected: supported / contradicted / neutral.
"""
from nli_verifier import get_nli_verifier

nli = get_nli_verifier()
print("Model:", nli.model_name)
print("Raw label names from the model config:", nli.model.config.id2label)
print()

tests = [
    ("A man is playing a guitar on stage.", "A man is playing a musical instrument.", "supported"),
    ("The accused was arrested on 5 May 2019.", "The accused was never arrested.", "contradicted"),
    ("The court adjourned the matter to Monday.", "The weather in Delhi is very hot.", "neutral"),
]
ok = 0
for premise, claim, expected in tests:
    d = nli.verify(claim, [{"text": premise, "similarity_score": 1.0, "index": 0}])["details"][0]
    flag = "OK " if d["nli_label"] == expected else "BAD"
    ok += d["nli_label"] == expected
    scores = {k: round(v, 2) for k, v in d.get("all_scores", {}).items()}
    print(f"[{flag}] expected={expected:<12} got={d['nli_label']:<12} raw={d['nli_raw_label']:<14} scores={scores}")
    if d.get("error"):
        print("      ERROR:", d["error"])
print(f"\n{ok}/3 correct")
