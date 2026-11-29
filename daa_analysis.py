"""
daa_analysis.py — Connects the hand-written DAA toolkit to the NLI pipeline.

main.run_pipeline() calls analyze_with_daa() after the NLI stage. It takes the
sentences, one result row per sentence, and the claim->evidence links found by
the NLI verifier, and returns a report with one section per DAA technique.
"""
import re
import statistics
import time

from daa.searching import AhoCorasick, scan_document
from daa.sorting import merge_sort, top_k
from daa.divide_conquer import max_risk_window
from daa.dp import knapsack_01, lcs_similarity
from daa.greedy import fractional_knapsack, greedy_set_cover
from daa.graph import DirectedGraph
from daa.flow import capacitated_matching
from daa.mincut import minimum_blinding_set        # NEW: max-flow / min-cut
from daa.dag_dp import reasoning_depth             # NEW: SCC + topological order + DP on a DAG

# ── Lexicons: reuse the ones from dataset_prep.py, with a small fallback ──────
_FALLBACK_LEXICONS = {
    "evidence":    {"witness", "document", "recovery", "fsl", "report", "testimony", "exhibit", "evidence", "expert"},
    "reasoning":   {"no material", "not proved", "in absence of", "proved beyond", "reasonable doubt", "corroboration", "established"},
    "contradiction": {"however", "although", "discrepancy", "inconsistency", "contrary", "omission"},
    "certainty":   {"clearly", "undoubtedly", "certainly", "conclusively", "irrefutable", "established", "must"},
    "subjective":  {"shocking", "heinous", "brutal", "appalling", "gruesome", "unbelievable", "suspicious"},
}


def default_lexicons():
    try:
        import dataset_prep as dp
        return {
            "evidence": set(dp.EVIDENCE_TERMS), "reasoning": set(dp.REASONING_MARKERS),
            "prosecution": set(dp.PROSECUTION_TERMS), "defence": set(dp.DEFENCE_TERMS),
            "contradiction": set(dp.CONTRADICTION_TERMS), "certainty": set(dp.CERTAINTY_TERMS),
            "subjective": set(dp.SUBJECTIVES),
        }
    except Exception:
        return _FALLBACK_LEXICONS


# Task-irrelevant "contextual information" that the cognitive-bias literature (e.g. Dror) says can sway an
# examiner: prior record, confessions / police theory, victim sympathy, emotive wording. Multi-letter,
# specific phrases only, so the substring matcher does not fire inside ordinary words.
CONTEXT_TERMS = {
    "criminal record", "criminal antecedents", "criminal background", "previously involved", "previous involvement",
    "history sheet", "history-sheet", "habitual offender", "bad character", "prior conviction", "previously convicted",
    "disclosure statement", "confessed", "confession", "absconded", "absconding", "known to the police",
    "notorious", "dreaded", "gruesome", "heinous", "brutal", "tender age", "helpless", "poor family", "sole bread",
}

_MATCHER_CACHE = {}


def _get_matcher(lexicons=None):
    """Build the Aho-Corasick automaton once and reuse it (the lexicon never changes between documents)."""
    key = "custom" if lexicons else "default"
    if key == "custom" or key not in _MATCHER_CACHE:
        lex = dict(lexicons or default_lexicons())
        lex["context"] = set(lex.get("context", set())) | CONTEXT_TERMS
        term_to_cats = {}
        for cat, terms in lex.items():
            for term in terms:
                term_to_cats.setdefault(term.lower(), []).append(cat)
        built = (AhoCorasick(term_to_cats.keys()), term_to_cats)
        if key == "default":
            _MATCHER_CACHE[key] = built
        return built
    return _MATCHER_CACHE[key]


# ── Mitigation catalogue used by the greedy set-cover step ────────────────────
MITIGATIONS = {
    "Cite independent evidence for every conclusion": {"Unsupported Conclusion", "Evidence Reuse", "Echo Support"},
    "Edit the passage for neutral language":          {"Subjective Framing"},
    "Independent blind re-review":                    {"Unsupported Conclusion", "Contradicted Claim", "Circular Reasoning", "Subjective Framing", "Contextual Influence"},
    "Sequential unmasking: withhold the blinding-set sentences until conclusions are drafted": {"Contextual Influence"},
    "Address contradicting evidence explicitly":      {"Contradicted Claim"},
    "Restructure the argument to remove circular support": {"Circular Reasoning"},
}

LEXICON_WEIGHT = 0.3        # tunable: share of the combined score from lexicon signals
RISKY_THRESHOLD = 0.25      # sentences at/above this are candidates for the review plan
MIN_WORDS = 6               # ignore fragments (headings, page numbers) in the review plan


DENIAL_DISCOUNT = 0.5       # risk multiplier for witness denials (tunable)

# Cross-examination denials ("It is wrong to suggest that ...") are NOT contradictions by the judge:
# an NLI model reads the negation as a contradiction, so these are discounted.
_DENIAL = re.compile(r"\b(wrong|incorrect|false)\s+to\s+suggest\b|\bsuggestion\b.*\b(denied|incorrect|wrong)\b"
                     r"|\bit is denied\b|\bi deny\b", re.I)
_ADDRESS = re.compile(r"\b(permanent address|address\s*:)", re.I)
_PARTY_MARKERS = [re.compile(p, re.I) for p in (r"\baged about\b", r"\b[sdw]/o\b", r"\br/(o|at)\b")]


def is_fragment(sentence):
    """Headings, page numbers, 'Counsel for both accused.' — too short to be an argument."""
    return len(sentence.split()) < MIN_WORDS


def is_metadata(sentence):
    """Party-detail blocks, addresses and ALL-CAPS headers (found by explicit markers, not digit counts)."""
    words = sentence.split()
    if len(words) < 4:
        return False
    if _ADDRESS.search(sentence):
        return True
    if sum(bool(m.search(sentence)) for m in _PARTY_MARKERS) >= 2:
        return True
    letters = [c for c in sentence if c.isalpha()]
    return len(words) >= 6 and bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.8


def is_denial(sentence):
    return bool(_DENIAL.search(sentence))


def window_baseline(risk):
    """Mean + 1 standard deviation. With a plain mean, a long document gives one giant window
    (every mildly risky sentence adds a little); this keeps only genuinely concentrated passages."""
    if not risk:
        return 0.0
    return sum(risk) / len(risk) + statistics.pstdev(risk)


def _lexicon_signal(hits):
    """0..1 signal from word-level cues (certainty + emotive wording, softened by reasoning cues)."""
    s = 0.25 * hits.get("certainty", 0) + 0.5 * hits.get("subjective", 0)
    if hits.get("reasoning", 0) > 0:
        s *= 0.5
    return min(1.0, s)


def analyze_reasoning(n, support, claims, contextual, conclusions, influence=None):
    """
    NEW. Two graph algorithms on the claim-evidence graph.

    support      : list of (evidence_idx, claim_idx, confidence)  -- "evidence supports claim" (used for depth)
    influence    : list of (evidence_idx, claim_idx) -- every retrieved evidence sentence a reader of the claim
                   would also read, whatever the NLI label (used for the blinding set). Defaults to support.
    claims       : set of claim indices that are real arguments (no fragments / denials)
    contextual   : set of sentence indices that carry biasing context (emotive / over-certain wording)
    conclusions  : set of sentence indices that are conclusions (never hidden)

    A. Minimum blinding set (max-flow / min-cut): fewest sentences to hide so that no contextual
       sentence can influence any conclusion through the support graph.
    B. Reasoning depth (SCC condensation + topological order + DP): depth of each claim's chain of
       support; depth 0 = no supporting evidence at all.
    """
    sup_edges = [(u, v) for u, v, _ in support]
    prob = {(u, v): c for u, v, c in support}
    edges = list(influence) if influence is not None else sup_edges

    conclusions = set(conclusions) - set(contextual)         # a sentence cannot be both
    touched = {x for e in edges for x in e}
    nodes = sorted(touched | set(contextual) | set(conclusions))
    cost, blind = minimum_blinding_set(nodes, edges, contextual, conclusions)

    r = reasoning_depth(n, sup_edges, prob)
    depth = r["depth"]
    circ = {x for c in r["circular_clusters"] for x in c}
    unsupported = sorted(c for c in claims if depth[c] == 0 and c not in circ)
    dist = {}
    for c in claims:
        dist[depth[c]] = dist.get(depth[c], 0) + 1
    return {
        "blinding": {"influence_edges": len(edges), "contextual": len(contextual), "conclusions": len(conclusions),
                     "cost": cost, "sentences": sorted(blind)},
        "reasoning": {"longest_chain": r["longest_chain"],
                      "longest_chain_length": max(0, len(r["longest_chain"]) - 1),
                      "depth_distribution": dict(sorted(dist.items())),
                      "unsupported_claims": unsupported,
                      "circular_clusters": r["circular_clusters"]},
    }


def analyze_with_daa(sentences, rows, claim_links, budget_words=300, evidence_capacity=2, top_n=5, lexicons=None,
                     min_confidence=0.55):
    """
    sentences   : list[str]
    rows        : list[dict], one per sentence (same order). Needs 'Bias_Risk_Score'
                  and 'NLI_Verdict'. This function ADDS 'Combined_Risk' and 'Lexicon_Hits'.
    claim_links : {claim_idx: [(evidence_idx, 'supported'|'contradicted'|'neutral', confidence), ...]}
    min_confidence : links below this NLI confidence are ignored (same 0.55 the verifier uses for verdicts)
    """
    t = {}                                   # per-stage timings (ms) for the report
    n = len(sentences)

    def tick(name, start):
        t[name] = round((time.perf_counter() - start) * 1000, 2)

    # 1. SEARCHING: one Aho-Corasick pass + binary search -> per-sentence lexicon counts
    matcher, term_to_cats = _get_matcher(lexicons)      # built once, cached (not timed)
    s0 = time.perf_counter()
    hits = scan_document(sentences, matcher, term_to_cats)
    tick("searching_ms", s0)

    # combined score = (1-w) * NLI risk + w * lexicon signal
    noise = [is_fragment(s) or is_metadata(s) for s in sentences]    # ignored completely
    denial = [(not noise[i]) and is_denial(s) for i, s in enumerate(sentences)]
    risk = []
    for i in range(n):
        base = float(rows[i].get("Bias_Risk_Score", 0.0))
        combined = (1 - LEXICON_WEIGHT) * base + LEXICON_WEIGHT * _lexicon_signal(hits[i])
        if noise[i]:
            combined = 0.0
        elif denial[i]:
            combined *= DENIAL_DISCOUNT
        rows[i]["DAA_Note"] = ("ignored: fragment / party details" if noise[i]
                               else "witness denial of a suggestion (discounted)" if denial[i] else "-")
        rows[i]["Combined_Risk"] = round(combined, 3)
        rows[i]["Lexicon_Hits"] = ", ".join(f"{k}:{v}" for k, v in sorted(hits[i].items())) or "-"
        risk.append(combined)

    # 2. SORTING: merge sort for the full ranking, heap for the top-n
    s0 = time.perf_counter()
    ranking = merge_sort(list(range(n)), key=lambda i: risk[i], reverse=True)
    best = top_k(range(n), top_n, key=lambda i: risk[i])
    tick("sorting_ms", s0)

    # 3. DIVIDE & CONQUER: most concentrated risky passage
    s0 = time.perf_counter()
    baseline = window_baseline(risk)
    score, a, b = max_risk_window([r - baseline for r in risk])
    tick("divide_conquer_ms", s0)

    # 4. GRAPH: claim-evidence graph (edge evidence -> claim when NLI says "supported")
    s0 = time.perf_counter()
    g = DirectedGraph()
    for i in range(n):
        g.add_node(i)
    contradictions = []
    label_counts = {"supported": 0, "contradicted": 0, "neutral": 0}
    low_conf = 0
    strong_links = {}                                   # only links the NLI model is confident about
    for claim, links in claim_links.items():
        if noise[claim] or denial[claim]:                # not a real argument -> no graph edges
            continue
        low_conf += sum(1 for l in links if l[2] < min_confidence)
        strong_links[claim] = [l for l in links if l[2] >= min_confidence and not noise[l[0]]]
    for claim, links in strong_links.items():
        for ev, label, _conf in links:
            label_counts[label] = label_counts.get(label, 0) + 1
            if label == "supported":
                g.add_edge(ev, claim)
            elif label == "contradicted":
                contradictions.append((ev, claim))
    cycle = g.find_cycle()
    clusters = [c for c in g.strongly_connected_components() if len(c) > 1]
    _order, unordered = g.topological_sort()
    forward_refs = sum(1 for u in g.adj for v in g.adj[u] if u > v)   # evidence appears AFTER the claim

    # BFS: how far does the riskiest evidence sentence "infect" later conclusions?
    sources = [i for i in ranking if g.adj[i]]
    propagation = {}
    if sources:
        src = sources[0]
        propagation = {"source": src, "reach": {k: d for k, d in g.bfs(src).items() if k != src}}
    tick("graph_ms", s0)

    # 5. NETWORK FLOW: can every claim get its OWN evidence if one sentence serves <= capacity claims?
    s0 = time.perf_counter()
    edges = [(c, ev) for c, links in strong_links.items() for ev, label, _ in links if label == "supported"]
    matching, contested, _flow = capacitated_matching(edges, right_capacity=evidence_capacity)
    tick("flow_ms", s0)

    # 5b. MIN-CUT + DAG-DP (NEW): blinding set and reasoning depth on the support graph
    s0 = time.perf_counter()
    real_claims = {c for c in claim_links if not noise[c] and not denial[c]}
    contextual = {i for i in range(n)
                  if not noise[i] and (hits[i].get("context", 0) > 0 or hits[i].get("subjective", 0) > 0
                                       or _lexicon_signal(hits[i]) >= 0.5)}
    conclusions = {i for i in real_claims if rows[i].get("Sentence_Type") == "Claim or Conclusion"} or set(real_claims)
    support = [(ev, c, conf) for c, links in strong_links.items()
               for ev, label, conf in links if label == "supported"]
    influence = sorted({(ev, c) for c in real_claims for ev, _lab, _conf in claim_links[c] if not noise[ev]})
    extra = analyze_reasoning(n, support, real_claims, contextual, conclusions, influence)
    tick("mincut_dagdp_ms", s0)

    # 6. DYNAMIC PROGRAMMING: knapsack review plan + LCS echo check
    s0 = time.perf_counter()
    cand = [i for i in top_k(range(n), 200, key=lambda i: risk[i])
            if risk[i] >= RISKY_THRESHOLD and len(sentences[i].split()) >= MIN_WORDS]
    weights = [max(1, len(sentences[i].split())) for i in cand]
    dp_value, chosen_pos = knapsack_01([risk[i] for i in cand], weights, budget_words)
    plan = [cand[p] for p in chosen_pos]
    ub, _ = fractional_knapsack([risk[i] for i in cand], weights, budget_words) if cand else (0.0, {})
    echo = sorted({c for c, ev in edges if lcs_similarity(sentences[c], sentences[ev]) >= 0.8})
    tick("dynamic_programming_ms", s0)

    # 7. GREEDY: fewest mitigations that cover every detected bias type
    s0 = time.perf_counter()
    types = set()
    for i, r in enumerate(rows):
        if noise[i] or denial[i]:
            continue
        if i in claim_links and r.get("NLI_Verdict") == "Neutral/Unsupported" and r.get("Bias_Risk_Score", 0) >= 0.4:
            types.add("Unsupported Conclusion")
        if r.get("NLI_Verdict") == "Contradicted":
            types.add("Contradicted Claim")
        if hits[i].get("subjective"):
            types.add("Subjective Framing")
    if clusters:
        types.add("Circular Reasoning")
    if contested:
        types.add("Evidence Reuse")
    if echo:
        types.add("Echo Support")
    if extra["blinding"]["sentences"]:
        types.add("Contextual Influence")
    mitigations, uncovered = greedy_set_cover(types, MITIGATIONS)
    tick("greedy_ms", s0)

    return {
        "n_sentences": n,
        "n_claims": len(claim_links),
        "top_risky": [{"index": i, "risk": round(risk[i], 3), "sentence": sentences[i]} for i in best],
        "riskiest_passage": {"start": a, "end": b, "score": round(score, 3), "sentences": sentences[a:b][:5]},
        "review_plan": {"budget_words": budget_words, "selected": plan,
                        "selected_text": [sentences[i] for i in plan],
                        "words_used": sum(len(sentences[i].split()) for i in plan),
                        "dp_value": round(dp_value, 3), "fractional_upper_bound": round(ub, 3)},
        "ignored": {"fragments_or_party_details": sum(noise), "witness_denials": sum(denial)},
        "nli_link_counts": {**label_counts, f"ignored_below_{min_confidence}": low_conf},
        "graph": {"nodes": n, "support_edges": g.num_edges, "contradiction_edges": len(contradictions),
                  "cycle_example": cycle, "circular_clusters": clusters, "unorderable_nodes": len(unordered),
                  "forward_references": forward_refs, "weak_components": len(g.weak_components()),
                  "propagation": propagation},
        "flow": {"claims_with_support": len({c for c, _ in edges}), "matched": len(matching),
                 "contested_claims": contested, "evidence_capacity": evidence_capacity},
        "sentences": list(sentences),
        "influence_edges": influence[:2000],                    # (evidence, claim) pairs, for the UI graph
        "blinding": extra["blinding"],
        "reasoning": extra["reasoning"],
        "echo_support": echo,
        "bias_types_detected": sorted(types),
        "mitigations": mitigations,
        "uncovered_types": sorted(uncovered),
        "timings_ms": t,
    }


def format_report(rep):
    """Plain-text version of the report for the command line."""
    g, f, p = rep["graph"], rep["flow"], rep["review_plan"]
    lines = ["", "=" * 70, "  DAA INSIGHTS", "=" * 70,
             f"  Sentences: {rep['n_sentences']}   Claims: {rep['n_claims']}   "
             f"(ignored: {rep['ignored']['fragments_or_party_details']} fragments/party details, "
             f"{rep['ignored']['witness_denials']} witness denials discounted)",
             f"  Riskiest passage (D&C max-window): sentences {rep['riskiest_passage']['start']}–{rep['riskiest_passage']['end']}"
             f" (excess risk {rep['riskiest_passage']['score']})",
             "  NLI links (claim, evidence): " + ", ".join(f"{k}={v}" for k, v in rep["nli_link_counts"].items()),
             f"  Claim-evidence graph: {g['support_edges']} support edges, {g['contradiction_edges']} contradictions, "
             f"{len(g['circular_clusters'])} circular clusters, {g['forward_references']} forward references",
             f"  Evidence contention (max-flow): {f['matched']}/{f['claims_with_support']} claims got their own evidence "
             f"(capacity {f['evidence_capacity']}/sentence); {len(f['contested_claims'])} contested",
             f"  Review plan (0/1 knapsack, {p['budget_words']} words): {len(p['selected'])} sentences, "
             f"value {p['dp_value']} (fractional upper bound {p['fractional_upper_bound']})",
             f"  Blinding set (min-cut): hide {len(rep['blinding']['sentences'])} sentences to cut every path from "
             f"{rep['blinding']['contextual']} contextual sentences to {rep['blinding']['conclusions']} conclusions "
             f"({rep['blinding']['influence_edges']} influence links)",
             f"  Reasoning depth (DP on DAG): longest chain {rep['reasoning']['longest_chain_length']} steps; "
             f"{len(rep['reasoning']['unsupported_claims'])} claims have no supporting evidence; "
             f"depth distribution {rep['reasoning']['depth_distribution']}",
             f"  Bias types detected: {', '.join(rep['bias_types_detected']) or 'none'}",
             "  Suggested mitigations (greedy set cover):"]
    lines += [f"    {i}. {m}" for i, m in enumerate(rep["mitigations"], 1)] or ["    none needed"]
    lines.append("  Stage timings (ms): " + ", ".join(f"{k.replace('_ms', '')}={v}" for k, v in rep["timings_ms"].items()))
    lines.append("=" * 70)
    return "\n".join(lines)
