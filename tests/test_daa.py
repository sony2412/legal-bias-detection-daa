"""Run with:  python -m pytest -q   (from the project root)"""
import itertools
import os
import random
import sys

import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from daa.searching import AhoCorasick, naive_search, scan_document
from daa.sorting import merge_sort, top_k
from daa.divide_conquer import max_risk_window, max_risk_window_bruteforce, max_risk_window_kadane
from daa.dp import knapsack_01, lcs_length, lcs_similarity, edit_distance
from daa.greedy import fractional_knapsack, greedy_set_cover, mmr_select
from daa.graph import DirectedGraph
from daa.flow import FlowNetwork, capacitated_matching, SOURCE, SINK

rng = random.Random(42)


# ───────────────────────────── searching ─────────────────────────────
def test_aho_corasick_matches_naive_on_random_text():
    for _ in range(50):
        text = "".join(rng.choice("abc ") for _ in range(200))
        pats = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 4))) for _ in range(6)]
        for ww in (False, True):
            assert sorted(AhoCorasick(pats).search(text, ww)) == sorted(naive_search(text, pats, ww))


def test_aho_corasick_overlapping_patterns_and_whole_word():
    ac = AhoCorasick(["he", "she", "his", "hers"])
    found = {p for _s, _e, p in ac.search("ushers", whole_word=False)}
    assert found == {"she", "he", "hers"}
    assert AhoCorasick(["must"]).search("mustard", whole_word=True) == []
    assert len(AhoCorasick(["no material"]).search("There is No Material here")) == 1


def test_scan_document_maps_hits_to_the_right_sentence():
    sents = ["It was clearly proved.", "Nothing here.", "A heinous and brutal act."]
    t2c = {"clearly": ["certainty"], "heinous": ["subjective"], "brutal": ["subjective"]}
    counts = scan_document(sents, AhoCorasick(t2c.keys()), t2c)
    assert counts[0] == {"certainty": 1} and counts[1] == {} and counts[2] == {"subjective": 2}


# ─────────────────────────────── sorting ─────────────────────────────
def test_merge_sort_matches_sorted_and_is_stable():
    for n in (0, 1, 2, 10, 257):
        data = [rng.randint(0, 20) for _ in range(n)]
        assert merge_sort(data) == sorted(data)
        assert merge_sort(data, reverse=True) == sorted(data, reverse=True)
    pairs = [(1, "a"), (0, "b"), (1, "c"), (0, "d")]
    assert merge_sort(pairs, key=lambda p: p[0]) == sorted(pairs, key=lambda p: p[0])


def test_top_k():
    data = [rng.random() for _ in range(500)]
    assert top_k(data, 7) == sorted(data, reverse=True)[:7]
    assert top_k([1, 2], 5) == [2, 1]


# ──────────────────────── divide and conquer ─────────────────────────
def test_max_window_matches_bruteforce_and_kadane():
    for _ in range(200):
        s = [rng.uniform(-1, 1) for _ in range(rng.randint(1, 40))]
        dc, bf, kd = max_risk_window(s), max_risk_window_bruteforce(s), max_risk_window_kadane(s)
        assert abs(dc[0] - bf[0]) < 1e-9 and abs(kd[0] - bf[0]) < 1e-9
        assert abs(sum(s[dc[1]:dc[2]]) - dc[0]) < 1e-9       # reported window really has that sum


def test_max_window_known_case():
    assert max_risk_window([-1, 2, 3, -5, 4]) == (5, 1, 3)
    assert max_risk_window([]) == (0.0, 0, 0)


# ─────────────────────────────── DP ──────────────────────────────────
def test_knapsack_matches_bruteforce():
    for _ in range(100):
        n = rng.randint(1, 8)
        vals = [round(rng.uniform(0, 1), 2) for _ in range(n)]
        wts = [rng.randint(1, 6) for _ in range(n)]
        cap = rng.randint(1, 15)
        best = max(sum(vals[i] for i in c) for r in range(n + 1) for c in itertools.combinations(range(n), r)
                   if sum(wts[i] for i in c) <= cap)
        got, chosen = knapsack_01(vals, wts, cap)
        assert abs(got - best) < 1e-9
        assert sum(wts[i] for i in chosen) <= cap and abs(sum(vals[i] for i in chosen) - got) < 1e-9


def test_lcs_and_edit_distance():
    assert lcs_length(list("ABCBDAB"), list("BDCABA")) == 4
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a", "b"]) == 2
    assert lcs_similarity("The accused is guilty", "the ACCUSED is guilty") == 1.0
    assert lcs_similarity("abc def", "xyz uvw") == 0.0


# ───────────────────────────── greedy ────────────────────────────────
def test_fractional_knapsack_is_upper_bound_of_01():
    for _ in range(100):
        n = rng.randint(1, 8)
        vals = [rng.uniform(0, 1) for _ in range(n)]
        wts = [rng.randint(1, 6) for _ in range(n)]
        cap = rng.randint(1, 15)
        assert fractional_knapsack(vals, wts, cap)[0] + 1e-9 >= knapsack_01(vals, wts, cap)[0]


def test_greedy_set_cover():
    subsets = {"A": {1, 2, 3, 4}, "B": {1, 2}, "C": {3, 4}, "D": {5}}
    chosen, left = greedy_set_cover({1, 2, 3, 4, 5}, subsets)
    assert chosen == ["A", "D"] and not left
    assert greedy_set_cover({9}, subsets)[1] == {9}              # impossible to cover


def test_mmr_prefers_diverse_items():
    rel = [0.9, 0.89, 0.5]
    sim = lambda i, j: 1.0 if {i, j} == {0, 1} else 0.0           # 0 and 1 are near-duplicates
    assert mmr_select(rel, sim, 2, lam=0.5) == [0, 2]


# ─────────────────────────────── graph ───────────────────────────────
def build(edges):
    g = DirectedGraph()
    for u, v in edges:
        g.add_edge(u, v)
    return g


def test_bfs_dfs():
    g = build([(1, 2), (1, 3), (2, 4), (3, 4), (4, 5)])
    assert g.bfs(1) == {1: 0, 2: 1, 3: 1, 4: 2, 5: 3}
    assert g.dfs(1) == [1, 2, 4, 5, 3]


def test_cycle_detection_and_topological_sort():
    dag = build([(1, 2), (2, 3), (1, 3)])
    assert dag.find_cycle() is None
    order, left = dag.topological_sort()
    assert left == [] and order.index(1) < order.index(2) < order.index(3)
    cyc = build([(1, 2), (2, 3), (3, 1), (3, 4)])
    c = cyc.find_cycle()
    assert c[0] == c[-1] and all(c[i + 1] in cyc.adj[c[i]] for i in range(len(c) - 1))
    assert set(cyc.topological_sort()[1]) == {1, 2, 3, 4}
    assert build([(1, 1)]).find_cycle() == [1, 1]


def test_graph_algorithms_match_networkx_on_random_graphs():
    for _ in range(100):
        n = rng.randint(2, 12)
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 25))]
        g, ref = DirectedGraph(), nx.DiGraph()
        for i in range(n):
            g.add_node(i); ref.add_node(i)
        for u, v in edges:
            g.add_edge(u, v); ref.add_edge(u, v)
        assert sorted(sorted(c) for c in g.strongly_connected_components()) == \
               sorted(sorted(c) for c in nx.strongly_connected_components(ref))
        assert sorted(sorted(c) for c in g.weak_components()) == \
               sorted(sorted(c) for c in nx.weakly_connected_components(ref))
        assert (g.find_cycle() is None) == nx.is_directed_acyclic_graph(ref)
        assert g.bfs(0) == dict(nx.single_source_shortest_path_length(ref, 0))


# ─────────────────────────────── flow ────────────────────────────────
def test_max_flow_textbook_example():
    net = FlowNetwork()
    for u, v, c in [("s", "a", 10), ("s", "b", 10), ("a", "b", 2), ("a", "t", 4), ("a", "c", 8), ("b", "c", 9), ("c", "t", 10)]:
        net.add_edge(u, v, c)
    assert net.max_flow("s", "t", "bfs") == 14
    assert net.max_flow("s", "t", "dfs") == 14


def test_max_flow_matches_networkx_both_methods():
    for _ in range(60):
        n = rng.randint(3, 9)
        net, ref = FlowNetwork(), nx.DiGraph()
        seen = set()
        for _e in range(rng.randint(3, 25)):
            u, v = rng.randrange(n), rng.randrange(n)
            if u == v or (v, u) in seen or (u, v) in seen:
                continue
            seen.add((u, v)); c = rng.randint(1, 9)
            net.add_edge(u, v, c); ref.add_edge(u, v, capacity=c)
        if 0 not in ref or (n - 1) not in ref:
            continue
        want = nx.maximum_flow_value(ref, 0, n - 1)
        assert net.max_flow(0, n - 1, "bfs") == want
        assert net.max_flow(0, n - 1, "dfs") == want


def test_capacitated_matching():
    m, un, val = capacitated_matching([("c1", "e1"), ("c2", "e1"), ("c3", "e1"), ("c3", "e2")], right_capacity=1)
    assert val == 2 and len(m) == 2 and len(un) == 1
    m, un, val = capacitated_matching([("c1", "e1"), ("c2", "e1"), ("c3", "e1")], right_capacity=2)
    assert val == 2 and len(un) == 1
    m, un, val = capacitated_matching([("c1", "e1"), ("c2", "e1"), ("c3", "e1")], right_capacity=3)
    assert val == 3 and not un


# ───────────────────────── integration layer ─────────────────────────
def test_analyze_with_daa_end_to_end_on_fake_data():
    from daa_analysis import analyze_with_daa
    sents = ["The accused was clearly guilty of this heinous act.", "The FSL report was an exhibit.",
             "However there is no material to prove the charge.", "The witness testimony was recorded in court."]
    rows = [{"Bias_Risk_Score": s, "NLI_Verdict": v}
            for s, v in [(0.8, "Neutral/Unsupported"), (0, "N/A"), (0.9, "Contradicted"), (0, "N/A")]]
    links = {0: [(1, "supported", 0.9)], 2: [(3, "contradicted", 0.8)]}
    rep = analyze_with_daa(sents, rows, links, budget_words=40)
    assert rep["n_sentences"] == 4 and rep["graph"]["support_edges"] == 1
    assert "Contradicted Claim" in rep["bias_types_detected"] and rep["mitigations"]
    assert all("Combined_Risk" in r for r in rows)
    assert rep["review_plan"]["words_used"] <= 40


# ───────────────── edge cases found on real data ─────────────────
def test_flow_and_matching_with_no_edges():
    assert capacitated_matching([]) == ({}, [], 0)
    assert FlowNetwork().max_flow("a", "b") == 0
    net = FlowNetwork(); net.add_edge("a", "x", 1)
    assert net.max_flow("a", "b") == 0                      # sink not in network


def test_analyze_with_no_supported_links_and_empty_document():
    from daa_analysis import analyze_with_daa
    sents = ["The accused was clearly guilty of the offence charged.", "The witness was examined by the court."]
    rows = [{"Bias_Risk_Score": 0.8, "NLI_Verdict": "Neutral/Unsupported"}, {"Bias_Risk_Score": 0, "NLI_Verdict": "N/A"}]
    rep = analyze_with_daa(sents, rows, {0: [(1, "neutral", 0.6)]})          # zero 'supported' links
    assert rep["graph"]["support_edges"] == 0 and rep["nli_link_counts"]["neutral"] == 1
    rep = analyze_with_daa(sents, [dict(r) for r in rows], {})               # no claims at all
    assert rep["flow"]["matched"] == 0
    rep = analyze_with_daa([], [], {})                                       # empty document
    assert rep["n_sentences"] == 0


def test_search_offsets_survive_length_changing_unicode():
    text = "\u0130stanbul clearly proved"                  # 'İ'.lower() is 2 characters
    hits = AhoCorasick(["clearly"]).search(text)
    assert hits and text[hits[0][0]:hits[0][1]].lower() == "clearly"


def test_window_baseline_finds_the_cluster_not_the_whole_document():
    from daa_analysis import window_baseline
    risk = [0.0] * 300
    for i in range(0, 300, 3):
        risk[i] = 0.3                                   # diffuse mild risk everywhere
    for i in range(200, 210):
        risk[i] = 0.9                                   # one real cluster
    _score, a, b = max_risk_window([r - window_baseline(risk) for r in risk])
    assert a >= 195 and b <= 215


def test_low_confidence_nli_links_are_ignored():
    from daa_analysis import analyze_with_daa
    sents = ["The accused was clearly guilty here.", "The FSL report was an exhibit in court."]
    rows = [{"Bias_Risk_Score": 0.4, "NLI_Verdict": "Neutral/Unsupported"}, {"Bias_Risk_Score": 0, "NLI_Verdict": "N/A"}]
    weak = analyze_with_daa(sents, [dict(r) for r in rows], {0: [(1, "supported", 0.40)]})
    strong = analyze_with_daa(sents, [dict(r) for r in rows], {0: [(1, "supported", 0.90)]})
    assert weak["graph"]["support_edges"] == 0 and weak["nli_link_counts"]["ignored_below_0.55"] == 1
    assert strong["graph"]["support_edges"] == 1


def test_noise_and_denial_filters_on_real_sentences():
    from daa_analysis import is_fragment, is_metadata, is_denial, analyze_with_daa
    assert is_fragment("Counsel for both accused.")
    assert is_metadata("7, Kachi Colony, Madanpur Khadar, New Delhi Permanent address:B-216, Town & PS - Gajraula")
    assert is_metadata("MR. MANISH THIRKI, AGED ABOUT 42 YEARS, S/O JAGADISH THIRKI, R/AT 3-132, OLD G TYPE, RANCHI")
    assert not is_metadata("The accused persons inhumanely subjected the victim girl, who is aged about 7 years, to harm.")
    assert not is_metadata("The compulsory retirement order was passed on 03.09.1987 by the competent authority.")
    assert is_denial("It is wrong to suggest that I did not visit the spot and did not click the photographs.")
    assert not is_denial("The court finds that the prosecution witness visited the spot on that evening.")
    sents = ["It is wrong to suggest that I did not visit the spot as stated by me.",
             "Counsel for both accused.",
             "The prosecution has proved the offence beyond reasonable doubt in this case."]
    rows = [{"Bias_Risk_Score": 0.9, "NLI_Verdict": "Contradicted"}, {"Bias_Risk_Score": 0.9, "NLI_Verdict": "Contradicted"},
            {"Bias_Risk_Score": 0.9, "NLI_Verdict": "Contradicted"}]
    links = {0: [(2, "contradicted", 0.9)], 1: [(2, "contradicted", 0.9)], 2: [(0, "contradicted", 0.9)]}
    rep = analyze_with_daa(sents, rows, links)
    assert rows[1]["Combined_Risk"] == 0.0 and "ignored" in rows[1]["DAA_Note"]
    assert rows[0]["Combined_Risk"] < rows[2]["Combined_Risk"] and "denial" in rows[0]["DAA_Note"]
    assert rep["nli_link_counts"]["contradicted"] == 1          # only the real claim's link survives
    assert rep["ignored"] == {"fragments_or_party_details": 1, "witness_denials": 1}
