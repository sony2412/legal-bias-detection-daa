import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from daa_analysis import analyze_reasoning


def test_blinding_and_depth_on_toy_graph():
    # 0 = emotive context, 1,2 = evidence, 3 = intermediate claim, 4 = conclusion, 5 = lone claim
    support = [(0, 3, 0.9), (1, 3, 0.8), (3, 4, 0.9), (2, 4, 0.7)]
    out = analyze_reasoning(6, support, claims={3, 4, 5}, contextual={0}, conclusions={4})
    assert out["blinding"]["sentences"] == [0] and out["blinding"]["cost"] == 1
    assert out["reasoning"]["unsupported_claims"] == [5]
    assert out["reasoning"]["depth_distribution"] == {0: 1, 1: 1, 2: 1}
    assert out["reasoning"]["longest_chain_length"] == 2


def test_no_contextual_means_empty_blinding_set():
    out = analyze_reasoning(3, [(0, 1, 0.9)], claims={1}, contextual=set(), conclusions={1})
    assert out["blinding"]["sentences"] == [] and out["blinding"]["cost"] == 0


def test_contextual_that_is_conclusion_is_dropped_from_conclusions():
    out = analyze_reasoning(3, [(0, 1, 0.9)], claims={1}, contextual={1}, conclusions={1})
    assert out["blinding"]["conclusions"] == 0


def test_influence_edges_drive_the_blinding_set():
    # no NLI "support" at all, but sentence 0 was retrieved as evidence for claim 2 -> must be hidden
    out = analyze_reasoning(3, [], claims={2}, contextual={0}, conclusions={2}, influence=[(0, 2), (1, 2)])
    assert out["blinding"]["sentences"] == [0] and out["blinding"]["cost"] == 1
    assert out["reasoning"]["unsupported_claims"] == [2]
