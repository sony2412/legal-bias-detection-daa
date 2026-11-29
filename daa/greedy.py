"""
greedy.py — Greedy algorithms.

fractional_knapsack : optimal for the FRACTIONAL problem; gives an upper bound
                      for the 0/1 knapsack solved by dynamic programming.
greedy_set_cover    : pick the fewest mitigation steps that cover all detected
                      bias types (ln(n)-approximation; exact cover is NP-hard).
mmr_select          : pick k evidence sentences that are relevant AND different
                      from each other (Maximal Marginal Relevance).
"""
from .sorting import merge_sort


def fractional_knapsack(values, weights, capacity):
    """Take items by best value/weight ratio; the last one may be split."""
    order = merge_sort(range(len(values)), key=lambda i: values[i] / weights[i], reverse=True)
    total, left, taken = 0.0, capacity, {}
    for i in order:
        if left <= 0:
            break
        part = min(1.0, left / weights[i])
        total += values[i] * part
        left -= weights[i] * part
        taken[i] = part
    return total, taken


def greedy_set_cover(universe, subsets):
    """
    universe : iterable of things to cover (e.g. detected bias types)
    subsets  : dict name -> set of things that name covers
    Returns (chosen_names_in_order, still_uncovered_set).
    """
    uncovered, chosen = set(universe), []
    while uncovered:
        best = max(subsets, key=lambda name: len(subsets[name] & uncovered))
        gain = subsets[best] & uncovered
        if not gain:
            break
        chosen.append(best)
        uncovered -= gain
    return chosen, uncovered


def mmr_select(relevance, sim, k, lam=0.7):
    """
    relevance : list of relevance scores
    sim(i, j) : similarity between candidates i and j
    lam       : 1.0 = pure relevance, 0.0 = pure diversity
    Returns the chosen candidate indices in pick order.
    """
    selected, remaining = [], list(range(len(relevance)))
    while remaining and len(selected) < k:
        def score(i):
            redundancy = max((sim(i, j) for j in selected), default=0.0)
            return lam * relevance[i] - (1 - lam) * redundancy
        best = max(remaining, key=score)
        selected.append(best)
        remaining.remove(best)
    return selected
