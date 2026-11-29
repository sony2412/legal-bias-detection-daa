"""
dp.py — Dynamic programming.

knapsack_01   : choose which flagged sentences a reviewer should read within a
                time budget.  O(n * W) time and space (pseudo-polynomial).
lcs_length    : longest common subsequence of words.  O(n * m) time.
edit_distance : minimum word insertions/deletions/substitutions.  O(n * m).
"""
import re


def knapsack_01(values, weights, capacity):
    """
    values[i]  = benefit of item i (e.g. risk score)
    weights[i] = cost of item i    (e.g. words to read; positive int)
    Returns (best_total_value, [chosen item indices]).
    """
    n = len(values)
    assert all(isinstance(w, int) and w >= 1 for w in weights), "weights must be positive ints"
    # dp[i][c] = best value using the first i items with capacity c
    dp = [[0.0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]                       # skip item i
            if w <= c and dp[i - 1][c - w] + v > dp[i][c]:
                dp[i][c] = dp[i - 1][c - w] + v           # take item i
    # backtrack to recover which items were taken
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    chosen.reverse()
    return dp[n][capacity], chosen


def _words(text):
    return re.findall(r"\w+", text.lower())


def lcs_length(a, b):
    """Longest common subsequence length of two token lists. O(len(a)*len(b))."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def lcs_similarity(text_a, text_b):
    """0..1. Near 1 means one sentence just restates the other word-for-word."""
    a, b = _words(text_a), _words(text_b)
    if not a or not b:
        return 0.0
    return 2.0 * lcs_length(a, b) / (len(a) + len(b))


def edit_distance(a, b):
    """Levenshtein distance between two token lists (or strings)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1,                  # delete
                           cur[j - 1] + 1,               # insert
                           prev[j - 1] + (x != y)))      # substitute
        prev = cur
    return prev[-1]
