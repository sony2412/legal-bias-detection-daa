"""
divide_conquer.py — Find the most "biased" passage in a document.

Give every sentence a score = (risk - baseline). The passage (consecutive
sentences) with the largest SUM of scores is where risk is concentrated.

Divide & conquer: the best passage is either
    1. entirely in the left half,
    2. entirely in the right half, or
    3. crossing the middle  (best suffix of left + best prefix of right).

Recurrence: T(n) = 2T(n/2) + Theta(n)  ->  Theta(n log n)
(Kadane's DP does it in O(n) — we benchmark both.)
"""


def max_risk_window(scores):
    """Return (best_sum, start, end) with the passage being scores[start:end]."""
    if not scores:
        return (0.0, 0, 0)

    def solve(lo, hi):                       # works on scores[lo:hi]
        if hi - lo == 1:                     # base case
            return (scores[lo], lo, hi)
        mid = (lo + hi) // 2
        left = solve(lo, mid)
        right = solve(mid, hi)

        # crossing case
        best_l, s, li = float("-inf"), 0.0, mid - 1
        for i in range(mid - 1, lo - 1, -1):
            s += scores[i]
            if s > best_l:
                best_l, li = s, i
        best_r, s, ri = float("-inf"), 0.0, mid + 1
        for j in range(mid, hi):
            s += scores[j]
            if s > best_r:
                best_r, ri = s, j + 1
        cross = (best_l + best_r, li, ri)

        return max(left, right, cross, key=lambda t: t[0])

    return solve(0, len(scores))


def max_risk_window_kadane(scores):
    """O(n) dynamic-programming version, used as a benchmark/test reference."""
    if not scores:
        return (0.0, 0, 0)
    best = (scores[0], 0, 1)
    cur_sum, cur_start = scores[0], 0
    for i in range(1, len(scores)):
        if cur_sum < 0:
            cur_sum, cur_start = scores[i], i
        else:
            cur_sum += scores[i]
        if cur_sum > best[0]:
            best = (cur_sum, cur_start, i + 1)
    return best


def max_risk_window_bruteforce(scores):
    """O(n^2) reference implementation."""
    best = (float("-inf"), 0, 0)
    for i in range(len(scores)):
        s = 0.0
        for j in range(i, len(scores)):
            s += scores[j]
            if s > best[0]:
                best = (s, i, j + 1)
    return best if scores else (0.0, 0, 0)
