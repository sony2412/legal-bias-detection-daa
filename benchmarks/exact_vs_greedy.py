"""
exact_vs_greedy.py -- how good are the greedy algorithms?  (run: python benchmarks/exact_vs_greedy.py)

1. Set cover  : greedy (ln n approximation) vs brute-force optimum, on random instances,
               plus the classic family where greedy is provably ~ (k/2) x worse than optimal.
2. Knapsack   : 0/1 DP (exact) vs "greedy by value/weight ratio" vs fractional greedy (upper bound).
"""
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from daa.greedy import greedy_set_cover, fractional_knapsack
from daa.dp import knapsack_01


# ---------- set cover ----------------------------------------------------------------------------
def optimal_set_cover(universe, sets):
    """Brute force over all subsets, smallest first: O(2^m * n). Only for small m."""
    names = list(sets)
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            if set().union(*(sets[c] for c in combo)) >= set(universe):
                return list(combo)
    return None


def random_instance(rnd, n_elems=12, n_sets=10):
    universe = set(range(n_elems))
    sets = {f"S{i}": set(rnd.sample(sorted(universe), rnd.randint(2, 6))) for i in range(n_sets)}
    for e in universe:                                  # make sure a cover exists
        if not any(e in s for s in sets.values()):
            sets["S0"].add(e)
    return universe, sets


def bad_greedy_instance(k):
    """Two 'row' sets cover everything (OPT = 2); greedy keeps preferring the slightly larger block sets."""
    universe, sets, row1, row2 = set(), {}, set(), set()
    nxt = 0
    for j in range(1, k + 1):
        size = 2 ** j
        b1 = set(range(nxt, nxt + size)); nxt += size
        b2 = set(range(nxt, nxt + size)); nxt += size
        row1 |= b1; row2 |= b2
        sets[f"T{j}"] = b1 | b2
    sets["ROW1"], sets["ROW2"] = row1, row2
    return row1 | row2, sets


def part1():
    rnd = random.Random(2026)
    ratios, worse = [], 0
    for _ in range(300):
        u, s = random_instance(rnd)
        g, left = greedy_set_cover(u, s)
        assert not left
        o = optimal_set_cover(u, s)
        ratios.append(len(g) / len(o))
        worse += len(g) > len(o)
    print("SET COVER: greedy vs brute-force optimum (300 random instances, 12 elements, 10 sets)")
    print(f"  greedy optimal in {300 - worse}/300 cases; average ratio {sum(ratios)/300:.3f}; worst ratio {max(ratios):.2f}")
    print("  theory: greedy <= H(n) * OPT, with H(12) = 3.10\n")
    print("  adversarial family (OPT = 2 sets):")
    print("   k   elements   greedy   optimal   ratio")
    for k in range(2, 8):
        u, s = bad_greedy_instance(k)
        g, _ = greedy_set_cover(u, s)
        o = optimal_set_cover(u, s) if len(s) <= 12 else ["ROW1", "ROW2"]
        print(f"  {k:2d}   {len(u):7d}   {len(g):6d}   {len(o):7d}   {len(g)/len(o):5.2f}")
    print("  -> greedy picks one block set per step (k sets) while two rows suffice: the ratio grows like k/2 ~ ln(n)/2.\n")


# ---------- knapsack -----------------------------------------------------------------------------
def greedy_01(values, weights, W):
    """Take items by value/weight ratio while they fit. O(n log n) but NOT optimal for 0/1."""
    order = sorted(range(len(values)), key=lambda i: values[i] / weights[i], reverse=True)
    total, used = 0.0, 0
    for i in order:
        if used + weights[i] <= W:
            used += weights[i]; total += values[i]
    return total


def part2():
    rnd = random.Random(7)
    print("KNAPSACK: 0/1 DP (exact) vs ratio-greedy vs fractional bound (200 random instances, 15 items)")
    gaps, greedy_opt = [], 0
    for _ in range(200):
        n = 15
        w = [rnd.randint(5, 40) for _ in range(n)]
        v = [round(rnd.uniform(1, 10), 2) for _ in range(n)]
        W = sum(w) // 3
        dp_val, _ = knapsack_01(v, w, W)
        gr = greedy_01(v, w, W)
        ub, _ = fractional_knapsack(v, w, W)
        assert gr <= dp_val + 1e-6 and dp_val <= ub + 1e-6      # tolerance for float rounding
        gaps.append(gr / dp_val if dp_val else 1.0)
        greedy_opt += abs(gr - dp_val) < 1e-9
    print(f"  ratio-greedy optimal in {greedy_opt}/200; average greedy/DP = {sum(gaps)/200:.3f}; worst = {min(gaps):.3f}")
    print("  invariant checked on every instance: greedy <= DP optimum <= fractional upper bound\n")
    v, w, W = [60, 100, 120], [10, 20, 30], 50
    dp_val, _ = knapsack_01(v, w, W)
    print("  classic counter-example (values 60,100,120; weights 10,20,30; W=50):")
    print(f"    ratio-greedy = {greedy_01(v, w, W)}, DP optimum = {dp_val}, fractional bound = {fractional_knapsack(v, w, W)[0]}")
    print("  -> greedy takes the two best-ratio items (160) but the optimum is items 2+3 (220); DP is needed.")


if __name__ == "__main__":
    part1()
    part2()
