"""
Empirical complexity study.  Run from the project root:   python benchmarks/benchmark.py

Writes PNG plots and benchmark_results.csv to benchmarks/results/.
Use these in your report: theory (Big-O) vs what you actually measured.
"""
import csv
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from daa.searching import AhoCorasick, naive_search
from daa.sorting import merge_sort
from daa.divide_conquer import max_risk_window, max_risk_window_bruteforce, max_risk_window_kadane
from daa.dp import knapsack_01
from daa.greedy import fractional_knapsack
from daa.flow import FlowNetwork

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(1)
ROWS = []


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000                                   # milliseconds


def study(title, xlabel, sizes, contenders, filename):
    print(f"\n{title}\n" + "-" * len(title))
    print(f"{xlabel:>8} " + " ".join(f"{name:>22}" for name in contenders))
    series = {name: [] for name in contenders}
    for n in sizes:
        row = f"{n:>8} "
        for name, make in contenders.items():
            ms = timeit(make(n))
            series[name].append(ms)
            ROWS.append([title, name, n, round(ms, 3)])
            row += f"{ms:>19.2f} ms "
        print(row)
    plt.figure(figsize=(6, 4))
    for name, ys in series.items():
        plt.plot(sizes, ys, marker="o", label=name)
    plt.xlabel(xlabel); plt.ylabel("time (ms)"); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, filename), dpi=130); plt.close()


# 1. Searching: naive O(P*n) vs Aho-Corasick O(n+z)
WORDS = ["clearly", "undoubtedly", "heinous", "brutal", "witness", "exhibit", "no material", "reasonable doubt",
         "contrary", "discrepancy", "established", "conclusively", "testimony", "corroboration", "omission"] + \
        ["term%d" % i for i in range(45)]


def make_text(n):
    vocab = ["the", "accused", "court", "witness", "was", "clearly", "evidence", "report", "state", "heinous", "act"]
    return " ".join(rng.choice(vocab) for _ in range(n * 15))


def search_naive(n):
    text = make_text(n); return lambda: naive_search(text, WORDS)


def search_ac(n):
    text = make_text(n); ac = AhoCorasick(WORDS); return lambda: ac.search(text)


study("Searching (60 patterns): text size grows", "sentences", [200, 400, 800, 1600, 3200],
      {"naive (P scans)": search_naive, "Aho-Corasick (1 scan)": search_ac}, "searching_text_size.png")

# The real advantage of Aho-Corasick: cost does NOT grow with the number of patterns.
FIXED_TEXT = make_text(1600)


def many_patterns(p):
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(rng.choice(letters) for _ in range(6)) for _ in range(p)]


def pat_naive(p):
    pats = many_patterns(p); return lambda: naive_search(FIXED_TEXT, pats)


def pat_ac(p):
    pats = many_patterns(p); ac = AhoCorasick(pats); return lambda: ac.search(FIXED_TEXT)


study("Searching (fixed text): number of patterns grows", "patterns", [50, 200, 800, 1600, 3200],
      {"naive O(P*n)": pat_naive, "Aho-Corasick O(n+z)": pat_ac}, "searching_patterns.png")


# 2. Sorting
def sort_merge(n):
    d = [rng.random() for _ in range(n)]; return lambda: merge_sort(d)


def sort_builtin(n):
    d = [rng.random() for _ in range(n)]; return lambda: sorted(d)


def sort_insertion(n):
    d = [rng.random() for _ in range(n)]

    def run():
        a = list(d)
        for i in range(1, len(a)):
            x, j = a[i], i - 1
            while j >= 0 and a[j] > x:
                a[j + 1] = a[j]; j -= 1
            a[j + 1] = x
    return run


study("Sorting: insertion O(n^2) vs merge sort O(n log n)", "n", [250, 500, 1000, 2000, 4000],
      {"insertion sort": sort_insertion, "merge sort (ours)": sort_merge, "built-in sorted": sort_builtin}, "sorting.png")


# 3. Max-risk window
def win(fn):
    def make(n):
        s = [rng.uniform(-1, 1) for _ in range(n)]; return lambda: fn(s)
    return make


study("Max-risk window: O(n^2) vs O(n log n) vs O(n)", "n", [200, 400, 800, 1600, 3200],
      {"brute force": win(max_risk_window_bruteforce), "divide & conquer": win(max_risk_window),
       "Kadane (DP)": win(max_risk_window_kadane)}, "window.png")


# 4. Max-flow on random bipartite graphs (claims -> evidence)
def flow_graph(n, deg=5):
    edges = set()
    for c in range(n):
        for e in rng.sample(range(n), deg):
            edges.add((c, e))
    return edges


def build_net(n):
    edges = flow_graph(n)
    net = FlowNetwork()
    for c in range(n):
        net.add_edge("s", ("c", c), 1)
        net.add_edge(("e", c), "t", 2)
    for c, e in edges:
        net.add_edge(("c", c), ("e", e), 1)
    return net, edges


def flow_method(method):
    def make(n):
        net, _ = build_net(n); return lambda: net.max_flow("s", "t", method)
    return make


def flow_nx(n):
    _, edges = build_net(n)
    g = nx.DiGraph()
    for c in range(n):
        g.add_edge("s", ("c", c), capacity=1); g.add_edge(("e", c), "t", capacity=2)
    for c, e in edges:
        g.add_edge(("c", c), ("e", e), capacity=1)
    return lambda: nx.maximum_flow_value(g, "s", "t")


study("Max-flow (claim-evidence matching)", "claims", [50, 100, 200, 400],
      {"Ford-Fulkerson (dfs)": flow_method("dfs"), "Edmonds-Karp (bfs)": flow_method("bfs"), "networkx": flow_nx}, "flow.png")

# 5. Knapsack: O(nW) table vs greedy O(n log n) bound
W = 300


def ks_dp(n):
    v = [rng.random() for _ in range(n)]; w = [rng.randint(5, 40) for _ in range(n)]
    return lambda: knapsack_01(v, w, W)


def ks_greedy(n):
    v = [rng.random() for _ in range(n)]; w = [rng.randint(5, 40) for _ in range(n)]
    return lambda: fractional_knapsack(v, w, W)


study("Knapsack (W=300): DP O(nW) vs greedy O(n log n)", "items", [50, 100, 200, 400, 800],
      {"0/1 DP": ks_dp, "fractional greedy": ks_greedy}, "knapsack.png")

with open(os.path.join(OUT, "benchmark_results.csv"), "w", newline="") as f:
    csv.writer(f).writerows([["study", "algorithm", "n", "ms"]] + ROWS)
print(f"\nSaved plots + CSV to {OUT}")
