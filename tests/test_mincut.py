import itertools, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from daa.mincut import minimum_blinding_set, paths_exist
from daa.dag_dp import reasoning_depth


def brute_blind(nodes, edges, ctx, concl, cost):
    cand = [v for v in nodes if v not in concl]
    best = None
    for r in range(len(cand) + 1):
        for sub in itertools.combinations(cand, r):
            if not paths_exist(nodes, edges, ctx, concl, removed=sub):
                c = sum(cost.get(v, 1) for v in sub)
                if best is None or c < best:
                    best = c
    return best


def test_mincut_simple_bottleneck():
    # a,b -> m -> t : hiding m (cost 1) beats hiding a and b (cost 2)
    val, B = minimum_blinding_set("abmt", [("a","m"),("b","m"),("m","t")], "ab", "t")
    assert val == 1 and B == {"m"}


def test_mincut_matches_bruteforce_random():
    rnd = random.Random(7)
    for _ in range(60):
        n = rnd.randint(4, 8)
        nodes = list(range(n))
        edges = [(u, v) for u in nodes for v in nodes
                 if u != v and rnd.random() < 0.25]
        ctx = set(rnd.sample(nodes, 2))
        rest = [v for v in nodes if v not in ctx]
        concl = set(rnd.sample(rest, 2))
        cost = {v: rnd.randint(1, 4) for v in nodes}
        val, B = minimum_blinding_set(nodes, edges, ctx, concl, cost)
        assert val == brute_blind(nodes, edges, ctx, concl, cost)
        assert not paths_exist(nodes, edges, ctx, concl, removed=B)
        assert sum(cost[v] for v in B) == val


def brute_longest(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    best = [0] * n
    def dfs(u, d):
        best[u] = max(best[u], d)
        for v in adj[u]:
            dfs(v, d + 1)
    for s in range(n):
        dfs(s, 0)
    return best


def test_dag_depth_matches_bruteforce():
    rnd = random.Random(3)
    for _ in range(60):
        n = rnd.randint(3, 9)
        edges = [(u, v) for u in range(n) for v in range(u + 1, n)
                 if rnd.random() < 0.3]
        r = reasoning_depth(n, edges)
        assert r["depth"] == brute_longest(n, edges)
        assert r["circular_clusters"] == []


def test_cycle_detected_and_condensed():
    r = reasoning_depth(5, [(0, 1), (1, 2), (2, 1), (2, 3), (3, 4)])
    assert r["circular_clusters"] == [[1, 2]]
    assert r["depth"] == [0, 1, 1, 2, 3]


def test_path_counts_and_confidence():
    # diamond 0->1->3, 0->2->3
    r = reasoning_depth(4, [(0,1),(0,2),(1,3),(2,3)],
                        prob={(0,1):0.9,(1,3):0.9,(0,2):0.5,(2,3):0.5})
    assert r["chains"][3] == 2
    assert abs(r["best_confidence"][3] - 0.81) < 1e-9
    assert r["longest_chain"][-1] == 3 and len(r["longest_chain"]) == 3


def test_unsupported_and_empty():
    r = reasoning_depth(3, [(0, 1)])
    assert 2 in r["unsupported"]
    assert reasoning_depth(0, [])["depth"] == []


def test_mincut_empty_sides():
    assert minimum_blinding_set([1, 2], [(1, 2)], [], [2]) == (0, set())
    assert minimum_blinding_set([1, 2], [(1, 2)], [1], []) == (0, set())
    assert minimum_blinding_set([1, 2, 3], [(1, 2)], [1], [3]) == (0, set())   # no path at all
