"""
flow.py — Maximum flow and bipartite matching.

method="dfs" : Ford-Fulkerson   (stack-based path search)  O(E * f)
method="bfs" : Edmonds-Karp     (shortest augmenting path) O(V * E^2)

Bipartite matching is solved by converting it to a flow problem:

    SOURCE --1--> left node --1--> right node --capacity--> SINK
"""
from collections import deque

SOURCE, SINK = "__SOURCE__", "__SINK__"


class FlowNetwork:
    def __init__(self):
        self.cap = {}                 # cap[u][v] = capacity of edge u -> v
        self.residual = {}

    def add_edge(self, u, v, capacity):
        self.cap.setdefault(u, {})
        self.cap.setdefault(v, {})
        self.cap[u][v] = self.cap[u].get(v, 0) + capacity
        self.cap[v].setdefault(u, 0)  # reverse edge (needed by the residual graph)

    @staticmethod
    def _find_path(res, s, t, bfs):
        parent = {s: None}
        frontier = deque([s])
        while frontier:
            u = frontier.popleft() if bfs else frontier.pop()
            if u == t:
                break
            for v, c in res[u].items():
                if c > 0 and v not in parent:
                    parent[v] = u
                    frontier.append(v)
        return parent if t in parent else None

    def max_flow(self, s, t, method="bfs"):
        res = {u: dict(nb) for u, nb in self.cap.items()}    # residual capacities
        if s not in res or t not in res:                     # empty / disconnected network -> no flow
            self.residual = res
            return 0
        total = 0
        while True:
            parent = self._find_path(res, s, t, bfs=(method == "bfs"))
            if parent is None:
                break
            bottleneck, v = float("inf"), t                  # smallest capacity on the path
            while v != s:
                u = parent[v]
                bottleneck = min(bottleneck, res[u][v])
                v = u
            v = t                                            # push flow along the path
            while v != s:
                u = parent[v]
                res[u][v] -= bottleneck
                res[v][u] += bottleneck
                v = u
            total += bottleneck
        self.residual = res
        return total

    def flow_on(self, u, v):
        """Flow sent on edge u->v after max_flow() (assumes no antiparallel edges)."""
        return max(0, self.cap[u][v] - self.residual[u][v])


def capacitated_matching(edges, right_capacity=1, method="bfs"):
    """
    edges          : list of (left, right) pairs that are allowed to match
    right_capacity : how many left items one right item may serve
                     (int, or dict right -> int)
    Each left item gets AT MOST one right item.

    Returns (matching: {left: right}, unmatched: [left items], flow_value)
    """
    if not edges:                                            # nothing can be matched
        return {}, [], 0
    net = FlowNetwork()
    lefts = sorted({l for l, _ in edges}, key=str)
    rights = sorted({r for _, r in edges}, key=str)
    for l in lefts:
        net.add_edge(SOURCE, ("L", l), 1)
    for l, r in edges:
        net.add_edge(("L", l), ("R", r), 1)
    for r in rights:
        cap = right_capacity[r] if isinstance(right_capacity, dict) else right_capacity
        net.add_edge(("R", r), SINK, cap)

    value = net.max_flow(SOURCE, SINK, method)
    matching = {}
    for l, r in edges:
        if l not in matching and net.flow_on(("L", l), ("R", r)) > 0:
            matching[l] = r
    unmatched = [l for l in lefts if l not in matching]
    return matching, unmatched, value