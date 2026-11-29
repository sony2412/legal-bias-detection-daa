"""
Minimum blinding set  (Max-Flow / Min-Cut theorem)
==================================================

PROBLEM (formal)
    Input : a directed influence graph G = (V, E); a set C of *contextual*
            nodes (police framing, emotive wording, irrelevant background);
            a set T of *conclusion* nodes; a hiding cost w(v) > 0 for every
            node v that may be hidden (default 1).
    Output: a set B of nodes, B not intersecting T, of minimum total cost such
            that after deleting B no directed path leads from any node of C
            to any node of T.
    B is the "minimum blinding set": the cheapest information to hide from a
    forensic examiner so that no contextual item can influence a conclusion.

REDUCTION (node splitting)
    Each node v becomes v_in -> v_out with capacity w(v).
    Each edge (u, v) becomes u_out -> v_in with capacity INF.
    Conclusion nodes get capacity INF (they can never be hidden).
    Super-source S -> c_in (INF) for c in C; t_out -> super-sink Z (INF) for t in T.
    A finite S-Z cut can then only cut node edges, so it is a vertex cut, and
    its capacity is the total hiding cost.

CORRECTNESS
    Max-flow min-cut theorem: max flow value = min cut capacity.  Every S-Z
    path must cross a cut node edge, therefore removing those nodes destroys
    every C -> T path; conversely any blinding set gives a finite cut.

COMPLEXITY
    Edmonds-Karp (BFS augmenting paths): O(V' * E'^2) with V' = 2|V|+2 and
    E' = |V| + |E| + |C| + |T|.  Dinic would give O(V'^2 E').
"""
from collections import deque

INF = float("inf")


class _Net:
    def __init__(self):
        self.cap = {}   # u -> {v: residual capacity}

    def add(self, u, v, c):
        self.cap.setdefault(u, {})
        self.cap.setdefault(v, {})
        self.cap[u][v] = self.cap[u].get(v, 0) + c
        self.cap[v].setdefault(u, 0)

    def _bfs(self, s, t):
        parent = {s: None}
        q = deque([s])
        while q:
            u = q.popleft()
            for v, c in self.cap[u].items():
                if c > 0 and v not in parent:
                    parent[v] = u
                    if v == t:
                        return parent
                    q.append(v)
        return None

    def max_flow(self, s, t):
        if s not in self.cap or t not in self.cap:
            return 0
        total = 0
        while True:
            parent = self._bfs(s, t)
            if parent is None:
                return total
            # bottleneck
            b, v = INF, t
            while parent[v] is not None:
                b = min(b, self.cap[parent[v]][v])
                v = parent[v]
            if b == INF:
                raise ValueError("a contextual node is directly a conclusion "
                                 "(infinite flow): no finite blinding set exists")
            v = t
            while parent[v] is not None:
                u = parent[v]
                self.cap[u][v] -= b
                self.cap[v][u] += b
                v = u
            total += b

    def reachable(self, s):
        seen = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for v, c in self.cap[u].items():
                if c > 0 and v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen


def minimum_blinding_set(nodes, edges, contextual, conclusions, cost=None):
    """Return (total_cost, blinding_set).

    nodes       : iterable of hashable node ids
    edges       : iterable of (u, v) meaning "u influences v"
    contextual  : iterable of contextual (biasing) node ids
    conclusions : iterable of conclusion node ids (never hidden)
    cost        : optional dict node -> hiding cost (default 1)
    """
    nodes = list(nodes)
    contextual, conclusions = set(contextual), set(conclusions)
    if not contextual or not conclusions:      # nothing to separate
        return 0, set()
    cost = cost or {}
    S, Z = ("__S__",), ("__Z__",)
    net = _Net()
    for v in nodes:
        w = INF if v in conclusions else cost.get(v, 1)
        net.add((v, "in"), (v, "out"), w)
    for u, v in edges:
        net.add((u, "out"), (v, "in"), INF)
    for c in contextual:
        net.add(S, (c, "in"), INF)
    for t in conclusions:
        net.add((t, "out"), Z, INF)

    value = net.max_flow(S, Z)
    side = net.reachable(S)          # source side of the min cut
    blind = {v for v in nodes
             if (v, "in") in side and (v, "out") not in side}
    return value, blind


def paths_exist(nodes, edges, sources, targets, removed=()):
    """BFS check used by tests / the UI: is any source still connected to a target?"""
    removed = set(removed)
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    seen = set(s for s in sources if s not in removed)
    q = deque(seen)
    while q:
        u = q.popleft()
        if u in targets:
            return True
        for v in adj.get(u, []):
            if v not in removed and v not in seen:
                seen.add(v)
                q.append(v)
    return False
