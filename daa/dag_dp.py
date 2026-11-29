"""
Longest reasoning chain  (SCC condensation + topological order + DP on a DAG)
=============================================================================

PROBLEM (formal)
    Input : directed graph G=(V,E); edge (u,v) means "sentence u supports v".
            Optional edge confidence p(u,v) in (0,1].
    Output: for every v
              depth(v)  = number of edges on the longest support chain ending
                          at v (0 = nothing supports it: an UNSUPPORTED claim),
              chains(v) = number of distinct support chains ending at v,
            the globally longest chain, the most-confident chain (maximum
            product of confidences) and every circular-reasoning cluster.

ALGORITHM
    1. Tarjan SCC (iterative).  A component with >1 node, or a self-loop, is
       circular reasoning (A supports B supports A).
    2. Condense every SCC to one node -> the condensation is a DAG.
    3. Kahn topological order of the DAG.
    4. DP in topological order (recurrence):
           depth(c)  = 0                                   if c has no in-edges
                     = 1 + max over edges (p->c) depth(p)  otherwise
           chains(c) = 1                                   if no in-edges
                     = sum over edges (p->c) chains(p)     otherwise
           best(c)   = 1.0 if no in-edges else
                       max over (p->c) best(p) * prob(p,c)
       Optimal substructure: a longest chain ending at c must end with an
       optimal chain to some predecessor, so the recurrence is correct, and
       every edge is relaxed once.

COMPLEXITY   Tarjan O(V+E), Kahn O(V+E), DP O(V+E)  ->  O(V+E) time, O(V) space.
"""
from collections import deque


def strongly_connected_components(n, adj):
    """Iterative Tarjan. Returns list of components (lists of node ids)."""
    index, low, on, idx = [-1] * n, [0] * n, [False] * n, 0
    stack, comps = [], []
    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                index[v] = low[v] = idx
                idx += 1
                stack.append(v)
                on[v] = True
            recurse = False
            for j in range(i, len(adj[v])):
                w = adj[v][j]
                if index[w] == -1:
                    work.append((v, j + 1))
                    work.append((w, 0))
                    recurse = True
                    break
                elif on[w]:
                    low[v] = min(low[v], index[w])
            if recurse:
                continue
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on[w] = False
                    comp.append(w)
                    if w == v:
                        break
                comps.append(comp)
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
    return comps


def reasoning_depth(n, edges, prob=None):
    """n nodes 0..n-1; edges list of (u, v); prob optional dict (u,v)->p."""
    prob = prob or {}
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    comps = strongly_connected_components(n, adj)
    comp_of = [0] * n
    for ci, comp in enumerate(comps):
        for v in comp:
            comp_of[v] = ci
    selfloop = {u for u, v in edges if u == v}
    circular = [sorted(c) for c in comps
                if len(c) > 1 or (len(c) == 1 and c[0] in selfloop)]

    m = len(comps)
    cadj = [set() for _ in range(m)]
    cprob = {}
    indeg = [0] * m
    for u, v in edges:
        a, b = comp_of[u], comp_of[v]
        if a != b:
            if b not in cadj[a]:
                cadj[a].add(b)
                indeg[b] += 1
            cprob[(a, b)] = max(cprob.get((a, b), 0), prob.get((u, v), 1.0))
    # Kahn
    q = deque(c for c in range(m) if indeg[c] == 0)
    order, deg = [], indeg[:]
    while q:
        c = q.popleft()
        order.append(c)
        for d in cadj[c]:
            deg[d] -= 1
            if deg[d] == 0:
                q.append(d)
    assert len(order) == m, "condensation must be acyclic"

    depth, chains, best = [0] * m, [1] * m, [1.0] * m
    pred, has_in = [None] * m, [False] * m
    for c in order:
        for d in cadj[c]:
            if not has_in[d]:
                has_in[d] = True
                depth[d], chains[d], best[d] = 0, 0, 0.0
            if depth[c] + 1 > depth[d]:
                depth[d], pred[d] = depth[c] + 1, c
            chains[d] += chains[c]
            best[d] = max(best[d], best[c] * cprob[(c, d)])

    node_depth = [depth[comp_of[v]] for v in range(n)]
    node_chains = [chains[comp_of[v]] for v in range(n)]
    node_best = [best[comp_of[v]] for v in range(n)]
    # longest chain reconstruction (over components)
    end = max(range(m), key=lambda c: depth[c]) if m else None
    chain = []
    while end is not None:
        chain.append(min(comps[end]))
        end = pred[end]
    chain.reverse()
    return {
        "depth": node_depth,
        "chains": node_chains,
        "best_confidence": node_best,
        "longest_chain": chain,
        "circular_clusters": circular,
        "unsupported": [v for v in range(n)
                        if node_depth[v] == 0
                        and v not in {x for c in circular for x in c}],
    }
