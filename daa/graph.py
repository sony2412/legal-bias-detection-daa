"""
graph.py — Graph algorithms on the claim–evidence graph.

Edge u -> v means "sentence u supports sentence v" (u is evidence for claim v).

BFS / DFS / Kahn topological sort / Kosaraju SCC : all O(V + E).
All traversals are iterative (no recursion) so long judgments cannot hit
Python's recursion limit.
"""
from collections import deque


class DirectedGraph:
    def __init__(self):
        self.adj = {}                      # adjacency list: node -> [neighbours]

    @property
    def nodes(self):
        return list(self.adj)

    @property
    def num_edges(self):
        return sum(len(v) for v in self.adj.values())

    def add_node(self, u):
        self.adj.setdefault(u, [])

    def add_edge(self, u, v):
        self.add_node(u)
        self.add_node(v)
        if v not in self.adj[u]:
            self.adj[u].append(v)

    # ---------------------------------------------------------------- BFS
    def bfs(self, start):
        """Return {node: distance} for every node reachable from start."""
        dist = {start: 0}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in self.adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    # ---------------------------------------------------------------- DFS
    def dfs(self, start):
        """Return nodes reachable from start in DFS visiting order."""
        seen, order, stack = set(), [], [start]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            order.append(u)
            for v in reversed(self.adj[u]):      # reversed -> natural left-to-right order
                if v not in seen:
                    stack.append(v)
        return order

    # --------------------------------------------------- cycle detection
    def find_cycle(self):
        """
        DFS with 3 colours: WHITE = unvisited, GRAY = on the current path,
        BLACK = finished.  An edge to a GRAY node is a back-edge = a cycle.
        Returns one cycle as [v, ..., u, v] or None.
        """
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in self.adj}
        parent = {}
        for s in self.adj:
            if color[s] != WHITE:
                continue
            color[s] = GRAY
            stack = [(s, iter(self.adj[s]))]
            while stack:
                u, it = stack[-1]
                for v in it:
                    if color[v] == WHITE:
                        color[v] = GRAY
                        parent[v] = u
                        stack.append((v, iter(self.adj[v])))
                        break
                    if color[v] == GRAY:                      # back-edge u -> v
                        path, x = [u], u
                        while x != v:
                            x = parent[x]
                            path.append(x)
                        path.reverse()
                        return path + [v]
                else:                                         # no more neighbours
                    color[u] = BLACK
                    stack.pop()
        return None

    # ----------------------------------------------- topological sort
    def topological_sort(self):
        """
        Kahn's algorithm.  Returns (order, leftover).
        If the graph is a DAG, leftover is empty.  Otherwise leftover holds the
        nodes that lie on, or depend on, a cycle (they cannot be ordered).
        """
        indeg = {n: 0 for n in self.adj}
        for u in self.adj:
            for v in self.adj[u]:
                indeg[v] += 1
        queue = deque(n for n in self.adj if indeg[n] == 0)
        order = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in self.adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        leftover = [n for n in self.adj if indeg[n] > 0]
        return order, leftover

    # ---------------------------------------- strongly connected comps
    def strongly_connected_components(self):
        """Kosaraju: DFS for finishing order, then DFS on the reversed graph."""
        order, seen = [], set()
        for s in self.adj:
            if s in seen:
                continue
            seen.add(s)
            stack = [(s, iter(self.adj[s]))]
            while stack:
                u, it = stack[-1]
                for v in it:
                    if v not in seen:
                        seen.add(v)
                        stack.append((v, iter(self.adj[v])))
                        break
                else:
                    order.append(u)
                    stack.pop()

        radj = {n: [] for n in self.adj}                     # reversed graph
        for u in self.adj:
            for v in self.adj[u]:
                radj[v].append(u)

        comps, seen = [], set()
        for s in reversed(order):
            if s in seen:
                continue
            comp, stack = [], [s]
            seen.add(s)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in radj[u]:
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            comps.append(comp)
        return comps

    # --------------------------------- undirected connected components
    def weak_components(self):
        """Connected components ignoring edge direction (BFS)."""
        und = {n: set() for n in self.adj}
        for u in self.adj:
            for v in self.adj[u]:
                und[u].add(v)
                und[v].add(u)
        seen, comps = set(), []
        for s in und:
            if s in seen:
                continue
            comp, queue = [], deque([s])
            seen.add(s)
            while queue:
                u = queue.popleft()
                comp.append(u)
                for v in und[u]:
                    if v not in seen:
                        seen.add(v)
                        queue.append(v)
            comps.append(comp)
        return comps
