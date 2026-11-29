
from collections import deque
import networkx as nx


def bfs_traversal(graph: nx.Graph, start_node: int) -> list:
    """
    Breadth First Search.

    Explores neighbouring nodes level by level.

    Time Complexity: O(V + E)
    Space Complexity: O(V)
    """

    if start_node not in graph:
        raise ValueError(f"Node {start_node} does not exist in the graph.")

    visited = {start_node}
    queue = deque([start_node])
    traversal_order = []

    while queue:
        current = queue.popleft()
        traversal_order.append(current)

        for neighbor in graph.neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return traversal_order


def dfs_traversal(graph: nx.Graph, start_node: int) -> list:
    """
    Depth First Search.

    Explores one branch deeply before backtracking.

    Time Complexity: O(V + E)
    Space Complexity: O(V)
    """

    if start_node not in graph:
        raise ValueError(f"Node {start_node} does not exist in the graph.")

    visited = set()
    stack = [start_node]
    traversal_order = []

    while stack:
        current = stack.pop()

        if current in visited:
            continue

        visited.add(current)
        traversal_order.append(current)

        # Reverse order ensures deterministic traversal
        # when using a LIFO stack.
        neighbors = list(graph.neighbors(current))

        for neighbor in neighbors:
            if neighbor not in visited:
                stack.append(neighbor)

    return traversal_order


def topological_sort(graph: nx.DiGraph) -> list:
    """
    Topological Sorting using Kahn's Algorithm.

    Processes nodes in dependency order.

    Time Complexity: O(V + E)
    Space Complexity: O(V)
    """

    if not graph.is_directed():
        raise ValueError(
            "Topological sorting requires a directed graph."
        )

    # Calculate incoming edge count for every node
    in_degree = dict(graph.in_degree())

    # Start with nodes having no dependencies
    queue = deque(
        node for node in graph.nodes()
        if in_degree[node] == 0
    )

    sorted_order = []

    while queue:
        current = queue.popleft()
        sorted_order.append(current)

        for neighbor in graph.successors(current):
            in_degree[neighbor] -= 1

            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    # If some nodes remain, the graph contains a cycle
    if len(sorted_order) != len(graph.nodes()):
        raise ValueError(
            "Cycle detected! Topological sorting is not possible."
        )

    return sorted_order


def get_traversal_details(graph: nx.Graph, traversal_order: list) -> list:
    """
    Convert traversal node IDs into readable sentence details.
    """

    details = []

    for node in traversal_order:
        details.append({
            "node_id": node,
            "sentence": graph.nodes[node].get("text", ""),
            "node_type": graph.nodes[node].get(
                "node_type", "SENTENCE"
            )
        })

    return details
