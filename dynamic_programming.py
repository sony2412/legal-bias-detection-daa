
import networkx as nx
from graph_algorithms import topological_sort


def calculate_cumulative_risk(graph: nx.DiGraph, risk_scores: dict) -> dict:
    """
    Calculate cumulative reasoning-chain risk using Dynamic Programming.

    Edges must point from prerequisite nodes to dependent nodes.

    Recurrence:
        DP[v] = risk[v] + max(DP[u] for u in predecessors(v))

    Time Complexity: O(V + E)
    Space Complexity: O(V)
    """

    if not graph.is_directed():
        raise ValueError("Dynamic Programming requires a directed graph.")

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError(
            "Graph contains a cycle. A DAG is required for this DP algorithm."
        )

    if not graph.nodes:
        return {
            "node_risks": {},
            "highest_risk_path": [],
            "cumulative_risk": 0.0,
            "average_path_risk": 0.0
        }

    # Validate risk scores
    for node in graph.nodes:
        if node not in risk_scores:
            raise ValueError(f"Missing risk score for node: {node}")

        score = risk_scores[node]

        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise ValueError(f"Invalid risk score for node: {node}")

        if not 0.0 <= score <= 1.0:
            raise ValueError(
                f"Risk score for node {node} must be between 0 and 1."
            )

    # Obtain dependency order
    order = topological_sort(graph)

    # DP storage
    dp = {}
    parent = {}

    # Process nodes in topological order
    for node in order:

        predecessors = list(graph.predecessors(node))

        if not predecessors:
            dp[node] = float(risk_scores[node])
            parent[node] = None

        else:
            best_predecessor = max(
                predecessors,
                key=lambda predecessor: dp[predecessor]
            )

            dp[node] = (
                float(risk_scores[node]) + dp[best_predecessor]
            )

            parent[node] = best_predecessor

    # Find endpoint of highest-risk path
    highest_node = max(dp, key=dp.get)

    # Reconstruct path
    path = []
    current = highest_node

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()

    cumulative_risk = dp[highest_node]
    average_risk = cumulative_risk / len(path)

    return {
        "node_risks": dp,
        "highest_risk_path": path,
        "cumulative_risk": round(cumulative_risk, 4),
        "average_path_risk": round(average_risk, 4)
    }
