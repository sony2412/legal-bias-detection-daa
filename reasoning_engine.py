
import networkx as nx


class ReasoningEngine:
    def __init__(self):
        """Initialize the forensic reasoning engine."""
        self.similarity_threshold = 0.7

    def evaluate_claim(self, sentence_obj: dict, nli_result: dict) -> dict:
        """
        Evaluate a claim and assign a preliminary reasoning-risk score.
        """

        confidence = sentence_obj.get("confidence", 0.5)
        support_label = nli_result.get("support_label", "Neutral")

        risk_score = 0.0
        final_label = "Inconclusive"

        if support_label == "Supported":
            risk_score = 0.1
            final_label = "Well-Reasoned"
            explanation = (
                "Claim is backed by logically entailed evidence "
                "within the document."
            )

        elif support_label == "Contradicted":
            risk_score = 0.9 * confidence
            final_label = "Potentially Biased / Flawed"
            explanation = (
                "Claim explicitly contradicts nearby evidence."
            )

        else:
            if confidence > 0.8:
                risk_score = 0.8
                final_label = "Weakly Supported (Overconfident)"
                explanation = (
                    "Claim expresses high certainty but lacks "
                    "supporting evidence in the given context."
                )
            else:
                risk_score = 0.4
                final_label = "Weakly Supported"
                explanation = (
                    "Claim lacks explicit supporting evidence "
                    "but does not state absolute certainty."
                )

        return {
            "sentence": sentence_obj.get("text", ""),
            "sentence_type": sentence_obj.get("label", "Claim"),
            "bias_risk_score": round(risk_score, 2),
            "final_label": final_label,
            "explanation": explanation,
            "evidence_used": [
                d["evidence_text"]
                for d in nli_result.get("details", [])
            ]
        }

    def build_document_graph(self, sentences: list, embeddings):
        """
        Construct a semantic relationship graph.

        Each sentence is represented as a node.
        An undirected edge connects sentences whose cosine
        similarity exceeds the configured threshold.

        The graph is returned for subsequent BFS, DFS and
        other graph-algorithm operations.
        """

        from embedding_model import get_embedding_model

        # Handle an empty document
        if not sentences:
            G = nx.Graph()

            return {
                "num_components": 0,
                "isolated_sentence_indices": [],
                "num_nodes": 0,
                "num_edges": 0,
                "graph_density": 0.0,
                "graph": G
            }

        # Validate embedding count
        if len(sentences) != len(embeddings):
            raise ValueError(
                "Number of sentences must match number of embeddings."
            )

        embedder = get_embedding_model()

        # Calculate pairwise cosine similarity
        sim_matrix = (
            embedder.compute_similarity(embeddings, embeddings)
            .cpu()
            .numpy()
        )

        # Create graph
        G = nx.Graph()

        # Add sentence nodes
        for i, sentence in enumerate(sentences):
            G.add_node(
                i,
                text=sentence,
                node_type="SENTENCE",
                sentence_index=i
            )

        # Add semantic similarity edges
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):

                similarity = float(sim_matrix[i][j])

                if similarity > self.similarity_threshold:
                    G.add_edge(
                        i,
                        j,
                        weight=similarity,
                        relation="SEMANTICALLY_RELATED"
                    )

        # Find connected components
        components = list(nx.connected_components(G))

        # Find isolated nodes
        isolated_nodes = [
            node
            for node in G.nodes()
            if G.degree(node) == 0
        ]

        # Calculate graph density
        density = nx.density(G)

        return {
            "num_components": len(components),
            "isolated_sentence_indices": isolated_nodes,
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "graph_density": round(density, 4),
            "graph": G
        }


# Singleton instance
_reasoning_instance = None


def get_reasoning_engine():
    global _reasoning_instance

    if _reasoning_instance is None:
        _reasoning_instance = ReasoningEngine()

    return _reasoning_instance
