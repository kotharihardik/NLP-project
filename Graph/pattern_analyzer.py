import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

def pattern_scores(G, seeds):
    scores = {}
    seed_embs = [G.nodes[s]["emb"] for s in seeds]

    for n in G.nodes:
        emb = G.nodes[n]["emb"]
        sim = np.mean(cosine_similarity([emb], seed_embs))
        divergence = 1 - sim
        degree = G.degree[n]
        
        # === FIX: Handle disconnected nodes ===
        try:
            dist = min(nx.shortest_path_length(G, n, s) for s in seeds if nx.has_path(G, n, s))
        except (nx.NetworkXNoPath, ValueError):
            # If no path exists, assign max distance
            dist = 10
        
        scores[n] = 0.5*divergence + 0.3*dist - 0.2*degree
    
    return scores






# import numpy as np
# from sklearn.metrics.pairwise import cosine_similarity

# def compute_pattern_scores(graph, seed_nodes):
#     """
#     Returns a dict: node -> pattern score
#     Higher score = more likely exception / special case
#     """

#     scores = {}

#     seed_embeddings = [
#         graph.nodes[n]["embedding"] for n in seed_nodes
#     ]

#     for node in graph.nodes:
#         node_emb = graph.nodes[node]["embedding"]

#         # 1. Semantic distance from seeds (exceptions often diverge)
#         sim = np.mean(cosine_similarity(
#             [node_emb], seed_embeddings
#         ))

#         semantic_divergence = 1 - sim

#         # 2. Structural distance (exceptions often appear later)
#         structural_dist = min([
#             len(nx.shortest_path(graph, node, s))
#             for s in seed_nodes
#         ]) if seed_nodes else 0

#         # 3. Connectivity (exceptions less densely connected)
#         degree = graph.degree[node]

#         # Final pattern score (simple, interpretable)
#         score = (
#             0.5 * semantic_divergence +
#             0.3 * structural_dist -
#             0.2 * degree
#         )

#         scores[node] = score

#     return scores
