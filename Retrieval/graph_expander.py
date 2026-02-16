import networkx as nx
from graph.pattern_analyzer import compute_pattern_scores

def expand(graph, seed_nodes, max_hops=2):
    candidates = set(seed_nodes)

    for seed in seed_nodes:
        neighbors = nx.single_source_shortest_path(
            graph, seed, cutoff=max_hops
        )
        candidates.update(neighbors.keys())

    # ⭐ Level-3 logic emergence
    pattern_scores = compute_pattern_scores(graph, seed_nodes)

    # Rank nodes by pattern score
    ranked = sorted(
        candidates,
        key=lambda n: pattern_scores.get(n, 0),
        reverse=True
    )

    # Select top evidence nodes
    return ranked[:20]
