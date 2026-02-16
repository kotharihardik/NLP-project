from Graph.pattern_analyzer import pattern_scores

def reason(G, seeds, top_k=20):
    """
    Emergent reasoning: select nodes based on pattern scores
    PLUS always include the original seed nodes
    """
    scores = pattern_scores(G, seeds)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    # Take top_k nodes
    selected = [n for n, _ in ranked[:top_k]]
    
    # Ensure all seed nodes are included (they might not be in top_k due to low pattern score)
    for seed in seeds:
        if seed not in selected:
            selected.append(seed)
    
    return selected
