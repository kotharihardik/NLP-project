from sklearn.metrics.pairwise import cosine_similarity

def retrieve(G, query_emb, k=10):
    scores = []
    for n, d in G.nodes(data=True):
        sim = cosine_similarity([query_emb], [d["emb"]])[0][0]
        scores.append((n, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [n for n,_ in scores[:k]]
