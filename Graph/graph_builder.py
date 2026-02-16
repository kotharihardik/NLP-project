import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

def build_graph(spans):
    G = nx.Graph()
    texts = [s["text"] for s in spans]
    embs = model.encode(texts)

    for i, s in enumerate(spans):
        G.add_node(
            s["id"],
            text=s["text"],
            page=s["page"],
            emb=embs[i]
        )

    # Structural edges
    for i in range(len(spans) - 1):
        if spans[i]["page"] == spans[i+1]["page"]:
            G.add_edge(spans[i]["id"], spans[i+1]["id"], type="struct")

    # Semantic edges
    sims = cosine_similarity(embs)
    for i in range(len(spans)):
        for j in range(i+1, len(spans)):
            if sims[i][j] > 0.65:  # Changed from 0.75
                G.add_edge(spans[i]["id"], spans[j]["id"], type="sem")

    return G
