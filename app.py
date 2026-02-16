import sys
import os
import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from Ingest.pdf_loader import load_pdf
from Ingest.text_cleaner import clean
from Spans.span_builder import build_spans
from Graph.graph_builder import build_graph
from sentence_transformers import SentenceTransformer

from Reasoning.emergent_reasoner import reason
from Generation.prompt_builder import build
from Generation.llm_generator import generate

model = SentenceTransformer("all-MiniLM-L6-v2")

pages = load_pdf("data/sample.pdf")
for p in pages:
    p["text"] = clean(p["text"])

spans = build_spans(pages)
G = build_graph(spans)

# === DEBUG: Show document content ===
print(f"✅ Loaded {len(pages)} pages, {len(spans)} sentences, {len(G.nodes)} graph nodes\n")

query = "what is the deadline of this assignment?"
q_emb = model.encode([query])[0]

# === FIX: Use cosine_similarity instead of model.similarity ===
seeds = sorted(G.nodes, key=lambda n:
               cosine_similarity([G.nodes[n]["emb"]], [q_emb])[0][0],
               reverse=True)[:10]  # Increased from 5 to 10

# === DEBUG: Show top seeds ===
print("🔍 Top 10 matching sentences:")
for i, seed in enumerate(seeds[:10], 1):
    score = cosine_similarity([G.nodes[seed]["emb"]], [q_emb])[0][0]
    print(f"{i}. [{score:.3f}] {G.nodes[seed]['text'][:150]}...\n")

evidence_nodes = reason(G, seeds)

# === DEBUG: Show evidence nodes ===
print(f"\n📊 Evidence nodes selected: {len(evidence_nodes)}")
print("Evidence sentences:")
for i, node in enumerate(evidence_nodes[:5], 1):
    print(f"{i}. {G.nodes[node]['text'][:150]}...\n")

context = "\n".join(G.nodes[n]["text"] for n in evidence_nodes)

prompt = build(query, context, "hinglish")

print("\n" + "="*80)
print("PROMPT:")
print("="*80)
print(prompt)
print("="*80 + "\n")

answer = generate(prompt)

print("✅ FINAL ANSWER:")
print("="*80)
print(answer)
print("="*80)