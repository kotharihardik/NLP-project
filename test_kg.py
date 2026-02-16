from Ingest.pdf_loader import load_pdf
from Ingest.text_cleaner import clean
from Spans.span_builder import build_spans
from Graph.typed_knowledge_graph import TypedKnowledgeGraph

# Load document
pages = load_pdf("data/sample.pdf")
for p in pages:
    p["text"] = clean(p["text"])

# Build spans
spans = build_spans(pages)
print(f"Created {len(spans)} spans\n")

# Build KG
kg = TypedKnowledgeGraph()
kg.build_from_spans(spans)

# Test entity finding
print("\n" + "="*80)
print("TESTING ENTITY SEARCH")
print("="*80)

test_queries = [
    "deadline",
    "deadline of project",
    "project deadline",
    "submission",
]

for query in test_queries:
    matches = kg.find_entities(query, fuzzy=True)
    print(f"\nQuery: '{query}'")
    print(f"Matches: {len(matches)}")
    for eid, entity in matches[:3]:
        print(f"  - {entity['text']} ({entity['type']})")