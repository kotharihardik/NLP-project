import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Ingest.pdf_loader import load_pdf
from Ingest.text_cleaner import clean
from Spans.span_builder import build_spans
from Graph.typed_knowledge_graph import TypedKnowledgeGraph
from Reasoning.symbolic_query_processor import SymbolicQueryProcessor
from Reasoning.symbolic_reasoner import SymbolicReasoner
from Generation.rule_based_extractor import RuleBasedAnswerExtractor

def main():
    print("="*80)
    print("SYMBOLIC DOCUMENT QA SYSTEM (NO RAG)")
    print("="*80 + "\n")
    
    # ============== STEP 1: Load Document ==============
    print("📄 Loading document...")
    pages = load_pdf("data/sample.pdf")
    
    for p in pages:
        p["text"] = clean(p["text"])
    
    print(f"✅ Loaded {len(pages)} pages\n")
    
    # ============== STEP 2: Build Spans ==============
    print("✂️  Building spans...")
    spans = build_spans(pages)
    print(f"✅ Created {len(spans)} sentence spans\n")
    
    # ============== STEP 3: Build Knowledge Graph ==============
    print("🕸️  Building Knowledge Graph...")
    kg = TypedKnowledgeGraph()
    kg.build_from_spans(spans)
    
    print(f"✅ Knowledge Graph Stats:")
    print(f"   - Entities: {len(kg.entities)}")
    print(f"   - Relations: {len(kg.relations)}")
    print(f"   - Graph nodes: {kg.G.number_of_nodes()}")
    print(f"   - Graph edges: {kg.G.number_of_edges()}\n")
    
    # ============== STEP 4: Initialize Reasoner ==============
    print("🤖 Initializing AI components...")
    query_processor = SymbolicQueryProcessor()
    reasoner = SymbolicReasoner(kg)
    extractor = RuleBasedAnswerExtractor()
    print("✅ System ready!\n")
    
    # ============== STEP 5: Interactive Q&A Loop ==============
    print("="*80)
    print("READY FOR QUESTIONS (type 'quit' to exit)")
    print("="*80 + "\n")
    
    while True:
        query = input("❓ Question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not query:
            continue
        
        print("\n" + "─"*80)
        
        # Parse query
        print("🔍 Parsing query...")
        parsed_query = query_processor.parse_query(query)
        print(f"   Query Type: {parsed_query['type']}")
        print(f"   Method: {parsed_query['method']}")
        print(f"   Entities: {[e['text'] for e in parsed_query.get('entities', [])]}\n")
        
        # Reason
        print("🧠 Reasoning...")
        reasoning_result = reasoner.answer_query(parsed_query)
        
        # Extract answer
        print("📝 Extracting answer...\n")
        answer = extractor.extract_answer(reasoning_result)
        
        # Display results
        print("="*80)
        print("📌 ANSWER:")
        print("="*80)
        print(answer)
        print("\n" + "="*80)
        print("🔎 REASONING TRACE:")
        print("="*80)
        
        if reasoning_result.get('trace'):
            for i, step in enumerate(reasoning_result['trace'], 1):
                print(f"{i}. {step}")
        else:
            print("(No detailed trace available)")
        
        print("\n" + "="*80)
        print(f"💯 Confidence: {reasoning_result.get('confidence', 0.0):.2f}")
        print("="*80 + "\n\n")

if __name__ == "__main__":
    main()