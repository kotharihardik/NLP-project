from Reasoning.multi_hop_symbolic import MultiHopSymbolicReasoner
import re

class SymbolicReasoner:
    def __init__(self, kg):
        self.kg = kg
        self.multi_hop = MultiHopSymbolicReasoner(kg)
        
    def answer_query(self, parsed_query):
        qtype = parsed_query['type']
        
        # Route based on query type
        if qtype == 'property_query':
            return self._property_query(parsed_query)
        elif qtype == 'temporal_query':
            return self._temporal_query(parsed_query)
        elif qtype == 'yes_no_query':
            return self._yes_no_query(parsed_query)
        elif qtype == 'count_query':
            return self._count_query(parsed_query)
        else:
            return self._general_query(parsed_query)
    
    def _find_relevant_spans(self, query_text, top_k=5):
        """
        FULLY GENERALIZED: Find spans most relevant to query using embeddings
        No hardcoded keywords!
        """
        # Get query embedding
        query_emb = self.kg.embedder.encode([query_text])[0]
        
        # Compute similarity with all spans
        span_scores = []
        for span_id, span_data in self.kg.spans.items():
            span_text = span_data['text']
            span_emb = self.kg.embedder.encode([span_text])[0]
            
            from sklearn.metrics.pairwise import cosine_similarity
            score = cosine_similarity([query_emb], [span_emb])[0][0]
            
            span_scores.append((span_id, span_data, score))
        
        # Sort by similarity
        span_scores.sort(key=lambda x: x[2], reverse=True)
        
        return [(sid, sdata) for sid, sdata, score in span_scores[:top_k]]
    
    def _extract_answer_from_span(self, span_text, query_type):
        """
        Extract answer from span based on query type
        Uses NER to find relevant entities
        """
        doc = self.kg.nlp(span_text)
        
        # For yes/no queries, look for negation patterns
        if query_type == 'yes_no_query':
            negation_words = ['no', 'not', 'never', 'neither', 'none', 'without']
            affirmation_words = ['yes', 'will', 'can', 'may', 'allowed', 'permitted']
            
            span_lower = span_text.lower()
            
            has_negation = any(word in span_lower for word in negation_words)
            has_affirmation = any(word in span_lower for word in affirmation_words)
            
            if has_negation:
                return {'answer': 'No', 'explanation': span_text}
            elif has_affirmation:
                return {'answer': 'Yes', 'explanation': span_text}
            else:
                return {'answer': 'Unclear', 'explanation': span_text}
        
        # For property/temporal queries, extract specific entity types
        if query_type in ['property_query', 'temporal_query']:
            # Extract all named entities
            for ent in doc.ents:
                if ent.label_ in ['DATE', 'TIME', 'CARDINAL', 'MONEY', 'PERCENT', 'QUANTITY']:
                    return {'answer': ent.text, 'explanation': span_text}
            
            # Fallback: return the span itself
            return {'answer': span_text, 'explanation': span_text}
        
        return {'answer': span_text, 'explanation': span_text}
    
    def _property_query(self, query):
        """
        FULLY GENERALIZED property query
        """
        raw_query = query.get('raw_query', '')
        trace = [f"🔍 Query: '{raw_query}'"]
        
        # Find most relevant spans using semantic search
        trace.append("🔎 Finding relevant spans using semantic search...")
        relevant_spans = self._find_relevant_spans(raw_query, top_k=3)
        
        if not relevant_spans:
            trace.append("❌ No relevant spans found")
            return {'answer': None, 'confidence': 0.0, 'trace': trace}
        
        # Get best span
        best_span_id, best_span_data = relevant_spans[0]
        trace.append(f"✅ Most relevant span: '{best_span_data['text'][:80]}...'")
        
        # Extract answer from span
        trace.append("📝 Extracting answer from span...")
        result = self._extract_answer_from_span(best_span_data['text'], 'property_query')
        
        trace.append(f"✅ Extracted: '{result['answer']}'")
        
        return {
            'answer': result['answer'],
            'value': result['answer'],
            'source_span': result['explanation'],
            'confidence': 0.85,
            'trace': trace
        }
    
    def _temporal_query(self, query):
        """
        Handle 'When?' questions
        """
        raw_query = query.get('raw_query', '')
        trace = [f"🔍 Temporal query: '{raw_query}'"]
        
        # Find relevant spans
        relevant_spans = self._find_relevant_spans(raw_query, top_k=3)
        
        if not relevant_spans:
            return {'answer': None, 'confidence': 0.0, 'trace': trace + ['❌ No relevant spans']}
        
        # Look for DATE/TIME entities in top spans
        for span_id, span_data in relevant_spans:
            doc = self.kg.nlp(span_data['text'])
            for ent in doc.ents:
                if ent.label_ in ['DATE', 'TIME']:
                    trace.append(f"✅ Found: {ent.text}")
                    return {
                        'answer': ent.text,
                        'time': ent.text,
                        'source_span': span_data['text'],
                        'confidence': 0.95,
                        'trace': trace
                    }
        
        # Fallback
        best_span = relevant_spans[0][1]['text']
        return {
            'answer': best_span,
            'source_span': best_span,
            'confidence': 0.6,
            'trace': trace + ['ℹ️ No explicit DATE/TIME found, returning context']
        }
    
    def _yes_no_query(self, query):
        """
        FULLY GENERALIZED yes/no query handler
        """
        raw_query = query.get('raw_query', '')
        trace = [f"🔍 Yes/No query: '{raw_query}'"]
        
        # Find most relevant spans
        trace.append("🔎 Finding relevant context...")
        relevant_spans = self._find_relevant_spans(raw_query, top_k=3)
        
        if not relevant_spans:
            trace.append("❌ No relevant information found")
            return {
                'answer': 'Unable to determine',
                'confidence': 0.0,
                'trace': trace
            }
        
        # Extract yes/no answer from best span
        best_span_id, best_span_data = relevant_spans[0]
        trace.append(f"✅ Found relevant context: '{best_span_data['text'][:80]}...'")
        
        result = self._extract_answer_from_span(best_span_data['text'], 'yes_no_query')
        trace.append(f"✅ Answer: {result['answer']}")
        
        return {
            'answer': result['answer'],
            'explanation': result['explanation'],
            'source_span': result['explanation'],
            'confidence': 0.85 if result['answer'] in ['Yes', 'No'] else 0.6,
            'trace': trace
        }
    
    def _count_query(self, query):
        """Handle count questions"""
        entities = query.get('entities', [])
        if not entities:
            return {'answer': 0, 'confidence': 0.0, 'trace': ['No entities']}
        
        entity_text = entities[0]['text']
        matches = self.kg.find_entities(entity_text, fuzzy=True)
        
        return {
            'answer': len(matches),
            'entity': entity_text,
            'count': len(matches),
            'confidence': 1.0,
            'trace': [f"Found {len(matches)} instances"]
        }
    
    def _general_query(self, query):
        """Fallback for unclassified queries"""
        raw_query = query.get('raw_query', '')
        trace = [f"🔍 General query: '{raw_query}'"]
        
        relevant_spans = self._find_relevant_spans(raw_query, top_k=1)
        
        if not relevant_spans:
            return {
                'answer': 'Information not found',
                'confidence': 0.0,
                'trace': trace + ['❌ No relevant information']
            }
        
        best_span = relevant_spans[0][1]['text']
        return {
            'answer': best_span,
            'source_span': best_span,
            'confidence': 0.7,
            'trace': trace + [f"✅ Found: '{best_span[:80]}...'"]
        }