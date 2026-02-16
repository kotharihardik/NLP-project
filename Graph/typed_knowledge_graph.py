import networkx as nx
import spacy
import re
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class TypedKnowledgeGraph:
    def __init__(self):
        self.G = nx.MultiDiGraph()
        self.entities = {}
        self.relations = []
        self.spans = {}
        
        # Load spaCy
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load embeddings model
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Entity index
        self.entity_index = defaultdict(list)
        self.entity_embeddings = {}
        
    def build_from_spans(self, spans):
        """Build KG from spans"""
        print(f"Building KG from {len(spans)} spans...")
        
        # Store spans
        for span in spans:
            self.spans[span['id']] = span
            self.G.add_node(span['id'], text=span['text'], type='span', page=span['page'])
        
        # Extract
        self._extract_entities(spans)
        self._extract_relations(spans)
        self._add_structural_edges(spans)
        
        # Compute embeddings
        self._compute_entity_embeddings()
        
        print(f"✅ Extracted {len(self.entities)} entities")
        print(f"✅ Extracted {len(self.relations)} relations")
        
    def _extract_entities(self, spans):
        """Extract entities"""
        entity_id_counter = 0
        
        for span in spans:
            doc = self.nlp(span['text'])
            
            # Named entities
            for ent in doc.ents:
                entity_id = f"E{entity_id_counter}"
                entity_id_counter += 1
                
                entity_text = ent.text.strip()
                
                self.entities[entity_id] = {
                    'text': entity_text,
                    'type': ent.label_,
                    'span_id': span['id'],
                    'mentions': [span['id']],
                    'importance': 0.9
                }
                
                self.entity_index[entity_text.lower()].append(entity_id)
                self.G.add_node(entity_id, text=entity_text, type='entity', entity_type=ent.label_)
                self.G.add_edge(span['id'], entity_id, type='contains_entity')
            
            # Noun chunks
            for chunk in doc.noun_chunks:
                chunk_text = chunk.text.strip()
                chunk_lower = chunk_text.lower()
                
                if any(chunk_lower == ent.text.lower() for ent in doc.ents):
                    continue
                
                if len(chunk_text) < 3 or chunk_lower in ['the', 'a', 'an', 'this', 'that', 'it']:
                    continue
                
                entity_id = f"E{entity_id_counter}"
                entity_id_counter += 1
                
                importance = 0.5
                if chunk.root.dep_ in ['nsubj', 'dobj']:
                    importance += 0.2
                if len(chunk_text.split()) > 2:
                    importance += 0.1
                
                self.entities[entity_id] = {
                    'text': chunk_text,
                    'type': 'CONCEPT',
                    'span_id': span['id'],
                    'mentions': [span['id']],
                    'importance': importance
                }
                
                self.entity_index[chunk_lower].append(entity_id)
                for token in chunk:
                    if token.pos_ in ['NOUN', 'PROPN'] and len(token.text) > 2:
                        self.entity_index[token.text.lower()].append(entity_id)
                
                self.G.add_node(entity_id, text=chunk_text, type='entity', entity_type='CONCEPT')
                self.G.add_edge(span['id'], entity_id, type='contains_entity')
    
    def _compute_entity_embeddings(self):
        """Compute embeddings"""
        print("Computing entity embeddings...")
        entity_texts = [self.entities[eid]['text'] for eid in self.entities]
        embeddings = self.embedder.encode(entity_texts, show_progress_bar=False)
        
        for eid, emb in zip(self.entities.keys(), embeddings):
            self.entity_embeddings[eid] = emb
    
    def _extract_relations(self, spans):
        """Extract relations"""
        for span in spans:
            doc = self.nlp(span['text'])
            
            for token in doc:
                if token.dep_ == 'nsubj' and token.head.pos_ == 'VERB':
                    for child in token.head.children:
                        if child.dep_ in ['attr', 'dobj', 'pobj']:
                            self._add_relation(token.text, token.head.text, child.text, 'property', span['id'])
    
    def _add_relation(self, subject, predicate, obj, rel_type, span_id):
        """Add relation"""
        rel_id = f"R{len(self.relations)}"
        relation = {
            'id': rel_id,
            'subject': subject,
            'predicate': predicate,
            'object': obj,
            'type': rel_type,
            'span_id': span_id
        }
        self.relations.append(relation)
        self.G.add_edge(subject, obj, key=rel_id, relation=predicate, type=rel_type, span_id=span_id)
    
    def _add_structural_edges(self, spans):
        """Connect adjacent spans"""
        for i in range(len(spans) - 1):
            if spans[i]['page'] == spans[i+1]['page']:
                self.G.add_edge(spans[i]['id'], spans[i+1]['id'], type='sequential')
    
    # ========== SEARCH METHODS ==========
    
    def find_entities_semantic(self, query_text, top_k=5, threshold=0.5):
        """Find entities using semantic similarity"""
        query_emb = self.embedder.encode([query_text])[0]
        
        similarities = []
        for eid, entity in self.entities.items():
            if eid not in self.entity_embeddings:
                continue
            
            entity_emb = self.entity_embeddings[eid]
            sim = cosine_similarity([query_emb], [entity_emb])[0][0]
            
            importance = entity.get('importance', 0.5)
            boosted_sim = sim * importance
            
            similarities.append((eid, entity, boosted_sim))
        
        similarities.sort(key=lambda x: x[2], reverse=True)
        results = [(eid, entity) for eid, entity, sim in similarities if sim >= threshold]
        
        return results[:top_k]
    
    def find_entities(self, entity_text, fuzzy=True):
        """Hybrid search"""
        keyword_matches = self._keyword_search(entity_text, fuzzy)
        
        if len(keyword_matches) < 3:
            semantic_matches = self.find_entities_semantic(entity_text, top_k=5, threshold=0.6)
            seen = {eid for eid, _ in keyword_matches}
            for eid, entity in semantic_matches:
                if eid not in seen:
                    keyword_matches.append((eid, entity))
                    seen.add(eid)
        
        return keyword_matches
    
    def _keyword_search(self, entity_text, fuzzy):
        """Keyword search"""
        matches = []
        query_lower = entity_text.strip().lower()
        query_words = set(query_lower.split())
        
        if not fuzzy:
            if query_lower in self.entity_index:
                for eid in self.entity_index[query_lower]:
                    matches.append((eid, self.entities[eid]))
        else:
            for text_key, entity_ids in self.entity_index.items():
                text_words = set(text_key.split())
                
                if query_lower == text_key or query_lower in text_key or text_key in query_lower:
                    for eid in entity_ids:
                        matches.append((eid, self.entities[eid]))
                    continue
                
                overlap = query_words & text_words
                if overlap:
                    for eid in entity_ids:
                        matches.append((eid, self.entities[eid]))
        
        seen = set()
        unique = []
        for eid, entity in matches:
            if eid not in seen:
                seen.add(eid)
                unique.append((eid, entity))
        
        unique.sort(key=lambda x: x[1].get('importance', 0.5), reverse=True)
        return unique
    
    def get_context_around_entity(self, entity_id, window=2):
        """Get context spans around entity"""
        if entity_id not in self.entities:
            return []
        
        entity_span_id = self.entities[entity_id]['span_id']
        context_spans = [self.spans[entity_span_id]]
        
        span_ids = sorted(self.spans.keys())
        current_idx = span_ids.index(entity_span_id)
        
        for i in range(max(0, current_idx - window), min(len(span_ids), current_idx + window + 1)):
            if span_ids[i] != entity_span_id:
                context_spans.append(self.spans[span_ids[i]])
        
        return context_spans
    
    def get_connected_entities(self, entity_id, relation_types=None, max_hops=2):
        """Get connected entities"""
        connected = []
        try:
            for target in nx.single_source_shortest_path_length(self.G, entity_id, cutoff=max_hops):
                if target != entity_id:
                    node_data = self.G.nodes.get(target, {})
                    if node_data.get('type') == 'entity':
                        connected.append((target, self.entities.get(target, {})))
        except:
            pass
        return connected
    
    def find_relations_by_type(self, rel_type):
        """Find relations by type"""
        return [r for r in self.relations if r['type'] == rel_type]
    
    def get_span_text(self, span_id):
        """Get span text"""
        return self.spans.get(span_id, {}).get('text', '')