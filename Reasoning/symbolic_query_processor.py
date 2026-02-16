import re
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SymbolicQueryProcessor:
    """
    3-Layer Query Understanding System:
    Layer 1: Pattern Matching (fast, common questions)
    Layer 2: Semantic Parsing (robust, any structure)
    Layer 3: Embedding Fallback (handles edge cases)
    """
    
    def __init__(self):
        # Load spaCy for semantic parsing
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model...")
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load sentence transformer for fallback
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Layer 1: Common question patterns
        self.query_patterns = {
            'what_is': [
                r'^what is (the |a )?(.*?)\??$',
                r'^what\'s (the |a )?(.*?)\??$',
                r'^what are (the )?(.*?)\??$',
            ],
            'when': [
                r'^when (is|was|will be|are) (the )?(.*?)\??$',
                r'^when (do|does|did) (.*?) (.*?)\??$',
                r'^when can (I|we|one) (.*?)\??$',
            ],
            'who': [
                r'^who (is|can|should|must) (.*?)\??$',
                r'^who (needs to|has to) (.*?)\??$',
            ],
            'how_many': [
                r'^how many (.*?)\??$',
                r'^how much (.*?)\??$',
            ],
            'can': [
                r'^can (I|we|one|you) (.*?)\??$',
                r'^am I allowed to (.*?)\??$',
                r'^is it possible to (.*?)\??$',
                r'^are we allowed to (.*?)\??$',
            ],
            'where': [
                r'^where (is|can|should) (.*?)\??$',
                r'^where (do|does) (.*?) (.*?)\??$',
            ],
            'how': [
                r'^how (do|does|can) (I|we|one) (.*?)\??$',
                r'^how to (.*?)\??$',
            ],
            'yes_no': [
                r'^(is|are|do|does|can|will|should) (.*?)\??$',
            ]
        }
        
        # Layer 3: Known question templates for embedding matching
        self.template_questions = [
            ("What is the deadline?", {'type': 'property_query', 'entity': 'deadline', 'property': 'value'}),
            ("When is the deadline?", {'type': 'temporal_query', 'entity': 'deadline', 'property': 'time'}),
            ("When can I submit?", {'type': 'temporal_query', 'entity': 'submission', 'property': 'time'}),
            ("Can I submit after deadline?", {'type': 'yes_no_query', 'action': 'submit', 'constraint': 'after deadline'}),
            ("Who should submit?", {'type': 'actor_query', 'action': 'submit'}),
            ("How many submissions allowed?", {'type': 'count_query', 'entity': 'submissions'}),
            ("Where do I submit?", {'type': 'location_query', 'action': 'submit'}),
            ("How do I submit?", {'type': 'process_query', 'action': 'submit'}),
            ("What are the requirements?", {'type': 'property_query', 'entity': 'requirements', 'property': 'list'}),
            ("Is extension possible?", {'type': 'yes_no_query', 'entity': 'extension', 'property': 'possibility'}),
        ]
        
        # Precompute embeddings for templates
        self.template_embeddings = self.embedder.encode([q[0] for q in self.template_questions])
    
    def parse_query(self, query):
        """
        Main entry point - parse query using 3-layer approach
        
        Args:
            query (str): Natural language question
            
        Returns:
            dict: Structured query representation
        """
        query_clean = query.strip().lower()
        
        # LAYER 1: Try pattern matching first (fastest)
        structured = self._pattern_match(query_clean)
        if structured:
            structured['method'] = 'pattern_match'
            structured['raw_query'] = query
            return structured
        
        # LAYER 2: Semantic understanding via NLP (most robust)
        structured = self._semantic_parse(query)
        if structured and structured.get('entities'):
            structured['method'] = 'semantic_parse'
            structured['raw_query'] = query
            return structured
        
        # LAYER 3: Fallback - embedding similarity (handles edge cases)
        structured = self._embedding_fallback(query)
        structured['method'] = 'embedding_fallback'
        structured['raw_query'] = query
        return structured
    
    # ==================== LAYER 1: PATTERN MATCHING ====================
    
    def _pattern_match(self, query):
        """Try to match query against common patterns"""
        for qtype, patterns in self.query_patterns.items():
            for pattern in patterns:
                match = re.match(pattern, query, re.IGNORECASE)
                if match:
                    return self._build_query_structure(qtype, match)
        return None
    
    def _build_query_structure(self, qtype, match):
        """Build structured query from pattern match"""
        
        if qtype == 'what_is':
            entity = match.group(2) if match.lastindex >= 2 else match.group(1)
            return {
                'type': 'property_query',
                'entities': [{'text': entity, 'type': 'CONCEPT', 'role': 'subject'}],
                'property': 'definition_or_value'
            }
        
        elif qtype == 'when':
            event = match.group(3) if match.lastindex >= 3 else match.group(2)
            return {
                'type': 'temporal_query',
                'entities': [{'text': event, 'type': 'EVENT', 'role': 'subject'}],
                'property': 'time_or_date'
            }
        
        elif qtype == 'who':
            action = match.group(2)
            return {
                'type': 'actor_query',
                'entities': [{'text': action, 'type': 'ACTION', 'role': 'action'}],
                'property': 'actor'
            }
        
        elif qtype == 'how_many':
            entity = match.group(1)
            return {
                'type': 'count_query',
                'entities': [{'text': entity, 'type': 'CONCEPT', 'role': 'subject'}],
                'property': 'count'
            }
        
        elif qtype == 'can':
            actor = match.group(1)
            action = match.group(2)
            return {
                'type': 'yes_no_query',
                'actor': actor,
                'action': action,
                'entities': [{'text': action, 'type': 'ACTION', 'role': 'action'}],
                'constraints': []
            }
        
        elif qtype == 'where':
            subject = match.group(2) if match.lastindex >= 2 else match.group(1)
            return {
                'type': 'location_query',
                'entities': [{'text': subject, 'type': 'CONCEPT', 'role': 'subject'}],
                'property': 'location'
            }
        
        elif qtype == 'how':
            if match.lastindex >= 3:
                action = match.group(3)
            elif match.lastindex >= 1:
                action = match.group(1)
            else:
                action = 'unknown'
            return {
                'type': 'process_query',
                'entities': [{'text': action, 'type': 'ACTION', 'role': 'action'}],
                'property': 'process'
            }
        
        elif qtype == 'yes_no':
            subject = match.group(2)
            return {
                'type': 'yes_no_query',
                'entities': [{'text': subject, 'type': 'CONCEPT', 'role': 'subject'}],
                'constraints': []
            }
        
        return None
    
    # ==================== LAYER 2: SEMANTIC PARSING ====================
    
    def _semantic_parse(self, query):
        """Parse query using spaCy NLP"""
        doc = self.nlp(query)
        
        # Identify question type from linguistic structure
        qtype = self._identify_question_type(doc)
        
        # Extract key components
        entities = self._extract_entities(doc)
        relations = self._extract_relations(doc)
        constraints = self._extract_constraints(doc)
        
        return {
            'type': qtype,
            'entities': entities,
            'relations': relations,
            'constraints': constraints
        }
    
    def _identify_question_type(self, doc):
        """Identify query type from linguistic structure"""
        # Get question word (WH-word or auxiliary verb)
        question_word = None
        for token in doc:
            if token.tag_ in ['WDT', 'WP', 'WP$', 'WRB']:  # WH-words
                question_word = token.text.lower()
                break
        
        # Get root verb
        root_verb = None
        for token in doc:
            if token.dep_ == 'ROOT':
                root_verb = token
                break
        
        if not root_verb:
            return 'general_query'
        
        # Classify based on question word + verb
        if question_word == 'what':
            if root_verb.lemma_ in ['happen', 'occur']:
                return 'consequence_query'
            else:
                return 'property_query'
        
        elif question_word == 'when':
            return 'temporal_query'
        
        elif question_word == 'who':
            return 'actor_query'
        
        elif question_word == 'where':
            return 'location_query'
        
        elif question_word == 'how':
            # Check next word
            if token.i + 1 < len(doc):
                next_word = doc[token.i + 1].text.lower()
                if next_word in ['many', 'much']:
                    return 'count_query'
                elif next_word == 'to':
                    return 'process_query'
            return 'method_query'
        
        elif question_word == 'why':
            return 'reason_query'
        
        elif root_verb.tag_ in ['VBZ', 'VBP', 'MD', 'VB']:  # Yes/No questions
            return 'yes_no_query'
        
        else:
            return 'general_query'
    
    def _extract_entities(self, doc):
        """Extract entities from query using NER + noun chunks"""
        entities = []
        
        # Named entities
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'type': ent.label_,
                'role': 'named_entity'
            })
        
        # Important noun phrases
        for chunk in doc.noun_chunks:
            if chunk.root.dep_ in ['nsubj', 'dobj', 'pobj', 'attr']:
                # Avoid duplicates
                if not any(e['text'].lower() == chunk.text.lower() for e in entities):
                    entities.append({
                        'text': chunk.text,
                        'type': 'CONCEPT',
                        'role': chunk.root.dep_
                    })
        
        return entities
    
    def _extract_relations(self, doc):
        """Extract relationships from dependency parse"""
        relations = []
        
        for token in doc:
            if token.pos_ == 'VERB':
                # Find subject and object
                subjects = [child for child in token.children if child.dep_ in ['nsubj', 'nsubjpass']]
                objects = [child for child in token.children if child.dep_ in ['dobj', 'pobj', 'attr']]
                
                for subj in subjects:
                    for obj in objects:
                        relations.append({
                            'subject': subj.text,
                            'predicate': token.text,
                            'object': obj.text
                        })
        
        return relations
    
    def _extract_constraints(self, doc):
        """Extract conditions, time constraints, etc."""
        constraints = []
        
        # Conditional words
        conditional_words = ['if', 'when', 'unless', 'provided', 'given']
        for token in doc:
            if token.text.lower() in conditional_words:
                # Extract the condition clause
                condition_tokens = list(token.subtree)
                constraint_text = ' '.join([t.text for t in condition_tokens])
                constraints.append({
                    'type': 'condition',
                    'text': constraint_text
                })
        
        # Time expressions
        for ent in doc.ents:
            if ent.label_ in ['DATE', 'TIME']:
                constraints.append({
                    'type': 'temporal',
                    'text': ent.text
                })
        
        return constraints
    
    # ==================== LAYER 3: EMBEDDING FALLBACK ====================
    
    def _embedding_fallback(self, query):
        """Find similar known questions using embeddings"""
        query_emb = self.embedder.encode([query])[0]
        
        # Calculate similarities with templates
        similarities = cosine_similarity([query_emb], self.template_embeddings)[0]
        
        # Find best match
        best_idx = similarities.argmax()
        best_score = similarities[best_idx]
        
        if best_score > 0.6:  # Threshold for similarity
            # Get template structure
            template_text, template_structure = self.template_questions[best_idx]
            
            # Extract entities from input query to replace template entities
            doc = self.nlp(query)
            input_entities = []
            
            # Get entities from NER
            for ent in doc.ents:
                input_entities.append({
                    'text': ent.text,
                    'type': ent.label_,
                    'role': 'named_entity'
                })
            
            # Get noun chunks as backup
            if not input_entities:
                for chunk in doc.noun_chunks:
                    input_entities.append({
                        'text': chunk.text,
                        'type': 'CONCEPT',
                        'role': chunk.root.dep_
                    })
            
            # Create generalized structure
            generalized = template_structure.copy()
            generalized['entities'] = input_entities
            generalized['similarity_score'] = float(best_score)
            generalized['matched_template'] = template_text
            
            return generalized
        
        # Absolute fallback - general query with extracted entities
        doc = self.nlp(query)
        entities = []
        for ent in doc.ents:
            entities.append({'text': ent.text, 'type': ent.label_, 'role': 'entity'})
        for chunk in doc.noun_chunks:
            if not any(e['text'].lower() == chunk.text.lower() for e in entities):
                entities.append({'text': chunk.text, 'type': 'CONCEPT', 'role': 'noun_chunk'})
        
        return {
            'type': 'general_query',
            'entities': entities,
            'relations': [],
            'constraints': []
        }


# ==================== USAGE EXAMPLE ====================

if __name__ == "__main__":
    processor = SymbolicQueryProcessor()
    
    test_queries = [
        "What is the deadline?",
        "When can I submit?",
        "Tell me about submission rules",
        "Deadline kya hai?",
        "Can I submit after the deadline if I have emergency?",
        "How many people should submit?",
    ]
    
    print("="*80)
    print("TESTING SYMBOLIC QUERY PROCESSOR")
    print("="*80 + "\n")
    
    for query in test_queries:
        print(f"Query: {query}")
        result = processor.parse_query(query)
        print(f"Type: {result['type']}")
        print(f"Method: {result['method']}")
        print(f"Entities: {[e['text'] for e in result.get('entities', [])]}")
        print("-"*80 + "\n")