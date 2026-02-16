import networkx as nx

class MultiHopSymbolicReasoner:
    def __init__(self, kg):
        self.kg = kg
        
    def multi_hop_reason(self, start_entities, query_type, max_hops=3):
        """
        Traverse graph to find answers through multiple hops
        Uses BFS to explore graph
        """
        visited = set()
        queue = [(entity, 0, [entity]) for entity in start_entities]
        
        answers = []
        
        while queue:
            current, depth, path = queue.pop(0)
            
            if depth > max_hops:
                continue
            
            if current in visited:
                continue
            visited.add(current)
            
            # Check if current node answers the query
            if self._is_answer(current, query_type):
                answers.append({
                    'entity': current,
                    'path': path,
                    'hops': depth,
                    'confidence': self._calculate_confidence(path, depth)
                })
            
            # Expand to neighbors
            if depth < max_hops:
                neighbors = self._get_relevant_neighbors(current, query_type)
                for neighbor, relation in neighbors:
                    if neighbor not in visited:
                        queue.append((neighbor, depth + 1, path + [neighbor]))
        
        # Sort by confidence and path length
        return sorted(answers, key=lambda x: (x['confidence'], -x['hops']), reverse=True)
    
    def _is_answer(self, node, query_type):
        """Check if node is a valid answer"""
        if node not in self.kg.G.nodes:
            return False
        
        node_data = self.kg.G.nodes[node]
        
        if query_type == 'property_query':
            # Answer should be an entity with specific types
            if node_data.get('type') == 'entity':
                return node_data.get('entity_type') in ['DATE', 'TIME', 'CARDINAL', 'MONEY', 'ORG', 'PERSON']
        
        elif query_type == 'temporal_query':
            # Answer should be a date/time entity
            if node_data.get('type') == 'entity':
                return node_data.get('entity_type') in ['DATE', 'TIME']
        
        return True  # General queries accept any node
    
    def _get_relevant_neighbors(self, node, query_type):
        """Get neighbors relevant to query type"""
        if node not in self.kg.G:
            return []
        
        neighbors = []
        
        for neighbor in self.kg.G.neighbors(node):
            edge_data = self.kg.G.get_edge_data(node, neighbor)
            
            if edge_data:
                # Get first edge (in case of multi-edges)
                relation = list(edge_data.values())[0]
                
                if self._is_relevant_relation(relation, query_type):
                    neighbors.append((neighbor, relation))
        
        return neighbors
    
    def _is_relevant_relation(self, relation, query_type):
        """Determine if relation is relevant"""
        relevance_map = {
            'property_query': ['property', 'contains_entity', 'has_value'],
            'temporal_query': ['temporal', 'occurs_on', 'before', 'after'],
            'conditional_query': ['conditional', 'requires', 'implies'],
            'exception_query': ['exception', 'has_exception']
        }
        
        rel_type = relation.get('type', '')
        return rel_type in relevance_map.get(query_type, []) or rel_type == 'sequential'
    
    def _calculate_confidence(self, path, depth):
        """Calculate confidence based on path"""
        # Shorter paths = higher confidence
        base_confidence = 1.0 - (depth * 0.1)
        
        # Check if path goes through important nodes
        for node in path:
            if node in self.kg.entities:
                entity_type = self.kg.entities[node].get('type', '')
                if entity_type in ['DATE', 'TIME', 'CARDINAL', 'MONEY']:
                    base_confidence += 0.1
        
        return min(base_confidence, 1.0)