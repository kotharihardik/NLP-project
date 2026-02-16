class RuleBasedAnswerExtractor:
    def extract_answer(self, reasoning_result):
        """
        Extract final answer from reasoning result
        """
        answer = reasoning_result.get('answer')
        confidence = reasoning_result.get('confidence', 0.0)
        
        if not answer or confidence < 0.3:
            return "Information not found\n\nSource: \"N/A\""
        
        # For yes/no queries, format specially
        if answer in ['Yes', 'No', 'Unclear']:
            explanation = reasoning_result.get('explanation', '')
            source = reasoning_result.get('source_span', 'N/A')
            
            return f"{answer}\n\nExplanation: {explanation}\n\nSource: \"{source}\""
        
        # For other queries
        source = reasoning_result.get('source_span', 'N/A')
        
        if len(answer) > 200:
            # Long answer - summarize
            return f"{answer[:200]}...\n\nSource: \"{source}\""
        else:
            return f"{answer}\n\nSource: \"{source}\""
    
    def _format_property_answer(self, data):
        """Format property query answer"""
        base = f"The {data['entity']} is {data['value']}."
        
        if data.get('conditions'):
            base += f"\n\nConditions: {'; '.join(data['conditions'])}"
        
        if data.get('exceptions'):
            base += f"\n\nExceptions: {'; '.join(data['exceptions'])}"
        
        if data.get('source_span'):
            base += f"\n\nSource: \"{data['source_span']}\""
        
        return base
    
    def _format_temporal_answer(self, data):
        """Format temporal query answer"""
        return f"The {data['event']} is on {data['time']}.\n\nSource: \"{data.get('source_span', '')}\""
    
    def _format_conditional_answer(self, data):
        """Format yes/no query answer"""
        base = f"Answer: {data['answer']}"
        
        if data.get('conditions'):
            base += f"\n\nRequired conditions:\n"
            for i, cond in enumerate(data['conditions'], 1):
                base += f"  {i}. {cond}\n"
        
        if data.get('exceptions'):
            base += f"\nExceptions:\n"
            for i, exc in enumerate(data['exceptions'], 1):
                base += f"  {i}. {exc}\n"
        
        return base
    
    def _format_general_answer(self, data):
        """Generic answer format"""
        answer = data.get('answer', 'No information found')
        
        if isinstance(answer, dict):
            answer = answer.get('text', str(answer))
        
        return f"{answer}\n\nSource: \"{data.get('source_span', 'N/A')}\""