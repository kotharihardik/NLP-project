def build(query, context, lang):
    return f"""
Answer ONLY from the context.
If not found, say "Not mentioned".

Context:
{context}

Question:
{query}

Answer in {lang}.
"""
