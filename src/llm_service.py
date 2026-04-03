from google import genai
from typing import List, Dict

class LLMService:
    def __init__(self):
        self.client = genai.Client()
        self.model_id = "gemini-2.5-flash"
        
    def summarize_document(self, content: str) -> str:
        prompt = (
            "Provide a comprehensive, intelligently structured summary of the following document. "
            "Highlight the key entities, major assertions, and conclusions.\n\n"
        )
        prompt += content[:150000] # Flash has a massive context window but we truncate for safety
        
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=prompt
        )
        return response.text

    def answer_question(self, query: str, contexts: List[Dict]) -> str:
        if not contexts:
            return "I could not find any relevant information in the uploaded documents to answer your question."
            
        context_str = "\n\n---\n\n".join(
            [f"Source: {c['metadata'].get('source', 'Unknown')} (Chunk {c['metadata'].get('chunk_index', '?')})\n{c['text']}" for c in contexts]
        )
        
        prompt = (
            "You are an AI assistant answering internal productivity queries. "
            "Use ONLY the following retrieved context to answer the user's question accurately. "
            "If the answer is not contained in the context, say 'I don't know based on the provided documents.'\n\n"
            f"Context limits:\n{context_str}\n\n"
            f"Question: {query}"
        )
        
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=prompt
        )
        return response.text
