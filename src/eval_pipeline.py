from google import genai
from google.genai import types
from src.models import EvalScore
import json

class EvalPipeline:
    def __init__(self):
        self.client = genai.Client()
        self.eval_model = "gemini-2.5-flash"

    def evaluate_qa(self, query: str, context: str, generated_answer: str) -> EvalScore:
        prompt = f"""
        You are an expert evaluator assessing the quality of a Retrieval-Augmented Generation (RAG) system.
        Evaluate the generated answer based ONLY on the provided query and context.
        
        Provide a 'relevance_score' (1-5) measuring how directly the answer addresses the target query.
        Provide a 'faithfulness_score' (1-5) measuring if the answer hallucinates or if it's strictly supported by context.
        Provide a brief 'reasoning' string.
        
        Query: {query}
        Raw Context: {context}
        Generated Answer: {generated_answer}
        """
        
        response = self.client.models.generate_content(
            model=self.eval_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=EvalScore,
                temperature=0.0 # Strict determinism for evaluations
            )
        )
        
        try:
            parsed = json.loads(response.text)
            return EvalScore(**parsed)
        except Exception as e:
            raise RuntimeError(f"Error parsing EvalScore JSON: {response.text}")
