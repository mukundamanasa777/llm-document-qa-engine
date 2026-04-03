from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's question about the document.")
    top_k: int = Field(3, description="Number of document chunks to retrieve for context.")

class QAResponse(BaseModel):
    answer: str
    sources: List[str]

class UploadResponse(BaseModel):
    filename: str
    total_chunks: int

class EvalScore(BaseModel):
    relevance_score: int = Field(..., description="Score from 1 to 5 indicating how well the answer addresses the query.")
    faithfulness_score: int = Field(..., description="Score from 1 to 5 indicating if the answer is completely supported by the raw context.")
    reasoning: str
