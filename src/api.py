from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
import pydantic
from typing import Dict, Any

from src.models import QueryRequest, QAResponse, UploadResponse, EvalScore
from src.rag_pipeline import RAGPipeline, DocumentProcessor
from src.llm_service import LLMService
from src.eval_pipeline import EvalPipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM Document Q&A Engine", description="Internal productivity RAG search", version="1.0.0")

try:
    rag_pipe = RAGPipeline()
    llm_service = LLMService()
    eval_pipe = EvalPipeline()
except Exception as e:
    logger.error(f"Failed to dynamically initialize subsystems: {e}")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/v1/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a TXT or PDF document. It will be chunked and indexed into the ChromaDB vector store."""
    if not file.filename.endswith((".txt", ".pdf")):
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")
        
    temp_path = f"temp_{file.filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Extract content
        if file.filename.endswith(".pdf"):
            content = DocumentProcessor.extract_text_from_pdf(temp_path)
        else:
            with open(temp_path, "r", encoding="utf-8") as text_file:
                content = text_file.read()
                
        # Ingest into vector store
        chunks_added = rag_pipe.ingest_document(file.filename, content)
        
        return UploadResponse(filename=file.filename, total_chunks=chunks_added)
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/api/v1/documents/summarize")
async def summarize_document(file: UploadFile = File(...)):
    """Provides a global summary of the whole document dynamically."""
    temp_path = f"temp_sum_{file.filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        if file.filename.endswith(".pdf"):
            content = DocumentProcessor.extract_text_from_pdf(temp_path)
        else:
            with open(temp_path, "r", encoding="utf-8") as text_file:
                content = text_file.read()

        summary = llm_service.summarize_document(content)
        return {"filename": file.filename, "summary": summary}
    finally:
        if os.path.exists(temp_path):
             os.remove(temp_path)

@app.post("/api/v1/qa/ask", response_model=QAResponse)
async def ask_question(request: QueryRequest):
    """Retrieve internal facts and generate an answer dynamically using LLMs."""
    try:
        contexts = rag_pipe.retrieve_context(request.query, top_k=request.top_k)
        answer = llm_service.answer_question(request.query, contexts)
        
        sources = list(set([c["metadata"].get("source", "Unknown") for c in contexts]))
        return QAResponse(answer=answer, sources=sources)
    except Exception as e:
        logger.error(f"QA Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/qa/evaluate", response_model=EvalScore)
async def evaluate_answer(query: str = Form(...), answer: str = Form(...)):
    """Evaluate an answer objectively via the LLM-as-a-judge system dynamically fetching the query context vector."""
    try:
        # Retrieve context for evaluation realistically
        contexts = rag_pipe.retrieve_context(query)
        context_str = "\n".join([c["text"] for c in contexts])
        
        eval_score = eval_pipe.evaluate_qa(query, context_str, answer)
        return eval_score
    except Exception as e:
        logger.error(f"Eval Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
