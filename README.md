# LLM-Powered Document Summarization and Q&A Engine

A robust Retrieval-Augmented Generation (RAG) system utilizing **ChromaDB**, **Google Gemini**, and **FastAPI** to ingest long documents, chunk them via semantic boundaries, and serve summarization and contextual question-answering APIs. It includes an automated LLM-as-a-judge evaluation pipeline.

## Features Let's
- **Vector Retrieval**: Local embedded vector database using `ChromaDB`.
- **Intelligent Summarization & Q&A**: Employs `google-genai` integration parameters.
- **Evaluation Pipelines**: Automatic scoring module judging response relevance and faithfulness.
- **FastAPI Endpoints**: Production-ready API documentation (`http://localhost:8000/docs`).

## Quick Setup (Local Development)

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd llm_document_qa_engine
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

3. **Environment Setup:**
   Configure your Gemini API key in an `.env` file copied from `.env.example`.
   ```bash
   cp .env.example .env
   ```

4. **Run the API server:**
   ```bash
   uvicorn src.api:app --reload
   ```

## Repository Structure
- `src/rag_pipeline.py`: Document ingestion, chunking algorithms, mapping to ChromaDB vector store.
- `src/llm_service.py`: Generative service answering queries based selectively on retrieved vector chunks.
- `src/eval_pipeline.py`: Standalone subsystem evaluating contextual QA generation.
- `src/api.py`: FastAPI endpoints serving `POST /upload`, `POST /summarize`, `POST /ask`.
