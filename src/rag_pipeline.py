import uuid
import chromadb
from google import genai
import PyPDF2
from typing import List, Dict

class DocumentProcessor:
    @staticmethod
    def extract_text_from_pdf(filepath: str) -> str:
        text = ""
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        return text

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 300) -> List[str]:
        """Simple character-based overlapping window chunker."""
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = start + chunk_size
            chunks.append(text[start:end])
            start += (chunk_size - overlap)
        return chunks


class RAGPipeline:
    def __init__(self, db_path: str = "./chroma_db"):
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.genai_client = genai.Client()
        self.embedding_model = "text-embedding-004"
        
        self.collection = self.chroma_client.get_or_create_collection(
            name="document_embeddings"
        )

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        response = self.genai_client.models.embed_content(
            model=self.embedding_model,
            contents=texts
        )
        return [emb.values for emb in response.embeddings]

    def ingest_document(self, filename: str, content: str) -> int:
        chunks = DocumentProcessor.chunk_text(content)
        if not chunks:
            return 0
            
        embeddings = self.generate_embeddings(chunks)
        ids = [f"{filename}_{uuid.uuid4().hex[:8]}" for _ in chunks]
        metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]
        
        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
            ids=ids
        )
        return len(chunks)

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict]:
        query_embedding = self.generate_embeddings([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        retrieved = []
        if results and results.get("documents") and len(results["documents"]) > 0:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
            for doc, meta in zip(docs, metas):
                retrieved.append({"text": doc, "metadata": meta})
                
        return retrieved
