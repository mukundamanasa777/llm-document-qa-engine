import requests
import json
import os
import sys

API_URL = "http://localhost:8000/api/v1"

def test_workflow():
    print("=== Testing LLM Document Q&A Engine Workflow ===")
    
    # 1. Create a dummy internal document for testing
    dummy_text = "Acme Innovation Dynamics was founded in 1999 by Dr. Jane Smith in Austin, Texas. It revolutionized the tech sector through its AI-driven scalable logistics solutions. In Q3 2023, the company reported a record revenue flow of $1.5 billion, primarily driven by its new product, the 'Quantum Predictor Algorithm'."
    
    test_filepath = "test_acme_history.txt"
    with open(test_filepath, "w", encoding="utf-8") as f:
        f.write(dummy_text)
        
    try:
        # Note: server needs to be running.
        # Run `uvicorn src.api:app --reload` first.
        
        # 1. Test Upload and Vector Ingestion
        print("\n1. Uploading 'test_acme_history.txt' into Vector Store...")
        with open(test_filepath, "rb") as f:
            resp = requests.post(f"{API_URL}/documents/upload", files={"file": f})
            if resp.status_code == 200:
                print(" -> Success:", resp.json())
            else:
                print(" -> Failed:", resp.text)
                sys.exit(1)
                
        # 2. Test Document Summarization
        print("\n2. Requesting Full Document Summary...")
        with open(test_filepath, "rb") as f:
            resp = requests.post(f"{API_URL}/documents/summarize", files={"file": f})
            if resp.status_code == 200:
                print(" -> Summary:", resp.json().get("summary", "")[:150] + "...")
            else:
                print(" -> Failed:", resp.text)

        # 3. Test Retrieval-Augmented Generation (Q&A)
        print("\n3. Asking analytical query against DB context...")
        query = "Who founded Acme Innovation Dynamics, and what was the record revenue in Q3 2023?"
        q_data = {"query": query, "top_k": 2}
        resp = requests.post(f"{API_URL}/qa/ask", json=q_data)
        
        answer_text = ""
        if resp.status_code == 200:
            qa_res = resp.json()
            answer_text = qa_res.get("answer", "")
            print(" -> AI Answer:\n", json.dumps(qa_res, indent=2))
        else:
             print(" -> Failed:", resp.text)
             sys.exit(1)
             
        # 4. Test LLM-as-a-judge Evaluation
        print("\n4. Triggering Evaluator Pipeline on generated answer...")
        eval_data = {"query": query, "answer": answer_text}
        resp = requests.post(f"{API_URL}/qa/evaluate", data=eval_data)
        if resp.status_code == 200:
             print(" -> Evaluation Breakdown:\n", json.dumps(resp.json(), indent=2))
        else:
             print(" -> Failed Eval:", resp.text)

    except requests.exceptions.ConnectionError:
        print("\nError: Could not connect to API. Please ensure FastAPI server is running concurrently: `uvicorn src.api:app`")
    finally:
        # Cleanup
        if os.path.exists(test_filepath):
            os.remove(test_filepath)
            
if __name__ == "__main__":
    test_workflow()
