from fastapi import FastAPI, Query
import requests
import json
import time
import os

print("Starting server...")

# Test Ollama connection first
OLLAMA_URL = "http://localhost:11434/api/generate"


def test_ollama_connection():
    try:
        # Test basic connectivity to Ollama
        test_response = requests.get("http://localhost:11434/api/tags", timeout=5)
        print(f"✅ Ollama is running! Status code: {test_response.status_code}")
        return True
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama. Make sure Ollama is running on localhost:11434")
        return False
    except Exception as e:
        print(f"❌ Error connecting to Ollama: {e}")
        return False


# Test Ollama before starting
ollama_available = test_ollama_connection()

# Initialize the code indexer
indexer = None
try:
    print("Initializing CodeIndexer...")
    from indexer import CodeIndexer

    indexer = CodeIndexer()
    print("Indexing repository...")
    start_time = time.time()
    indexer.index_repo(".")  # Index current directory
    end_time = time.time()
    print(f"Repository indexed successfully in {end_time - start_time:.2f} seconds!")
except Exception as e:
    print(f"❌ Error initializing indexer: {e}")
    import traceback

    traceback.print_exc()
    indexer = None

app = FastAPI()


# Add a catch-all for debugging
@app.get("/ask/{path:path}")
def catch_ask_subpaths(path: str):
    print(f"❌ Received request to /ask/{path} - this endpoint doesn't exist")
    return {"error": f"Endpoint /ask/{path} not found. Use /ask with query parameter instead."}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ollama_available": ollama_available,
        "indexer_ready": indexer is not None,
        "indexed_files": len(indexer.docs) if indexer else 0
    }


@app.get("/ask")
def ask(query: str = Query(..., description="Ask about your codebase")):
    print(f"✅ Received query: '{query}'")

    # Check if indexer is available
    if indexer is None:
        return {"error": "Code indexer is not available"}

    try:
        print("Searching for results...")
        start_time = time.time()
        results = indexer.search(query)
        search_time = time.time() - start_time
        print(f"Found {len(results)} results in {search_time:.2f} seconds")

        # Return search results even without Ollama for testing
        if not ollama_available:
            print("⚠️ Ollama not available, returning search results only")
            return {
                "answer": f"Ollama is not available. Found {len(results)} relevant code snippets for '{query}'",
                "context_files": [r[0] for r in results],
                "snippets": [{"file": r[0], "content": r[1][:300] + "..."} for r in results[:3]]
            }

        # Prepare context for Ollama
        context = "\n\n".join([f"File: {r[0]}\n{r[1][:800]}" for r in results])

        prompt = f"""You are a helpful coding assistant. Answer based on the provided code context.

Context from repository:
{context}

Question: {query}

Please provide a helpful answer based on the code context above."""

        print("Sending request to Ollama...")

        payload = {
            "model": "deepseek-coder-v2",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "num_predict": 500  # Limit response length
            }
        }

        ollama_start = time.time()
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=45,  # Reasonable timeout
            headers={"Content-Type": "application/json"}
        )
        ollama_time = time.time() - ollama_start

        print(f"Ollama response status: {response.status_code} (took {ollama_time:.2f} seconds)")

        if response.status_code == 200:
            try:
                response_data = response.json()
                answer = response_data.get("response", "No response generated")
                return {
                    "answer": answer,
                    "context_files": [r[0] for r in results],
                    "processing_time": {
                        "search": search_time,
                        "ollama": ollama_time
                    }
                }
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
                print(f"Raw response: {response.text[:200]}")
                return {
                    "error": f"Invalid JSON response from Ollama: {str(e)}",
                    "context_files": [r[0] for r in results],
                    "search_results": [{"file": r[0], "content": r[1][:200]} for r in results[:2]]
                }
        else:
            print(f"Ollama error response: {response.text}")
            return {
                "error": f"Ollama returned status {response.status_code}",
                "context_files": [r[0] for r in results],
                "search_results": [{"file": r[0], "content": r[1][:200]} for r in results[:2]]
            }

    except requests.exceptions.Timeout:
        print("Request to Ollama timed out")
        return {
            "error": "Request to Ollama timed out",
            "context_files": [r[0] for r in results] if 'results' in locals() else [],
            "suggestion": "Try a simpler query or check if Ollama is responsive"
        }
    except requests.exceptions.ConnectionError:
        print("Connection error to Ollama")
        return {
            "error": "Cannot connect to Ollama. Make sure Ollama is running on localhost:11434",
            "context_files": [r[0] for r in results] if 'results' in locals() else []
        }
    except Exception as e:
        print(f"Exception occurred: {e}")
        import traceback
        traceback.print_exc()
        return {
            "error": str(e),
            "context_files": [r[0] for r in results] if 'results' in locals() else []
        }


# Add root endpoint for testing
@app.get("/")
def root():
    return {"message": "Code Search API is running", "endpoints": ["/ask", "/health", "/docs"]}