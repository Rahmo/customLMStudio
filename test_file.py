import requests
import time


def test_server():
    base_url = "http://localhost:8011"

    print("=== Testing Code Search API ===")

    # Test if server is responding
    try:
        response = requests.get(f"{base_url}/docs", timeout=5)
        print(f"✅ Server is running! Status code: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running or not accessible")
        return False
    except requests.exceptions.Timeout:
        print("❌ Server response timed out")
        return False

    # Test root endpoint
    try:
        print("\nTesting root endpoint...")
        response = requests.get(f"{base_url}/", timeout=5)
        print(f"✅ Root endpoint: {response.json()}")
    except Exception as e:
        print(f"❌ Root endpoint failed: {e}")

    # Test health endpoint
    try:
        print("\nTesting /health endpoint...")
        response = requests.get(f"{base_url}/health", timeout=10)
        health_data = response.json()
        print(f"✅ Health check: {health_data}")

        if not health_data.get("indexer_ready"):
            print("⚠️  Warning: Indexer is not ready")
        if not health_data.get("ollama_available"):
            print("⚠️  Warning: Ollama is not available")

    except Exception as e:
        print(f"❌ Health check failed: {e}")

    # Test the /ask endpoint with a simple query
    try:
        print("\nTesting /ask endpoint...")
        response = requests.get(
            f"{base_url}/ask",
            params={"query": "FastAPI"},
            timeout=30  # Increased timeout
        )
        print(f"✅ Response status: {response.status_code}")

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Found {len(result.get('context_files', []))} relevant files")
            if 'answer' in result:
                print(f"✅ Answer preview: {result['answer'][:100]}...")
            if 'error' in result:
                print(f"⚠️  Response contains error: {result['error']}")
        else:
            print(f"❌ Error response: {response.text[:300]}")

        return response.status_code == 200

    except requests.exceptions.Timeout:
        print("❌ /ask endpoint timed out after 30 seconds")
        return False
    except Exception as e:
        print(f"❌ Error testing /ask endpoint: {e}")
        return False


if __name__ == "__main__":
    success = test_server()
    if success:
        print("\n🎉 All tests passed!")
    else:
        print("\n💥 Some tests failed!")