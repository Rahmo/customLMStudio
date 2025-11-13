# indexer.py
from sentence_transformers import SentenceTransformer
import os

class CodeIndexer:
    def __init__(self, model_name="BAAI/bge-small-en"):
        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)
        self.docs = []
        self.embeddings = None

    def index_repo(self, root_dir="."):
        code_snippets = []
        file_paths = []

        for root, _, files in os.walk(root_dir):
            for f in files:
                if f.endswith((".py", ".js", ".vue", ".ts")):
                    try:
                        path = os.path.join(root, f)
                        with open(path, "r", encoding="utf-8") as file:
                            text = file.read()
                            code_snippets.append(text)
                            file_paths.append(path)
                    except Exception as e:
                        print("Error reading:", path, e)

        print(f"Indexing {len(code_snippets)} files...")
        self.embeddings = self.model.encode(code_snippets, normalize_embeddings=True)
        self.docs = list(zip(file_paths, code_snippets))
        print("Done indexing.")

    def search(self, query, top_k=3):
        query_emb = self.model.encode([query], normalize_embeddings=True)
        scores = (self.embeddings @ query_emb.T).squeeze(1)
        top_idx = scores.argsort()[-top_k:][::-1]
        results = [self.docs[i] for i in top_idx]
        return results
