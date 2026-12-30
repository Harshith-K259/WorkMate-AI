
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "chroma_db"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(name="employee_handbook")

# Get user question
question = input("Ask your question: ")

# Generate question embedding
question_embedding = model.encode([question]).tolist()

# Search ChromaDB
results = collection.query(
    query_embeddings=question_embedding,
    n_results=2
)

# Set provisional distance threshold
DISTANCE_THRESHOLD = 1.2

relevant_results = []

for i in range(len(results["documents"][0])):

    distance = results["distances"][0][i]

    if distance < DISTANCE_THRESHOLD:
        relevant_results.append(i)

# Display relevant results
if not relevant_results:

    print("\nWorkMate AI: I couldn't find relevant information in the handbook.")

else:

    print("\nRelevant handbook information:\n")

    for i in relevant_results:

        print("Page:", results["metadatas"][0][i]["page"])
        print("Distance:", round(results["distances"][0][i], 4))
        print("Content:")
        print(results["documents"][0][i])
        print("-" * 50)
