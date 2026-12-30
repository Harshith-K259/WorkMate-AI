
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# 1. Find the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 2. Load handbook chunks
chunks_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "handbook_chunks.json"
)

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)


# 3. Extract text from each chunk
documents = [chunk["text"] for chunk in chunks]


# 4. Define common words to ignore
STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "in",
    "to", "for", "and", "or", "do", "does", "how",
    "can", "i", "my", "company", "policy"
}


# 5. Tokenize text
def tokenize(text):
    text = text.lower()

    # Expand MFA abbreviation
    text = re.sub(
        r"\bmfa\b",
        "multi factor authentication",
        text
    )

    words = re.findall(r"\b\w+\b", text)

    # Remove common words
    words = [
        word for word in words
        if word not in STOPWORDS
    ]

    return words


# 6. Prepare handbook documents for BM25
tokenized_documents = [
    tokenize(document)
    for document in documents
]


# 7. Create the BM25 search model
bm25 = BM25Okapi(tokenized_documents)


# 8. Ask the user a question
query = input("Enter your keyword search question: ")

# 9. Tokenize the question
tokenized_query = tokenize(query)


# 10. Calculate BM25 scores
scores = bm25.get_scores(tokenized_query)


# 11. Select the top 3 results
top_indices = scores.argsort()[::-1][:3]


# 12. Display search results
print("\nBM25 Search Results:\n")

for index in top_indices:
    print(f"Page: {chunks[index]['page']}")
    print(f"BM25 Score: {scores[index]:.4f}")
    print(f"Content: {chunks[index]['text'][:400]}")
    print("-" * 60)
