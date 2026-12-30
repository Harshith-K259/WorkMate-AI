
import re
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "employee_handbook.txt"
OUTPUT_JSON = BASE_DIR / "data" / "processed" / "handbook_chunks.json"
OUTPUT_EMBEDDINGS = BASE_DIR / "data" / "processed" / "handbook_embeddings.npy"

CHUNK_SIZE = 500

# Read handbook
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    text = file.read()

# Separate pages
pages = re.split(r"--- Page (\d+) ---", text)

chunks = []
chunk_number = 1

for i in range(1, len(pages), 2):

    page_number = int(pages[i])
    page_text = pages[i + 1].strip()

    # Extract paragraphs and normalize line breaks
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in page_text.split("\n\n")
        if p.strip()
    ]

    sentences = []

    for paragraph in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+", paragraph)

        for part in parts:
            part = part.strip()

            if not part:
                continue

            # Split unusually long sentences at word boundaries
            if len(part) > CHUNK_SIZE:
                words = part.split()
                current_part = ""

                for word in words:
                    if current_part and len(current_part) + len(word) + 1 > CHUNK_SIZE:
                        sentences.append(current_part)
                        current_part = word
                    else:
                        current_part += (" " if current_part else "") + word

                if current_part:
                    sentences.append(current_part)
            else:
                sentences.append(part)

    current_sentences = []

    for sentence in sentences:

        candidate = " ".join(current_sentences + [sentence])

        if current_sentences and len(candidate) > CHUNK_SIZE:

            # Save the current chunk
            chunk_text = " ".join(current_sentences)

            chunks.append({
                "id": f"chunk_{chunk_number}",
                "page": page_number,
                "text": chunk_text
            })

            chunk_number += 1

            # Keep the last complete sentence as overlap
            current_sentences = [current_sentences[-1], sentence]

        else:
            current_sentences.append(sentence)

    # Save remaining sentences
    if current_sentences:
        chunks.append({
            "id": f"chunk_{chunk_number}",
            "page": page_number,
            "text": " ".join(current_sentences)
        })

        chunk_number += 1

# Generate embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts)

# Save chunks
with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

# Save embeddings
np.save(OUTPUT_EMBEDDINGS, embeddings)

print("\nSentence-aware chunking completed!")
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

for chunk in chunks:
    print("\nID:", chunk["id"])
    print("Page:", chunk["page"])
    print("Length:", len(chunk["text"]))
    print("Content:", chunk["text"])
    print("-" * 60)
