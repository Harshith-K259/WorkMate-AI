
from pathlib import Path

# Location of extracted text
input_path = Path("data/processed/employee_handbook.txt")

# Read the text file
text = input_path.read_text(encoding="utf-8")

print("Document loaded successfully!")
print("Total characters:", len(text))


def create_chunks(text, chunk_size=1000, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start = end - overlap

    return chunks


# Create chunks
chunks = create_chunks(text)

# Display results
print("\nTotal chunks:", len(chunks))

for i, chunk in enumerate(chunks):

    print(f"\n--- Chunk {i + 1} ---")

    print(chunk)
