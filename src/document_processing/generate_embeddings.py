
from sentence_transformers import SentenceTransformer

# Step 1: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Create sample sentences
sentences = [
    "What are the company working hours?",
    "Employees work from 9:30 AM to 6:00 PM.",
    "How many casual leaves do employees receive?",
    "The office provides technical training."
]

# Step 3: Generate embeddings
embeddings = model.encode(sentences)

# Step 4: Display results
print("Embeddings generated successfully!")

print("Number of sentences:", len(sentences))

print("Embedding shape:", embeddings.shape)

# Step 5: Display first embedding
print("\nFirst embedding:")
print(embeddings[0])
