# WorkMate AI

### An Adaptive RAG-Based Employee Knowledge and Mentoring System



WorkMate AI is an AI-powered employee onboarding, organizational knowledge assistance, and personalized learning platform.



It combines Retrieval-Augmented Generation (RAG), hybrid information retrieval, an AI technical mentor, adaptive learning paths, and evidence-based practice evaluation.



## Features



- Company knowledge assistant powered by RAG.

- Hybrid retrieval using semantic search and BM25.

- AI technical mentor for guided technical learning.

- Adaptive learning paths based on skills and prerequisites.

- AI-generated learning activities and practice questions.

- Evidence-based practice evaluation using required evidence and exclusion criteria.

- Employee learning progress tracking.

- Persistent conversations across sessions.



## Technology Stack



\*\*Backend:\*\* Python, FastAPI, SQLite, ChromaDB.



\*\*Frontend:\*\* React, Vite, Tailwind CSS, Lucide React.



\*\*AI:\*\* OpenRouter API, Sentence Transformers, RAG, BM25, semantic retrieval.



## Project Structure



```text

WorkMate-AI/

â”œâ”€â”€ data/

â”‚   â”œâ”€â”€ raw/

â”‚   â””â”€â”€ processed/

â”œâ”€â”€ evaluation/

â”œâ”€â”€ frontend/

â”œâ”€â”€ scripts/

â”‚   â””â”€â”€ seed\_demo.py

â”œâ”€â”€ src/

â”‚   â”œâ”€â”€ api/

â”‚   â”œâ”€â”€ assessment/

â”‚   â”œâ”€â”€ database/

â”‚   â”œâ”€â”€ document\_processing/

â”‚   â”œâ”€â”€ employee/

â”‚   â”œâ”€â”€ learning/

â”‚   â”œâ”€â”€ llm/

â”‚   â””â”€â”€ vector\_database/

â”œâ”€â”€ tests/

â”œâ”€â”€ .env.example

â”œâ”€â”€ .gitignore

â”œâ”€â”€ requirements.txt

â””â”€â”€ README.md


