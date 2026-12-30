# WorkMate AI

### An Adaptive RAG-Based Employee Knowledge and Mentoring System

WorkMate AI is an AI-powered employee onboarding, organizational knowledge assistance, and personalized learning platform. It combines Retrieval-Augmented Generation (RAG), hybrid information retrieval, an AI technical mentor, adaptive learning paths, and evidence-based practice evaluation.

The platform helps employees access company knowledge, learn technical concepts, practice new skills, and track their learning progress through a unified interface.

---

## Key Features

### 1. Company Knowledge Assistant
- Answers employee questions using centrally provided organizational documents.
- Retrieval-Augmented Generation (RAG) for context-grounded responses.
- Hybrid retrieval combining semantic search and BM25.
- Document chunking, embedding generation, and vector-based retrieval.
- Persistent conversation history across sessions.

### 2. AI Technical Mentor
- Provides guided explanations of technical concepts.
- Supports step-by-step technical learning.
- Helps employees understand unfamiliar programming and AI concepts.

### 3. Adaptive Learning System
- Creates personalized learning paths based on employee skills and goals.
- Considers prerequisites and learning progress.
- Generates learning activities and practice questions.
- Tracks employee progress and objective completion.

### 4. Evidence-Based Practice Evaluation
- Evaluates practice responses against explicit evidence requirements.
- Uses exclusion criteria to identify incorrect or contradictory understanding.
- Validates evaluation evidence before calculating scores.
- Persists practice attempts and evaluation results.

### 5. Employee Progress Tracking
- Tracks learning activities and practice attempts.
- Monitors skill development.
- Supports progression through structured learning objectives.

---

## System Architecture

```mermaid
flowchart TD
    A[Employee] --> B[React Frontend]
    B --> C[FastAPI Backend]

    C --> D[Company Knowledge Assistant]
    C --> E[AI Technical Mentor]
    C --> F[Adaptive Learning Engine]

    D --> G[Hybrid Retrieval]
    G --> H[Semantic Search]
    G --> I[BM25 Search]
    H --> J[ChromaDB]
    I --> K[Processed Handbook Data]

    G --> L[LLM Response Generation]
    E --> L
    F --> M[Learning Activity Generator]
    M --> N[Practice Evaluator]

    C --> O[(SQLite Database)]
    O --> P[Employee Profiles]
    O --> Q[Learning Progress]
    O --> R[Conversation History]
    O --> S[Practice Evaluations]
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Backend | FastAPI |
| Frontend | React, Vite |
| Styling | Tailwind CSS, CSS |
| AI Integration | OpenRouter API |
| Embeddings | Sentence Transformers |
| RAG | Retrieval-Augmented Generation |
| Vector Database | ChromaDB |
| Retrieval | Semantic Search, BM25 |
| Relational Database | SQLite |
| Testing | Pytest |

---

## Project Structure

```text
WorkMate-AI/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- evaluation/
|   |-- Evaluation scripts and datasets
|
|-- frontend/
|   |-- public/
|   |-- src/
|   |-- package.json
|   |-- vite.config.js
|
|-- scripts/
|   |-- seed_demo.py
|
|-- src/
|   |-- api/
|   |-- assessment/
|   |-- database/
|   |-- document_processing/
|   |-- employee/
|   |-- learning/
|   |-- llm/
|   |-- vector_database/
|
|-- tests/
|
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- README.md
```

---

## Getting Started

### Prerequisites

- Python 3.13 or compatible Python environment
- Node.js and npm
- Git
- An OpenRouter API key

### 1. Clone the Repository

```bash
git clone https://github.com/Harshith-K259/WorkMate-AI.git
cd WorkMate-AI
```

### 2. Set Up the Python Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```powershell
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Add your OpenRouter API key to `.env`:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Never commit your actual API key or `.env` file.

### 4. Start the Backend

From the project root:

```powershell
uvicorn src.api.main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

FastAPI interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 5. Set Up the Frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Vite will display the local frontend URL in the terminal, typically:

```text
http://localhost:5173
```

Open that URL in your browser.

---

## Testing

The backend test suite uses Pytest.

Run all backend tests from the project root:

```powershell
python -m pytest -q
```

The project has passed **249 automated backend tests**.

Build the frontend for production:

```powershell
cd frontend
npm run build
```

The production build has completed successfully.

---

## Evaluation and Engineering

WorkMate AI includes a dedicated evaluation suite for assessing retrieval quality, answer quality, faithfulness, and learning evaluation behavior.

Engineering work includes:

- Semantic and keyword-based hybrid retrieval.
- Retrieval and answer-quality evaluation datasets.
- Held-out evaluation experiments.
- RAG faithfulness evaluation.
- Evidence-based practice scoring.
- Validation of required evidence and exclusion criteria.
- Automated regression and persistence tests.
- V6 semantic evaluation benchmarks.

These evaluations help assess system reliability beyond simply checking whether an AI-generated response looks correct.

---

## Security and Data Handling

- API credentials are stored in environment variables.
- Local databases and generated vector storage are excluded from version control.
- The demonstration knowledge base uses centrally provided organizational documents.
- Employees interact with the knowledge assistant and learning features; employee document uploads are not part of the intended workflow.

---

## Future Improvements

- Enhanced retrieval evaluation and optimization.
- More comprehensive learning analytics.
- Expanded employee learning recommendations.
- Improved evaluation reliability across different response styles.
- Deployment and production monitoring.

---

## Author

**Harshith K**

AI Engineer | Python | Generative AI | RAG | Machine Learning

GitHub: [Harshith-K259](https://github.com/Harshith-K259)

---

## License

This project is currently available as a portfolio project. A formal open-source license can be added separately if required.
---

## Application Screenshots

### WorkMate AI Interface

![WorkMate AI Screenshot 1](screenshots/Screenshot%202026-12-30%20100451.png)

![WorkMate AI Screenshot 2](screenshots/Screenshot%202026-12-30%20100547.png)

![WorkMate AI Screenshot 3](screenshots/Screenshot%202026-12-30%20100613.png)

![WorkMate AI Screenshot 4](screenshots/Screenshot%202026-12-30%20100638.png)

