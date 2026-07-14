# FinDoc Copilot

FinDoc Copilot is an AI-assisted financial document analysis platform for uploaded annual reports and financial statements. It supports single-document financial question answering, multi-document comparisons, deterministic financial metric analysis, hybrid lexical and semantic retrieval, source-grounded answers, note and table questions, administrator-controlled user access, and owner-scoped document retrieval.

It provides analytical assistance and does not replace professional accounting, audit, tax, legal, or investment advice.

# Requirements

- Python 3.11.9
- Hugging Face API Key
- PostgreSQL with the `pgvector` extension enabled (Docker)
- Node.js (v18 or higher)

## Key Features

- PDF annual-report upload with background processing through Redis and Celery.
- Azure Document Intelligence extraction of pages, text, and tables.
- Text Chunking for contextual and table-aware financial chunks.
- Qwen3-Embedding-8B embedding generation with 4096-dimensional vectors.
- PostgreSQL and pgvector storage for documents, chunks, and vectors.
- BM25 lexical retrieval, pgvector semantic retrieval, and Reciprocal Rank Fusion.
- Corrective Hybrid RAG (CRAG) with evidence validation, query repair, and at most one corrective retry.
- Deterministic financial metric extraction for direct lookups, comparative-year analysis, single-PDF analysis, and multi-PDF comparison.
- Liquidity, profitability, asset-position, and liability analysis with partial-evidence handling.
- Note and table questions, deterministic Markdown tables, bounded Hugging Face interpretation, and complete response persistence and frontend rendering.
- Owner-level document isolation and administrator-managed user accounts.

## System Architecture and Workflow

### Document ingestion workflow

```text
User uploads a financial PDF
        |
        v
FastAPI creates the document and processing job
        |
        v
Redis and Celery queue background processing
        |
        v
Azure Document Intelligence extracts text, pages, and tables
        |
        v
Text Chunking creates contextual financial chunks
        |
        v
Qwen3-Embedding-8B creates 4096-dimensional embeddings
        |
        v
PostgreSQL and pgvector store documents, chunks, and vectors
```

### Question-answering workflow

```text
User submits a question
        |
        v
Authentication and owner/document scope resolution
        |
        v
Entity, metric, year, and financial-intent parsing
        |
        v
Deterministic financial analysis when supported
        |
        v
BM25 and pgvector retrieval when evidence retrieval is needed
        |
        v
Reciprocal Rank Fusion
        |
        v
Evidence validation
        |
        v
Corrective Hybrid RAG (CRAG)
        |
        v
Query repair and at most one corrective retry
        |
        v
Deterministic tables and bounded Hugging Face interpretation
        |
        v
Assistant response persistence and frontend rendering
```

Deterministic financial routes are evaluated before generic RAG. Generic RAG is used only when a question does not match a supported deterministic financial-analysis route.

## Technology Stack

### Backend

- Python 3.11.9
- FastAPI and Pydantic
- SQLAlchemy
- PostgreSQL with psycopg2 and pgvector
- Redis and Celery

### Document Processing

- Azure Document Intelligence

### AI and Retrieval

- Qwen3-Embedding-8B and 4096-dimensional embeddings
- BM25 and pgvector similarity search
- Reciprocal Rank Fusion
- Corrective Hybrid RAG and deterministic financial analysis
- Qwen3-235B-A22B-Instruct-2507 for answering

### Frontend

- React
- Vite
- JavaScript

## How to Use

### Prerequisites

- Python 3.11.9
- Node.js and npm
- PostgreSQL with pgvector
- Redis
- Azure Document Intelligence credentials
- Hugging Face credentials

### Create and activate the Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Prepare the database

PostgreSQL with `pgvector` must be available. Use the repository's existing database initialization mechanism to create the required tables and vector storage.

### Start the backend

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Start the Celery worker

Redis must already be running.

```powershell
.\.venv\Scripts\Activate.ps1
python run_celery_worker.py
```

### Start the frontend

```powershell
cd frontend
npm install
npm run dev
```

### Application usage flow

1. Sign in using an administrator-created account.
2. Upload one or more financial PDFs.
3. Wait for extraction, chunking, embedding, and indexing to complete.
4. Open a chat session.
5. Ask direct, comparative, analytical, note, or multi-document questions.
6. Review source-grounded values, unavailable-evidence notices, and interpretations.

Example questions:

```text
What was the company's revenue in 2024?

How did profit before tax change from 2023 to 2024?

What were the company's main liabilities in 2024?

Assess the company's liquidity and profitability between 2023 and 2024.

Compare the uploaded companies using revenue, profit or loss before tax, total assets and major liabilities.

What are the company's other payables made up of?
```

## Project Structure

```text
findoc-copilot/
|-- app/
|   |-- api/
|   |   `-- routes/
|   |-- core/
|   |-- db/
|   |-- embeddings/
|   |-- evaluation/
|   |-- schemas/
|   |-- services/
|   |-- worker/
|   `-- main.py
|-- docs/
|-- frontend/
|   |-- public/
|   |-- src/
|   |-- package.json
|   `-- vite.config.js
|-- scripts/
|-- tests/
|-- reports/
|-- run_celery_worker.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
`-- README.md
```

- `app/api/` contains FastAPI routes and HTTP request handling.
- `app/core/` contains application configuration and core infrastructure.
- `app/db/` provides PostgreSQL, pgvector, document, extraction, and user persistence.
- `app/embeddings/` contains the Hugging Face embedding client.
- `app/evaluation/` contains RAG and extraction evaluation code.
- `app/schemas/` defines API request, response, extraction, and financial validation schemas.
- `app/services/` implements document processing, retrieval, deterministic financial analysis, evidence validation, RAG orchestration, and LLM integration.
- `app/worker/` contains Celery application and document-processing tasks.
- `frontend/src/` contains the React authentication, document-management, and chat interface.
- `scripts/` contains evaluation, validation, maintenance, and administrative scripts.
- `tests/` contains backend unit, integration, orchestration, and regression tests.
- `reports/` contains generated local test and RAG evaluation reports.
- `run_celery_worker.py` is the Windows-compatible Celery worker entry point.
- `requirements.txt` contains pinned Python 3.11.9 backend dependencies.
- `.env.example` is a safe configuration template.

## RAG Evaluation Result

| Metric | Result |
| --- | ---: |
| Recall@1 | 0.571 |
| Recall@3 | 0.762 |
| Overall Recall@5 | 0.857 |
| Answerable-only Recall@5 | 0.900 |
| MRR | 0.662 |
| nDCG@5 | 0.707 |
| Evidence Hit@5 | 0.800 |
| Metric Hit@5 | 0.800 |
| Value Hit@5 | 0.650 |
| Current-Year Hit@5 | 0.600 |
| Comparative-Year Hit@5 | 0.625 |
| Section Hit@5 | 0.650 |
| Table Evidence Hit@5 | 0.824 |
| Document Hit@5 | 1.000 |
| Page Hit@5 | 0.600 |
| Unsupported-metric safety | 1/1 |

## Security and Data Isolation

- Public registration is disabled; administrators create user accounts.
- Documents are associated with their owner, and retrieval is filtered by owner and document scope.
- Secrets are supplied through environment variables.
- Retrieved document context may be sent to the configured external model provider when generation is used.
- Users should upload only information they are authorized to process.
- Generated outputs do not replace professional accounting, audit, tax, legal, or investment advice.

## Known Limitations

- Answer quality depends on the source PDF and Azure extraction quality.
- Not every financial statement contains every requested metric; unavailable evidence is reported rather than treated as zero.
- Note totals may be present when a detailed composition is absent.
- Cross-company comparisons can be constrained by currency, units, reporting periods, and accounting presentation.
- OCR or table extraction can occasionally omit context.
- The system provides analytical assistance rather than professional advice.
