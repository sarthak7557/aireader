# AI Reader

Ask questions about your documents (.txt, .pdf, .docx) and get answers with the source file.

## How it works
1. Uploaded files are split into chunks and stored as embeddings in PostgreSQL (pgvector).
2. A question is matched with the closest chunks.
3. Gemini writes the answer from those chunks.

The question and matching chunks are sent to Google. Do not use confidential files.

## Setup
Needs Python 3.12 and PostgreSQL with the pgvector extension.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
DB_USER=
DB_PASSWORD=
DB_NAME=
GEMINI_API_KEY=
```

## Run (two terminals)
```bash
uvicorn app:app --reload
streamlit run ui.py --browser.gatherUsageStats false
```

- Chat page: http://localhost:8501
- API docs: http://127.0.0.1:8000/docs