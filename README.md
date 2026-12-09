# Egyptian Legal Assistant — Connected App

This workspace combines the React/Vite frontend and FastAPI RAG backend. The frontend sends chat messages to the real RAG API; mock assistant replies have been removed from the chat flow.

## 1. Configure the backend

```bash
cd backend
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The backend uses local Ollama with `gemma4:e4b` capped at 8192 context tokens for chat. RAG embeddings use SovereignEG's OpenAI-compatible API with `qwen3-embedding-8b`; set `SOVEREIGNEG_API_KEY` in `backend/.env`. These settings are independent. On Windows, run the launcher from Git Bash; it keeps CUDA enabled but disables Flash Attention and uses an `f16` KV cache to avoid the observed Flash Attention CUDA kernel crash. macOS/Linux retain Flash Attention and a `q4_0` KV cache. The launcher pulls the base model if missing, creates and preloads the context-limited model before starting the API, then keeps it warm for 10 minutes after the last request:

You can change `OLLAMA_MODEL` and `OLLAMA_BASE_URL` in `.env`. For Groq, set `LLM_PROVIDER=groq` and `GROQ_API_KEY`; in that mode, the launcher skips Ollama.

The provided dataset is already in `backend/data/legal_dataset_decoded.jsonl`. Build the Chroma index once (this calls the configured embedding API):

```bash
python scripts/ingest.py --reset
```

Then start the API from the `backend` directory:

```bash
bash scripts/start_backend.sh
```

API health check: `http://127.0.0.1:8000/health`

## 2. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL, normally `http://localhost:5173`. The Vite dev server proxies `/api/*` and `/health` to `http://127.0.0.1:8000`, so no browser CORS setup is needed in local development.

For a separately hosted backend, set `VITE_API_BASE_URL` in `frontend/.env` to the API base URL (for example `https://api.example.com/api/v1`) and set the backend `CORS_ORIGINS` to the exact frontend origin.

## 3. What is connected

- `POST /api/v1/chat` receives `{ "message": "...", "conversation_id": "optional" }`.
- The returned `conversation_id` is retained and sent on subsequent turns.
- Backend statuses (`answered`, `needs_clarification`) are rendered using the returned answer.
- Source cards are created only from actual API `sources`; no placeholder legal citation is fabricated.
- Questions with no sufficiently relevant dataset evidence are answered by the configured LLM without dataset sources, with a general-information disclaimer for legal questions.
- API errors are shown in the conversation instead of silently falling back to mock answers.
- The frontend uses the backend's `source_id`, law name, article/unit metadata, and excerpt.

## 4. Checks

Backend (from `backend/`):

```bash
pytest -q
```

Frontend (from `frontend/`):

```bash
npm test
npm run build
```

## Important legal/product limitation

This remains an experimental RAG system. The dataset's legal currentness and amendment status are not verified. Retrieval does not establish that a provision is currently in force. The UI therefore avoids claiming currentness and advises users to consult a qualified Egyptian lawyer for case-specific decisions.
