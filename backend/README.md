# Egyptian Legal Assistant — FastAPI + Naive RAG

A local-first academic prototype for Arabic Egyptian legal information and guidance. It uses the supplied dataset, SovereignEG-hosted Qwen embeddings with ChromaDB by default, and a locally hosted Gemma model through Ollama for chat.

> **Important legal/product boundary:** This is an experimental information assistant, not a lawyer or an authoritative legal service. The supplied dataset has no verified source URLs, issuing authority, publication dates, effective dates, or amendment history. The API must not claim that a provision is current or authoritative. It should abstain when the retrieved evidence is weak or insufficient.

## Stack

- Python 3.11+
- FastAPI
- SovereignEG OpenAI-compatible embeddings: `qwen3-embedding-8b` by default; the API key is read from `SOVEREIGNEG_API_KEY`
- Optional local Sentence Transformers embeddings: `mzahran1/arabic-english-e5-small-retrieval`
- ChromaDB (persistent local collection, cosine distance)
- Ollama: `gemma4:e4b-ctx8192`, created from `gemma4:e4b` with an 8192-token context (`http://localhost:11435/v1`)
- SQLite for conversation history and plain-text summaries
- JSONL as the canonical working copy of the supplied Parquet data

## Dataset included

`data/source.parquet` preserves the original uploaded Parquet. `data/legal_dataset_decoded.jsonl` is the decoded JSONL working copy available in the project workspace. Each row has the following observed fields:

- `law_name` — dataset-provided record label; it is not guaranteed to be a formal law title.
- `categories` — category path.
- `text` — Arabic source text.
- `tokens` — source-provided token count.

The inspected working copy contains 2,434 records, 1,997 distinct `law_name` values, and 224 distinct category paths. Text length varies substantially (168 to 341,212 characters; median 3,445). There are 349 repeated text occurrences beyond the number of unique text values. Exact duplicates are preserved in the first baseline because their labels/categories may differ; deduplication should be an evaluated decision.

The data mixes legislation, court material, encyclopedic/commentary material, and other legal references. It is not safe to treat every record as a current statute. Ingestion preserves original record IDs and category paths.

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Set `SOVEREIGNEG_API_KEY` in the ignored `backend/.env` file or the backend process environment. Keep the chat LLM settings independent: `LLM_PROVIDER=ollama` continues to send chat requests to local Ollama. Embedding requests go to SovereignEG at `https://backend.sovereigneg.com/v1` and use `qwen3-embedding-8b` by default. The key is never needed by the frontend.

For the optional local embedding provider on Windows, install a CUDA-enabled PyTorch build in the
active environment:

```powershell
pip install "torch==2.14.1+cu130" --extra-index-url https://download.pytorch.org/whl/cu130
```

To use local embeddings, set `EMBEDDING_PROVIDER=local` and the desired
`EMBEDDING_MODEL`. Its default device is `cuda`; set `EMBEDDING_DEVICE=cpu` in
`.env` to run on CPU instead. To confirm CUDA is available, run
`python -c "import torch; print(torch.cuda.is_available())"` in the backend
environment.

### 2. Build the vector index

```bash
python scripts/ingest.py
```

This chunks the dataset, requests passage embeddings from SovereignEG, and writes vectors to `./chroma_db`. The Qwen collection is separate from the existing E5 collection, so the old vectors remain available. Ingestion skips chunk IDs already present in the selected collection and can be rerun after interruption without re-embedding completed chunks. Remote embedding requests may incur provider charges. Local Ollama remains responsible for chat. Use a separate collection when changing embedding model or provider because vector dimensions and embedding spaces may differ.

To resume or index the original Parquet source without resetting the collection:

```bash
python scripts/ingest.py --source data/source.parquet
```

To rebuild the collection from scratch:

```bash
python scripts/ingest.py --reset
```

For a different source file:

```bash
python scripts/ingest.py --source path/to/dataset.parquet
```

Supported input formats: JSONL and Parquet. Parquet ingestion requires `pyarrow` (included in requirements). The included conversion utility is `scripts/convert_parquet_to_jsonl.py`.

### 3. Run the API

```bash
bash scripts/start_backend.sh
```

Run the launcher in Git Bash on Windows or Bash on macOS/Linux. It starts a dedicated Ollama server on port 11435 with Flash Attention enabled and the `q4_0` KV cache, pulls `gemma4:e4b` if it is not installed, creates `gemma4:e4b-ctx8192` from `Modelfile`, and preloads it before starting FastAPI. FastAPI initializes the configured embedding client during startup. `Modelfile` sets `PARAMETER num_ctx 8192`. The model weights stay Q4_K_M; `q4_0` applies only to the KV cache. `OLLAMA_KEEP_ALIVE=10m` keeps the model warm for 10 minutes after the last request. Copy `.env.example` to `.env` to configure the chat or embedding provider. To use Groq for chat, set `LLM_PROVIDER=groq` and provide `GROQ_API_KEY`; Ollama is skipped in that mode.

- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Chat: `POST http://127.0.0.1:8000/api/v1/chat`

Example request:

```json
{
  "message": "أنا اتفصلت من شغلي، إيه المعلومات اللي محتاج تعرفها عشان تفهم موقفي؟"
}
```

Optional continuing conversation:

```json
{
  "conversation_id": "the-id-returned-by-the-first-request",
  "message": "كان عقدي محدد المدة."
}
```

## API response

The response includes:
- `conversation_id`
- `status`: `answered` or `needs_clarification`
- `answer`
- `sources`: source labels and exact retrieved excerpts, when used
- `retrieval_query`: the enriched query used for vector search (useful for development/debugging)

Source labels are dataset labels, not verified legal provenance. No article number, date, or amendment status is invented. Article references are included only when extracted from a structured legal segment.

## Retrieval and chunking behavior

1. The user question is rewritten into one standalone retrieval query using the conversation summary and last two messages.
2. The query is embedded using the same model used for passages. The default Qwen setup adds a configurable retrieval instruction to queries; passages are embedded without a prefix.
3. Hybrid mode retrieves vector and BM25 candidates (10 each by default) and fuses ranks with weighted reciprocal rank fusion (`RRF_CONSTANT=60`). Set `RETRIEVAL_STRATEGY=vector` for the vector-only baseline.
4. A configurable cosine-distance gate rejects weak vector-only candidates. BM25-only candidates do not have cosine distances and are retained according to fused rank. `MAX_COSINE_DISTANCE` remains an uncalibrated threshold.
6. Evidence is assembled under a token budget. `tiktoken` is used as a practical estimate; it is not the exact tokenizer for the configured Gemma model.
7. The configured model assesses whether the evidence supports the requested answer and generates a grounded answer in one call. It may ask a clarifying question or abstain.
8. The application validates returned source IDs against retrieved chunks and returns each chunk ID. BM25 candidates are checked against current Chroma text and metadata. Saved source cards are shown only while their exact chunk remains in Chroma.

### Chunking

- Records categorized under court-of-cassation/administrative-court material are segmented by `الطعن رقم` when multiple case headings are present.
- Other legal records are segmented by article markers (`مادة` / `المادة`) when multiple boundaries are detected.
- Oversized units are packed at sentence/paragraph boundaries up to `CHUNK_MAX_TOKENS` (default 220). Local E5 mode uses its tokenizer; remote mode uses a whitespace estimate while Qwen supports long inputs.
- Records without recognizable article or judgment structure are skipped; there is no whole-record fallback.
- Every chunk retains `record_id`, `unit_id`, `law_name`, categories, unit label, article/case reference when detected, and chunk order.
- The original source text is not normalized or rewritten. BM25 applies retrieval-only Arabic normalization (alef forms, diacritics, tatweel, digits, and token splitting).

### Hybrid retrieval index

The persistent BM25 index is built from the chunk records already in ChromaDB; the original Parquet data is not indexed directly. After installing requirements, build the initial index with `python scripts/build_bm25.py` from this directory. `python scripts/ingest.py` refreshes both indexes after ingestion. The BM25 file stores an index version and a SHA-256 fingerprint of sorted chunk IDs and text, and is atomically replaced. Normal rebuilds retain a `.previous` rollback copy; rebuilds that remove excluded or unstructured records discard that backup so filtered chunks cannot be restored. If BM25 is missing or cannot be loaded, chat falls back to vector retrieval.

Each cited source includes its retrieval origins and ranks. The response-level `retrieval` object counts origins among the sources actually cited. The frontend displays the corresponding retrieval label.

For a vector/hybrid comparison, prepare UTF-8 JSONL rows with manually reviewed labels, for example `{"query":"...","relevant_chunk_ids":["stable-chunk-id"]}`, then run `python scripts/evaluate_retrieval.py path/to/labels.jsonl`. It reports Recall@5/10, MRR, nDCG@10, per-query rankings and retrieval latency. Unlabeled questions are retained as traces but excluded from aggregate quality metrics. Use the same labeled file for each run; this runner evaluates retrieval only, so answer grounding, citation precision, generation latency, and abstention still require separate human review.

## Conversation memory

- The full conversation is stored in SQLite.
- A plain-text summary is updated when at least 10 unsummarized messages exist, before the next user message is processed.
- During summarization, the newest two previous messages are retained outside the summary.
- The LLM receives the summary, last two messages, and current user message.
- Multiple legal topics remain in the same conversation summary.
- The summary is conversational context, never legal evidence.

## Configuration

See `.env.example`. Important values:

| Variable | Default | Purpose |
|---|---:|---|
| `LLM_PROVIDER` | `ollama` | LLM provider (`ollama` or `groq`) |
| `OLLAMA_BASE_URL` | `http://localhost:11435/v1` | Dedicated Ollama API started with Flash Attention and `q4_0` KV cache |
| `OLLAMA_MODEL` | `gemma4:e4b-ctx8192` | Local model created from `gemma4:e4b` with `num_ctx=8192` |
| `OLLAMA_KEEP_ALIVE` | `10m` | Keep the model loaded after its last request |
| `GROQ_API_KEY` | empty | Required only when `LLM_PROVIDER=groq` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq generation model |
| `EMBEDDING_PROVIDER` | `sovereigneg` | Embedding provider (`sovereigneg` or `local`) |
| `SOVEREIGNEG_API_KEY` | empty | Required when `EMBEDDING_PROVIDER=sovereigneg` |
| `SOVEREIGNEG_BASE_URL` | `https://backend.sovereigneg.com/v1` | OpenAI-compatible embeddings API base URL |
| `EMBEDDING_MODEL` | `qwen3-embedding-8b` | Embedding model ID |
| `EMBEDDING_QUERY_INSTRUCTION` | Egyptian legal retrieval instruction | Qwen query-side retrieval instruction; passages are embedded without an instruction |
| `CHROMA_COLLECTION` | `egyptian_legal_chunks_qwen3_8b` | Model-specific Chroma collection; keep separate across embedding models |
| `EMBEDDING_DEVICE` | `cuda` | Device for local embedding inference (`cuda` or `cpu`) |
| `TOP_K` | `5` | Initial retrieval count |
| `RETRIEVAL_STRATEGY` | `hybrid` | `hybrid` or vector-only `vector` |
| `VECTOR_RETRIEVAL_K` | `10` | Vector candidates before fusion |
| `BM25_RETRIEVAL_K` | `10` | BM25 candidates before fusion |
| `BM25_INDEX_PATH` | `./bm25_index.pkl` | Persistent BM25 index file |
| `VECTOR_RETRIEVAL_WEIGHT` | `0.5` | Vector reciprocal-rank weight |
| `BM25_RETRIEVAL_WEIGHT` | `0.5` | BM25 reciprocal-rank weight |
| `RRF_CONSTANT` | `60` | Reciprocal-rank fusion constant |
| `MAX_COSINE_DISTANCE` | `0.65` | Uncalibrated distance gate |
| `CHUNK_MAX_TOKENS` | `220` | Chunk target |
| `MAX_CONTEXT_TOKENS` | `6000` | Estimated context budget |

## Important limitations and next engineering tasks

1. **Currentness/provenance:** the dataset does not expose enough metadata to verify legislation status or amendments. Do not present the corpus as comprehensive or current.
2. **Chunking QA:** inspect sampled chunk boundaries by document category. Automated article detection is heuristic, not a legal parser.
3. **Embedding evaluation:** the chosen model is a baseline. Build an Egyptian legal query set and manually label relevant records before claiming retrieval quality.
4. **Threshold calibration:** tune `MAX_COSINE_DISTANCE` against labeled queries; cosine distance alone is not proof of answerability.
5. **LLM answer quality:** model-based answers and evidence assessment are fallible. Test answer quality and grounding.
6. **Prompt injection:** retrieved text is treated as untrusted evidence, not instructions.
7. **Security:** add authentication, rate limiting, retention controls, and production CORS rules before any public deployment.

## Tests

```bash
pytest -q
```

Tests cover deterministic text segmentation and metadata preservation. They do not require downloading the embedding model.


### Parquet / JSONL parity note

The original uploaded Parquet is included unchanged as `data/source.parquet`. The JSONL working copy was already available in the project workspace from earlier work and was used for the included dataset profile and default ingestion. The build environment had no Parquet engine installed and no package-network access, so exact row-for-row parity between the uploaded Parquet and that pre-existing JSONL could not be independently verified here. To guarantee that the working JSONL is generated from the included Parquet, run the conversion utility and then ingest the regenerated JSONL.


## Frontend integration

The React/Vite frontend calls `POST /api/v1/chat` through the Vite development proxy. Start the API on `127.0.0.1:8000` and the frontend on `127.0.0.1:5173`; the browser sends requests to the same Vite origin, which proxies `/api` to FastAPI. For a separately hosted frontend, set `VITE_API_BASE_URL` to the backend API base URL (for example `https://api.example.com/api/v1`) and configure `CORS_ORIGINS` on the backend accordingly.

The frontend stores the backend-issued `conversation_id` and sends it with follow-up questions. It renders only source records returned by the API; it does not invent source cards when retrieval abstains. The backend launcher starts Ollama with the configured model; build the vector index before expecting retrieved legal sources.
