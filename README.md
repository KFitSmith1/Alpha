# Alpha Centurion

A **private, retrieval-first AI assistant** that answers questions from your own
documents and Obsidian notes — with a mandatory citation for every factual
claim. Built on Retrieval-Augmented Generation (RAG), not pre-training or
fine-tuning: your knowledge lives in a vector index you can update any time,
never baked into model weights.

```
You ──► Hermes coordinator ──► Hybrid retrieval (dense + BM25, RRF fusion)
              │                        │
              │                        ▼
              └──► Domain expert ──► drafts answer, every sentence tagged [n]
                       │
                       ▼
            Citation agent ──► maps [n] → file / page / heading / paragraph
                       │
                       ▼
          Verification agent ──► pass / revise / fail (unsupported claims,
                       │          contradictions, overstated evidence)
                       ▼
              Synthesiser ──► final answer + numbered reference list
```

## Core philosophy: retrieval first, fine-tuning later

- **RAG** pulls knowledge from an external index at query time. Add or edit a
  note and the assistant knows it on the next question. The model stays
  current and your data stays out of model weights.
- **Fine-tuning** (LoRA/QLoRA via Unsloth or LLaMA-Factory) is deferred until
  RAG quality has been evaluated, and then only to mimic *writing style or
  workflows* — never to store facts. Facts always come from retrieval.

## Models (all via OpenRouter)

One API endpoint for everything; OpenRouter handles provider-level routing and
this app handles model-level fallback in priority order
**Qwen → DeepSeek → Kimi → Claude → GPT** (`src/centurion/llm/registry.py`).

| Role | Model | License | Notes |
|---|---|---|---|
| Primary (RAG answers) | Qwen 3 (235B A22B) | Apache-2.0 | Long context (~262k), agentic-friendly |
| Reasoning / verification | DeepSeek R1 Distill | MIT | Step-by-step reasoning, math, logic |
| Coding / long-horizon agents | Kimi K2 | Modified MIT | 1T-param MoE, 256k context; **API only** — self-hosting needs ≥4× H100 80GB even at INT4. ≈$0.95/M input, $4/M output tokens |
| Fallback | Claude, GPT | — | Quality backstop when open models fail |

Query-type routing: coding leads with Kimi, finance/verification with
DeepSeek, everything else with Qwen. Model slugs drift — verify against
[openrouter.ai/models](https://openrouter.ai/models) and adjust the registry.

## Storage (InsForge backend)

- **Postgres + pgvector** for embeddings and metadata — schema in
  [`db/migrations/001_init.sql`](db/migrations/001_init.sql), including a
  `query_log` audit table. Run it against your InsForge Postgres.
- **S3 buckets** (InsForge) for the raw PDFs/DOCX/spreadsheets; uploads land
  in `UPLOAD_DIR` locally and can be mirrored to the bucket.
- **Qdrant** is the migration target when the corpus outgrows pgvector — both
  sit behind the same `VectorStore` protocol (`src/centurion/storage/`), so
  switching is one env var: `VECTOR_STORE=qdrant`.
- **Embeddings:** BAAI/bge-m3 (or a Qwen embedding model) via any
  OpenAI-compatible endpoint (`EMBEDDING_PROVIDER=api`), locally via
  sentence-transformers (`local`), or a deterministic offline stub for tests
  (`hash`).

## Obsidian integration

Your vault is the knowledge workspace — local Markdown, private and portable.
Ingestion (`src/centurion/ingestion/markdown.py`):

- splits notes into **heading-scoped chunks**;
- captures **title, folder, heading, block ID (`^id`), tags, frontmatter
  properties, created/modified dates** — everything a citation needs;
- **excludes** notes tagged `draft`/`outdated` (configurable) and excluded
  folders;
- `python -m centurion watch` re-indexes notes and uploads as they change
  (requires the `watch` extra).

PDFs are parsed page-aware (`pdf.py`): file name, page number, inferred
section heading and paragraph index are preserved so answers can cite
`Loan Handbook, PDF, p. 7, "Eligibility"`.

## Citation contract

- Domain experts may answer **only from the numbered context**; every factual
  sentence must carry `[n]` markers.
- The citation agent maps each marker to its chunk; PDFs without a page
  number are annotated **“page unknown”**, markers with no matching source
  are flagged.
- The verification agent (DeepSeek-led) checks unsupported claims,
  contradictions, and overstated evidence → **pass / revise / fail**; on
  `revise` the synthesiser rewrites once, removing or flagging the bad
  claims.
- Final answers end with a reference list:

  ```
  References
  [1] Loan Handbook, PDF, p. 7, "Eligibility"
  [2] Obsidian note "Loan Requirements", heading "Eligibility"
  ```

- If the index can't support an answer, the assistant says so instead of
  guessing.

## Web & external tools

- **Web search** (Brave API) runs only when the Hermes plan flags the query
  as needing post-2024/external facts *and* `SEARCH_API_KEY` is set; results
  are cited like any other source.
- Gmail / Google Calendar / Google Contacts connectors are **not** wired in —
  add them only when explicitly enabled, and any external action (e.g.
  sending email) must be confirmed by the user first.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add: [pgvector] [qdrant] [watch] [local-embeddings]
cp .env.example .env               # set OPENROUTER_API_KEY, OBSIDIAN_VAULT_PATH, ...

python -m centurion ingest ~/vault            # index your vault
python -m centurion ask "What credit score do I need for the loan?"
python -m centurion serve                     # API + chat UI at http://localhost:8000
python -m centurion watch                     # live re-indexing

pytest                                        # offline test suite (19 tests)
```

The bundled UI (`/`) supports chat with citations, verification badges, and
drag-in `.md`/`.pdf` uploads. For a richer front end, point a React/Next.js
app (or InsForge Sites) at `POST /chat` and `POST /upload`.

## Output guidelines (enforced in agent prompts)

- Every factual statement is cited; unsupported parts are explicitly flagged.
- Dates are explicit, in the **America/Toronto** timezone.
- Short paragraphs; bullets/tables only for concise data.
- No sensitive personal information beyond what the question requires;
  confirmation required before any external action.

## Hosting & budget

- Host the API on a small VPS (e.g. Hostinger); models run via OpenRouter so
  no GPU is needed. A GPU VPS only becomes relevant for later LoRA
  fine-tuning or self-hosted embeddings.
- Budget from expected token volume: e.g. Kimi K2 ≈ $0.95/M input + $4/M
  output tokens (plus small caching costs); Qwen/DeepSeek routes are cheaper.
  Per-model costs live in the registry for planning.

## Roadmap

1. ✅ RAG pipeline, hybrid retrieval, citations, verification (this repo)
2. Wire InsForge auth + S3 mirroring for uploads; persist `query_log`
3. Migrate to Qdrant when corpus size demands it (`VECTOR_STORE=qdrant`)
4. Add reranker (bge-reranker / LLM rerank) between fusion and context assembly
5. Evaluate answer quality; only then consider LoRA/QLoRA (Unsloth /
   LLaMA-Factory) for tone/style — facts stay in retrieval
6. Optional connectors (Gmail/Calendar/Contacts), opt-in with confirmations
