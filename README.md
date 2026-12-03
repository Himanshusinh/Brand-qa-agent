# Brand Q&A Agent

A multi-tenant RAG service: ingest articles about brands, then ask questions that are answered **only** from those articles, with citations, or an honest "not in corpus".

FastAPI · LangChain · LangGraph · Pinecone · OpenAI

## Run it

```bash
cp .env.example .env        # add OPENAI_API_KEY and PINECONE_API_KEY
make up                     # = docker compose up --build (or docker-compose)  →  http://localhost:8000/docs
```

No Pinecone account yet? Set `VECTOR_STORE=memory` in `.env`.

Local, without Docker:

```bash
make install && make dev
```

## Demo

```bash
make fetch    # once: download the 13 corpus pages into data/pages
make demo     # health → ingest ×2 → normal question → off-topic → other tenant → bad URL
```

## Tests (no API key needed)

```bash
make test
```

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Is the vector DB reachable? Is the LLM provider reachable? |
| POST | `/tenants/{tenant_id}/ingest` | `{"documents":[{"url":…,"brand":…} or {"text":…,"source":…,"brand":…}]}` |
| POST | `/tenants/{tenant_id}/ask` | `{"question": "…"}` → answer, found_in_corpus, citations, trace |
| GET | `/tenants/{tenant_id}/stats` | How many chunks the tenant has stored |

## Layout

```
app/
  main.py          routes, error handlers, startup
  config.py        settings from env vars
  schemas.py       Pydantic request/response models
  ingest.py        fetch → doc_id → chunk → embed → upsert
  vectorstore.py   Pinecone + in-memory stores; tenant isolation
  llm.py           prompts + grade/rewrite/answer; provider factories; timeouts
  services.py      wires everything together once
  agent/state.py   the graph state (TypedDict)
  agent/graph.py   the nodes, the conditional edge, the compiled graph
tests/             isolation, decision logic, errors (LLM mocked)
scripts/           fetch/ingest corpus, demo.sh, show_graph
data/corpus.json   the 13 source URLs
```
# Brand-qa-agent
