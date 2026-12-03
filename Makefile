.PHONY: up down dev install test fetch ingest demo graph reset

# Docker Desktop has "docker compose"; Homebrew/Colima installs often only have "docker-compose".
COMPOSE := $(shell docker compose version >/dev/null 2>&1 && echo "docker compose" || echo "docker-compose")

up:            ## Start the service in Docker (the one command)
	$(COMPOSE) up --build

down:
	$(COMPOSE) down

install:       ## Local virtualenv for dev + tests
	python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

dev:           ## Start locally with auto-reload
	.venv/bin/uvicorn app.main:app --reload --port 8000

test:          ## Runs without any API key
	env -u OPENAI_API_KEY -u PINECONE_API_KEY .venv/bin/pytest -v

fetch:         ## Download the corpus pages into data/pages
	.venv/bin/python -m scripts.fetch_corpus

ingest:        ## Ingest the cached corpus for tenant acme
	.venv/bin/python -m scripts.ingest_corpus --tenant acme

demo:          ## Walk through every step of the video
	./scripts/demo.sh

graph:         ## Print the LangGraph graph
	.venv/bin/python -m scripts.show_graph

reset:         ## Empty tenant acme in Pinecone (for a clean retake)
	PYTHONWARNINGS=ignore .venv/bin/python -m scripts.reset_tenant --tenant acme
