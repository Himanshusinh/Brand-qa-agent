
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONWARNINGS=ignore   # hide a harmless proxy warning on screen
BASE="${BASE:-http://localhost:8000}"
PY="${PY:-.venv/bin/python}"
Q_NORMAL="What do reviewers say about Asana's pricing compared to Trello?"
Q_OFFTOPIC="What is the capital of France?"

pretty() { "$PY" -m json.tool; }
step() { echo; echo "=== $1 ==="; read -r -p "(Enter to run) " _; }
ask() { curl -s -X POST "$BASE/tenants/$1/ask" -H 'Content-Type: application/json' \
          -d "{\"question\": \"$2\"}" | pretty; }

step "1. Health check"
curl -s "$BASE/health" | pretty

step "2a. Ingest the corpus for tenant acme"
"$PY" -m scripts.ingest_corpus --tenant acme --base-url "$BASE"
sleep 3   # Pinecone serverless needs a moment before new vectors are listed
curl -s "$BASE/tenants/acme/stats" | pretty

step "2b. Ingest the SAME documents again: count must not grow"
"$PY" -m scripts.ingest_corpus --tenant acme --base-url "$BASE"
sleep 3
curl -s "$BASE/tenants/acme/stats" | pretty

step "3. Ask a normal question (acme)"
ask acme "$Q_NORMAL"

step "4. Ask an off-topic question (acme): expect found_in_corpus=false and a retry in the trace"
ask acme "$Q_OFFTOPIC"

step "5. Same normal question as tenant globex: expect nothing"
ask globex "$Q_NORMAL"

step "Bonus: an unreachable URL gives a clear error"
curl -s -X POST "$BASE/tenants/acme/ingest" -H 'Content-Type: application/json' \
  -d '{"documents": [{"url": "https://zapier.com/blog/asana-vs-trello/", "brand": "Asana"}]}' | pretty
