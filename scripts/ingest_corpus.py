

import argparse
import json
from pathlib import Path

import httpx

from scripts.fetch_corpus import DATA, slug


def build_documents(live: bool) -> list[dict]:
    corpus = json.loads((DATA / "corpus.json").read_text())
    if live:
        return [{"url": item["url"], "brand": item["brand"]} for item in corpus]
    docs = []
    for item in corpus:
        page = DATA / "pages" / f"{slug(item['url'])}.txt"
        if page.exists():
            docs.append({"text": page.read_text(), "source": item["url"], "brand": item["brand"]})
        else:
            print(f"skip (not cached): {item['url']}")
    return docs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tenant", default="acme")
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--live", action="store_true", help="send URLs instead of cached text")
    args = p.parse_args()

    docs = build_documents(args.live)
    print(f"Sending {len(docs)} documents to tenant '{args.tenant}'...")
    resp = httpx.post(f"{args.base_url}/tenants/{args.tenant}/ingest", json={"documents": docs}, timeout=300)
    print(resp.status_code, json.dumps(resp.json(), indent=2))


if __name__ == "__main__":
    main()
