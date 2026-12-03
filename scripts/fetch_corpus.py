"""Download every page in data/corpus.json once and save its readable text to data/pages/.

Why cache? Live websites are slow, change, and sometimes block bots. Caching
makes the demo repeatable. The ingest script then sends the cached text, with
the original URL as the `source`, so citations still point at the real page.

Usage:  python -m scripts.fetch_corpus
"""

import asyncio
import json
import re
from pathlib import Path

import httpx

from app.errors import UrlFetchError
from app.ingest import USER_AGENT, fetch_text

DATA = Path(__file__).resolve().parent.parent / "data"


def slug(url: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", url.lower().split("//", 1)[-1]).strip("-")[:80]


async def main() -> None:
    corpus = json.loads((DATA / "corpus.json").read_text())
    out = DATA / "pages"
    out.mkdir(exist_ok=True)
    async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for item in corpus:
            try:
                text = await fetch_text(item["url"], client)
            except UrlFetchError as exc:
                print(f"FAIL  {exc.detail}")
                continue
            (out / f"{slug(item['url'])}.txt").write_text(text)
            print(f"ok    {len(text):>6} chars  {item['brand']:<10} {item['url']}")


if __name__ == "__main__":
    asyncio.run(main())
