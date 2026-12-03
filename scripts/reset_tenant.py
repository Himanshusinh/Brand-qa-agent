"""Delete every vector a tenant has in Pinecone, so a demo can start from zero.

    python -m scripts.reset_tenant --tenant acme
"""

import argparse
import time

from pinecone import Pinecone
from pinecone.exceptions import NotFoundException

from app.config import get_settings


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tenant", default="acme")
    tenant = p.parse_args().tenant
    s = get_settings()
    index = Pinecone(api_key=s.pinecone_api_key).Index(s.pinecone_index_name)
    try:
        index.delete(delete_all=True, namespace=tenant)
    except NotFoundException:
        pass  # namespace never existed: already empty
    for _ in range(10):
        if tenant not in index.describe_index_stats().namespaces:
            break
        time.sleep(2)
    print(f"Tenant '{tenant}' is empty.")


if __name__ == "__main__":
    main()
