# src/upload_to_qdrant.py
from pathlib import Path
import json
import hashlib
from typing import Dict, Any, Iterable, List

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_ROOT = PROJECT_ROOT / "embeddings"
QDRANT_URL = "http://localhost:6333"
BOOK = "The Bible"
QDRANT_API_KEY = None  # if you set one
COLLECTION = "books"  # use your existing name
VECTOR_SIZE = 384      # all-MiniLM-L6-v2 = 384 dims
BATCH_SIZE = 256


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def make_point_id(obj: Dict[str, Any]) -> int:
    """
    Stable 64-bit int id based on (book_title, book_section_number, chunk_id).
    Falls back to hashing text if some fields are missing.
    """
    bt = str(obj.get("book_title", "") or "")
    bs = str(obj.get("book_section_number", "") or "")
    ck = str(obj.get("chunk_id", "") or "")
    base = f"{bt}|{bs}|{ck}" if (bt and bs and ck) else (obj.get("text") or "")
    h = hashlib.blake2b(base.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="big", signed=False)


def ensure_collection(client: QdrantClient, name: str, vector_size: int):
    exists = client.collection_exists(name)
    if not exists:
        client.recreate_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=vector_size, distance=Distance.COSINE),
            hnsw_config={"m": 16, "ef_construct": 100},
        )
        print(f"Created collection '{name}' (size={vector_size}, COSINE).")
        return

    info = client.get_collection(name)
    # beware: this is points count, not dimension in older clients
    current_size = info.vectors_count
    # safer approach: read vector params from status
    params = client.get_collection(name).config.params
    dim = params.vectors.size if hasattr(params.vectors, "size") else getattr(
        params.vectors, "config", {}).get("size")
    if dim and dim != vector_size:
        raise RuntimeError(
            f"Collection '{name}' has dim={dim}, but your embeddings have {vector_size}. "
            f"Recreate the collection with size={vector_size}."
        )


def to_point(obj: Dict[str, Any]) -> PointStruct | None:
    vec = obj.get("embedding")
    if not vec:
        return None
    # Build payload (keep your fields)
    payload = {
        "book_title": obj.get("book_title"),
        "book_author": obj.get("book_author"),
        "book_section": obj.get("book_section"),
        "book_section_number": obj.get("book_section_number"),
        "book_section_title": obj.get("book_section_title"),
        "verse_start": obj.get("verse_start"),
        "verse_end": obj.get("verse_end"),
        "char_len": obj.get("char_len"),
        "overlap_note": obj.get("overlap_note"),
        "text": obj.get("text"),
    }
    pid = make_point_id(obj)
    return PointStruct(id=pid, vector=vec, payload=payload)


def upload_jsonl_file(client: QdrantClient, collection: str, path: Path):
    points: List[PointStruct] = []
    total, written = 0, 0
    for obj in iter_jsonl(path):
        total += 1
        p = to_point(obj)
        if p is None:
            continue
        points.append(p)
        if len(points) >= BATCH_SIZE:
            client.upsert(collection_name=collection, points=points)
            written += len(points)
            points.clear()
    if points:
        client.upsert(collection_name=collection, points=points)
        written += len(points)
    print(f"UPLOADED {written}/{total} from {path}")


def main():
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    ensure_collection(client, COLLECTION, VECTOR_SIZE)

    files = sorted((EMBEDDINGS_ROOT / BOOK).rglob("*.jsonl"))
    if not files:
        print(f"No .jsonl files under {EMBEDDINGS_ROOT / BOOK}")
        return

    for f in files:
        upload_jsonl_file(client, COLLECTION, f)


if __name__ == "__main__":
    main()
