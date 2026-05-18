"""
upsert_pinecone.py
------------------
One-time (and re-runnable) script to embed and upsert all knowledge base
JSON files into Pinecone. Each KB file maps to its own namespace within
a single index.

File formats supported:
  Standard KB  — JSON array of {id, name, metadata{...}}
                 e.g. tv_plans.json, data_bundles.json, disco_list.json, many_shot.json
  FAQ KB       — JSON array of {id, type, intent, question, response_template, keywords}
                 The question field is used as the embedding text.
                 The full record is stored in metadata for retrieval.

Usage:
    python scripts/upsert_pinecone.py                  # upsert all namespaces
    python scripts/upsert_pinecone.py --ns tv_plans    # upsert one namespace
    python scripts/upsert_pinecone.py --dry-run        # validate without upserting

Requirements:
    pip install pinecone google-generativeai python-dotenv tqdm
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Generator

import google.generativeai as genai
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

PINECONE_API_KEY   = os.environ["PINECONE_API_KEY"]
GOOGLE_API_KEY     = os.environ["GOOGLE_API_KEY"]
INDEX_NAME         = os.getenv("PINECONE_INDEX_NAME", "utility-chatbot")
EMBED_MODEL        = "gemini-embedding-001"
EMBED_DIMENSION    = 768          # text-embedding-001 fixed output dimension
EMBED_TASK_TYPE    = "RETRIEVAL_DOCUMENT"
BATCH_SIZE         = 50           # vectors per upsert call (Pinecone max = 100)
EMBED_BATCH_SIZE   = 20           # texts per embedding call (API rate limit safety)
EMBED_DELAY_S      = 0.5          # seconds between embedding batches

# KB root (relative to repo root, so this script works from anywhere)
KB_DIR = Path(__file__, ".." , "src" ,"knowledge" , "kb")

# ── Namespace → file mapping ──────────────────────────────────────────────────
#
# blueprints.jsonl is intentionally excluded — it lives in the system prompt.
# support_contact.jsonl is also excluded for the same reason.
#
NAMESPACE_FILES = {
    "tv_plans":    KB_DIR / "tv_plans.json",
    "data_bundles": KB_DIR / "data_bundles.json",
    "disco_list":  KB_DIR / "discos.json",
    "faq":         KB_DIR / "faq_examples.json",
}

# ── Clients ───────────────────────────────────────────────────────────────────

def init_clients() -> tuple[Pinecone, any]:
    genai.configure(api_key=GOOGLE_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc, genai


def get_or_create_index(pc: Pinecone) -> any:
    """Create the index if it doesn't exist, then return it."""
    existing = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME not in existing:
        print(f"Creating index '{INDEX_NAME}' ({EMBED_DIMENSION}d, cosine) ...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",   # change to your preferred region
            ),
        )
        # Wait until the index is ready
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            print("  Waiting for index to be ready...")
            time.sleep(3)
        print("  Index ready.\n")
    else:
        print(f"Index '{INDEX_NAME}' already exists — skipping creation.\n")

    return pc.Index(INDEX_NAME)

# ── JSON loaders ──────────────────────────────────────────────────────────────

def load_standard_kb(path: Path) -> list[dict]:
    """
    Load a standard KB JSON file.
    Expected shape per record: {id, name, metadata{...}}
    The embedding text is synthesised from name + key metadata fields.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError(f"{path.name}: expected a JSON array at the top level.")

    records = []
    for i, record in enumerate(raw):
        for field in ("id", "name", "metadata"):
            if field not in record:
                raise ValueError(f"{path.name} record {i}: missing required field '{field}'")

        # Build a rich text string for embedding so semantic search works well.
        # Pattern: "<name>. <price if present> <option_group if present>"
        meta = record["metadata"]
        parts = [record["name"]]
        if "price" in meta:
            parts.append(f"₦{meta['price']}")
        if "option_group" in meta:
            parts.append(meta["option_group"].replace("_", " "))

        records.append({
            "id":   record["id"],
            "text": ". ".join(parts),
            "metadata": {
                **meta,
                # Store name at top level of metadata for easy retrieval
                "name": record["name"],
            },
        })

    return records


def load_faq_kb(path: Path) -> list[dict]:
    """
    Load the FAQ JSON file.
    Expected shape per record:
      {id, type, intent, question, response_template, keywords: [...]}

    Embedding text = question (what users will semantically match against).
    All fields are stored in metadata so the retriever can return the full
    response_template and keywords without a second lookup.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError(f"{path.name}: expected a JSON array at the top level.")

    records = []
    for i, record in enumerate(raw):
        for field in ("id", "question", "response_template"):
            if field not in record:
                raise ValueError(f"{path.name} record {i}: missing required field '{field}'")

        records.append({
            "id":   record["id"],
            # Embed the question — this is what user messages match against
            "text": record["question"],
            "metadata": {
                "type":              record.get("type", "faq"),
                "intent":            record.get("intent", "faq"),
                "question":          record["question"],
                "response_template": record["response_template"],
                # Store keywords as a single string — Pinecone metadata
                # doesn't support array filtering, so join for text storage
                "keywords":          ", ".join(record.get("keywords", [])),
            },
        })

    return records


def load_kb_file(path: Path, namespace: str) -> list[dict]:
    """
    Route to the correct loader based on namespace.
    FAQ has a different schema from all other KBs.
    """
    if namespace == "faq":
        return load_faq_kb(path)
    return load_standard_kb(path)


def batched(items: list, size: int) -> Generator[list, None, None]:
    """Yield successive chunks of `size` from `items`."""
    for i in range(0, len(items), size):
        yield items[i : i + size]

# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a batch of texts using Gemini text-embedding-001.
    Returns a list of 768-dim float vectors.
    """
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=texts,
        output_dimensionality=EMBED_DIMENSION,
        task_type=EMBED_TASK_TYPE,
    )
    return result["embedding"] if len(texts) == 1 else [e for e in result["embedding"]]


def embed_records(records: list[dict], dry_run: bool = False) -> list[dict]:
    """
    Embed all records in batches.
    Returns list of Pinecone-ready dicts: {id, values, metadata}.
    """
    vectors = []

    for batch in tqdm(
        list(batched(records, EMBED_BATCH_SIZE)),
        desc="  Embedding",
        unit="batch",
    ):
        texts = [r["text"] for r in batch]

        if dry_run:
            # Use zero vectors so we can test the pipeline without API calls
            embeddings = [[0.0] * EMBED_DIMENSION for _ in texts]
        else:
            embeddings = embed_texts(texts)
            time.sleep(EMBED_DELAY_S)  # respect rate limits

        for record, embedding in zip(batch, embeddings):
            vectors.append({
                "id":       record["id"],
                "values":   embedding,
                "metadata": {
                    **record["metadata"],
                    # Always store the original text so we can return it in results
                    "text": record["text"],
                },
            })

    return vectors

# ── Upsert ────────────────────────────────────────────────────────────────────

def upsert_namespace(
    index,
    namespace: str,
    json_path: Path,
    dry_run: bool = False,
) -> None:
    print(f"── Namespace: {namespace}")
    print(f"   File: {json_path.name}")

    if not json_path.exists():
        print(f"   ⚠  File not found — skipping.\n")
        return

    records = load_kb_file(json_path, namespace)
    print(f"   Records loaded: {len(records)}")

    vectors = embed_records(records, dry_run=dry_run)

    if dry_run:
        print(f"   [dry-run] Would upsert {len(vectors)} vectors into '{namespace}'.\n")
        return

    # Upsert in batches
    total_upserted = 0
    for batch in tqdm(
        list(batched(vectors, BATCH_SIZE)),
        desc="  Upserting",
        unit="batch",
    ):
        index.upsert(vectors=batch, namespace=namespace)
        total_upserted += len(batch)

    print(f"   ✓ Upserted {total_upserted} vectors → namespace '{namespace}'\n")

def print_index_stats(index) -> None:
    stats = index.describe_index_stats()
    print("\n── Index stats after upsert ──────────────────────────────")
    print(f"   Total vectors : {stats['total_vector_count']}")
    print("   By namespace  :")
    for ns, info in stats.get("namespaces", {}).items():
        print(f"     {ns:<20} {info['vector_count']} vectors")
    print()

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Upsert KB files into Pinecone.")
    parser.add_argument(
        "--ns",
        choices=list(NAMESPACE_FILES.keys()),
        help="Upsert a single namespace only.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and embed (zero vectors) without writing to Pinecone.",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("── DRY RUN MODE (no data will be written to Pinecone) ──\n")

    pc, _ = init_clients()
    index  = get_or_create_index(pc)

    targets = (
        {args.ns: NAMESPACE_FILES[args.ns]}
        if args.ns
        else NAMESPACE_FILES
    )

    for namespace, path in targets.items():
        upsert_namespace(index, namespace, path, dry_run=args.dry_run)

    if not args.dry_run:
        print_index_stats(index)

    print("Done.")


if __name__ == "__main__":
    main()