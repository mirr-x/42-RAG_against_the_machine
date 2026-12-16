""" Configuration for the RAG system """

from pathlib import Path

ROOT = Path.cwd()
CORPUS_DOCS_ROOT = Path('data/raw/vllm-0.10.1/docs')
CORPUS_CODE_ROOT = Path('data/raw/vllm-0.10.1/vllm')
CHUNKS_FILE = ROOT / 'data/processed/chunks.jsonl'
INDEX_MANIFEST_FILE = ROOT / 'data/processed/index_manifest.json'
BM25_INDEX_FILE = Path('data/processed/bm25.pkl')
VECTOR_INDEX_FILE = Path('data/processed/vector_db')
CACHE_DB_FILE = Path('data/cache/cache.sqlite3')
