# Embeddings and Semantic Search

Semantic retrieval represents each indexed chunk and query as a vector. The
project uses Sentence Transformers with the `all-MiniLM-L6-v2` model and
normalizes embeddings before storing and searching them in LanceDB.

Build or update the vector index with:

```bash
make index MODE=semantic
```

Use `MODE=hybrid` to build both lexical and vector indexes. Semantic-only
retrieval searches the vector index; hybrid retrieval combines semantic results
with BM25 lexical results. Semantic search currently searches all indexed chunk
types and does not support filtering to only code or only documentation.

The model is loaded by `src/embeddings/embedder.py`; vector records and search
are managed by `src/vectorstore/db.py` and `src/indexing/index_vector.py`.

## References

- [Sentence Transformers documentation](https://www.sbert.net/)
- [`all-MiniLM-L6-v2` model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [LanceDB documentation](https://lancedb.github.io/lancedb/)
