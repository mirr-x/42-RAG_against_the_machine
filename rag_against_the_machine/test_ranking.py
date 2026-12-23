
from src.retrieval import Retriever
from src.models import RagMode

query = "How to configure OpenAI server?"

with Retriever(
    bm25_index_file="data/processed/bm25.pkl",
    mode=RagMode.LEXICAL,
) as retriever:
    tokens = retriever._tokenize_query(query, split_camel_case=True)
    scores = retriever.bm25_all.get_scores(tokens)

    ranked = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:15]

    for rank, index in enumerate(ranked, start=1):
        chunk = retriever.chunks_all[index]

        print(f"\nRank: {rank}")
        print(f"Score: {scores[index]:.4f}")
        print(f"File: {chunk.file_path}")
        print(f"Content: {chunk.content[:300]}")
