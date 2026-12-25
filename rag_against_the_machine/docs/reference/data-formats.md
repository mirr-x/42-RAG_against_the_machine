# Data Formats

The public data contracts are Pydantic models in `src/models.py`.

## Source reference

```json
{
  "file_path": "data/raw/vllm-0.10.1/vllm/example.py",
  "first_character_index": 100,
  "last_character_index": 260
}
```

Search output exposes source paths and character ranges, not chunk content.

## Unanswered question

```json
{
  "question_id": "q-1",
  "question": "How does the server work?"
}
```

## Answered question

```json
{
  "question_id": "q-1",
  "question": "How does the server work?",
  "answer": "The server routes requests.",
  "sources": [
    {
      "file_path": "data/raw/vllm-0.10.1/docs/example.md",
      "first_character_index": 20,
      "last_character_index": 180
    }
  ]
}
```

## Search results

`StudentSearchResults` contains a `k` value and a list of
`MinimalSearchResults`. Each search result contains a generated question ID,
question text, and retrieved source references.

## Internal chunk

An internal `Chunk` also contains chunk content and chunk metadata. Its
metadata is either `MarkdownChunk` or `CodeChunk`.
