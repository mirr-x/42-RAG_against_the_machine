# Answer Generation

Answer generation receives the chunks returned by `Retriever`, formats source
evidence, and prompts `Qwen/Qwen3-0.6B`.

## Process

1. Retrieve top-`k` chunks.
2. Resolve and format evidence.
3. Trim context to the configured context budget.
4. Generate the answer.
5. Return the question, sources, and answer.

The CLI loads a model for the answer command or batch operation rather than
loading a model for every question in the batch.

```bash
make answer QUESTION="How does the OpenAI server work?" K=5 MODE=lexical
```
