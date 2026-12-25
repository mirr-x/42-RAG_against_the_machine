# FastAPI Resource Lifecycle

## Purpose

Do not create a `Retriever` or load the language model for every HTTP request.
These resources are expensive to initialize and should be reused while the
FastAPI application is running.

## Application State

Store shared resources in `app.state`:

```python
app.state.retrievers: dict[RagMode, Retriever] = {}
app.state.generation: Generation | None = None
app.state.resource_lock = threading.Lock()
```

The dictionary stores at most one `Retriever` per retrieval mode:

- `RagMode.LEXICAL`
- `RagMode.SEMANTIC`
- `RagMode.HYBRID`

The same retriever should not be reused for a different mode.

## Lifespan Initialization

Initialize the application state in the FastAPI lifespan:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.retrievers = {}
    app.state.generation = None
    app.state.resource_lock = threading.Lock()
    yield

    for retriever in app.state.retrievers.values():
        retriever.close()
```

Do not pass `mode_enum` into startup without defining it. The startup mode
must be a real `RagMode` value.

FastAPI must run with this lifespan:

```python
app = FastAPI(
    title="RAG Against the Machine",
    lifespan=lifespan,
)
```

## Lazy Retriever Creation

Create a retriever only when a request first uses its mode:

```python
def get_retriever(
    request: Request,
    mode: RagMode,
) -> Retriever:
    retrievers = request.app.state.retrievers

    with request.app.state.resource_lock:
        retriever = retrievers.get(mode)
        if retriever is None:
            retriever = Retriever(
                bm25_index_file=BM25_INDEX_FILE,
                vector_index_file=VECTOR_INDEX_FILE,
                mode=mode,
                cache_file=CACHE_DB_FILE,
            )
            retrievers[mode] = retriever

    return retriever
```

The lock prevents simultaneous requests from creating two instances for the
same mode.

## Request Flow

Example lexical request:

```text
First lexical request
  -> retrievers has no lexical entry
  -> create lexical Retriever
  -> store it in retrievers[RagMode.LEXICAL]
  -> run search

Later lexical request
  -> retrieve retrievers[RagMode.LEXICAL]
  -> reuse the loaded BM25 index
  -> run search
```

Example semantic request:

```text
First semantic request
  -> create semantic Retriever
  -> load vector database and embedder
  -> store it in retrievers[RagMode.SEMANTIC]

Later semantic request
  -> reuse the semantic Retriever
```

Example hybrid request creates its own hybrid retriever. It loads both the BM25
index and semantic resources.

## Lazy LLM Creation

Load the language model only for the first answer request:

```python
def get_generation(request: Request) -> Generation:
    with request.app.state.resource_lock:
        generation = request.app.state.generation
        if generation is None:
            generation = Generation(
                llm=LLM(model_name="Qwen/Qwen3-0.6B")
            )
            request.app.state.generation = generation

    return generation
```

Search-only usage should not initialize Qwen.

## Route Usage

Pass `Request` to routes that need shared application resources:

```python
@app.post("/search")
def search(payload: SearchRequest, request: Request):
    retriever = get_retriever(request, payload.mode)
    return retriever.query(
        payload.query,
        payload.k,
        MinimalSource,
        payload.chunk_type,
    )
```

## CPU Work

Retriever searches and LLM generation are CPU-intensive operations. Prefer
regular FastAPI route functions for them:

```python
def search(payload: SearchRequest, request: Request):
    ...
```

FastAPI executes synchronous routes in a worker thread instead of blocking
the async event loop directly.

## Shutdown

Close every created retriever in the lifespan shutdown:

```python
for retriever in app.state.retrievers.values():
    retriever.close()
```

This closes the retriever-owned SQLite cache connections. If generation owns
other resources that require cleanup, close those explicitly in the same
shutdown section.

## Benefits

- BM25 and vector indexes are not reloaded for every request.
- Unused retrieval modes do not initialize unnecessary resources.
- Qwen is loaded only for answer requests.
- Each mode reuses one retriever instance.
- Application shutdown closes all created retrievers.
# HTTP API Resource Lifecycle

!!! warning "Historical implementation walkthrough"
    Lifecycle examples may show earlier application state names or routes.
    The current application uses `app.state.retriever`, a retriever dictionary
    keyed by `RagMode`, and `app.state.generation`.
