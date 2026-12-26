---
title: Home
hide:
  - navigation
---

<style>
@import url("https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono&family=JetBrains+Mono:wght@600&display=swap");

:root {
  --md-text-font: "Geist";
  --md-code-font: "Geist Mono";
}

.md-sidebar--secondary:not([hidden]) {
  display: none;
}

.md-typeset .hero {
  padding: 3rem 0 2.5rem;
  margin-bottom: 2rem;
  border-bottom: 1px solid var(--md-default-fg-color--lightest);
}

.md-typeset .hero .hero__title {
  max-width: 14em;
  margin: 0 0 1rem;
  font-size: clamp(1.9rem, 5vw, 2.8rem);
  font-weight: 600;
  line-height: 1.08;
  letter-spacing: -0.035em;
  text-wrap: balance;
  color: var(--md-default-fg-color);
}

.md-typeset .hero__lead {
  max-width: 34em;
  margin: 0 0 1.6rem;
  font-size: .95rem;
  line-height: 1.6;
  color: var(--md-default-fg-color--light);
}

.md-typeset .hero__actions p {
  display: flex;
  flex-wrap: wrap;
  gap: .6rem;
  margin: 0 0 2.5rem;
}

.md-typeset a.hero__btn {
  padding: .55rem 1.1rem;
  border: 1px solid var(--md-default-fg-color--lighter);
  border-radius: 6px;
  font-weight: 500;
  color: var(--md-default-fg-color);
}

.md-typeset .hero a { text-decoration: none; }

.md-typeset a.hero__btn--primary {
  background: var(--md-default-fg-color);
  border-color: var(--md-default-fg-color);
  color: var(--md-default-bg-color);
}

.md-typeset a.hero__btn:hover { opacity: .8; }

.md-typeset dl.hero__specs {
  display: flex;
  flex-wrap: wrap;
  gap: .55rem;
  margin: 0;
}

.md-typeset .hero__specs > div {
  align-items: baseline;
  gap: .45rem;
  padding: .5rem .7rem;
  border: 1px solid rgba(196, 99, 63, .42);
  border-radius: 6px;
  background: rgba(30, 30, 30, .82);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .05);
  font-size: .55rem;
}

.md-typeset .hero__specs dt {
  font-family: "Geist Mono", monospace;
  font-weight: 500;
  line-height: 1.3;
  letter-spacing: .02em;
  color: #c4633f;
}

.md-typeset .hero__specs dd {
  margin: 0;
  font-size: inherit;
  color: #f3f3f3;
}

.md-typeset .hero__typed {
  display: block;
  min-height: 1.2em;
  font-family: "JetBrains Mono", monospace;
  letter-spacing: -0.04em;
  color: #c4633f;
}

.hero__typed::after {
  content: "";
  display: inline-block;
  width: .5ch;
  height: .9em;
  margin-left: .1em;
  vertical-align: -.08em;
  background: currentColor;
  animation: hero-blink 1s steps(2, start) infinite;
}

@keyframes hero-blink { to { visibility: hidden; } }

@media (prefers-reduced-motion: reduce) {
  .hero__typed::after { display: none; }
}

.md-typeset figure.hero-figure {
  display: block;
  width: 100%;
  margin: 0 0 2.5rem;
}

.md-typeset .hero-figure img {
  display: block;
  border-radius: 10px;
}

.md-typeset .hero-figure figcaption {
  max-width: none;
  margin: .6rem auto 0;
  font-style: normal;
  color: var(--md-default-fg-color--light);
}

.md-typeset .hero {
  padding: 3rem 2rem 2.5rem;
  border: 0;
  border-radius: 12px;
  background:
    linear-gradient(90deg, rgba(8,9,12,.92), rgba(8,9,12,.55)),
    url("images/hero-bg.jpg") center / cover no-repeat;
  --md-default-fg-color: #fff;
  --md-default-fg-color--light: #d8d9df;
  --md-default-fg-color--lighter: rgba(255,255,255,.4);
  --md-default-bg-color: #0b0c10;
}

.md-typeset .hero {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  background: var(--hero-bg);
  --hero-bg: #fff;
  --md-default-fg-color: #17191c;
  --md-default-fg-color--light: #555b63;
  --md-default-fg-color--lighter: rgba(23, 25, 28, .4);
  --md-default-bg-color: #fff;
}

[data-md-color-scheme="slate"] .md-typeset .hero {
  --hero-bg: #0b0c10;
  --md-default-fg-color: #fff;
  --md-default-fg-color--light: #d8d9df;
  --md-default-fg-color--lighter: rgba(255, 255, 255, .4);
  --md-default-bg-color: #0b0c10;
}

.md-typeset .hero::before {
  content: "";
  position: absolute;
  inset: 0 0 0 30%;
  z-index: -1;
  background: url("https://upload.wikimedia.org/wikipedia/commons/a/af/Willem_van_de_Velde_%28II%29_-_Het_kanonschot_-_Google_Art_Project.jpg") center / cover no-repeat;
  opacity: .75;
  -webkit-mask-image: radial-gradient(ellipse at 65% 45%, #000 25%, transparent 72%);
  mask-image: radial-gradient(ellipse at 65% 45%, #000 25%, transparent 72%);
}

@media (max-width: 600px) {
  .md-typeset .hero::before { inset: 0; opacity: .3; }
}

.md-typeset .hero {
  min-height: calc(100vh - 5rem);
  min-height: calc(100svh - 5rem);
  border-bottom: 1px solid var(--md-default-fg-color--lightest);
}

@media screen and (min-width: 76.25em) {
  .md-typeset .hero {
    min-height: calc(100vh - 7.4rem);
    min-height: calc(100svh - 7.4rem);
  }
}

.md-typeset .hero::before {
  inset: 0 0 auto 30%;
  height: 100%;
  background-image: url("images/hero-ship.png");
  background-size: 107% auto;
  background-repeat: no-repeat;
  background-position: right 0 bottom -188px;
  -webkit-mask-image:
    linear-gradient(to right, transparent 0%, black 40%, black 60%, transparent 100%),
    linear-gradient(to bottom, black 96%, transparent);
  -webkit-mask-composite: source-in;
  mask-image:
    linear-gradient(to right, transparent 0%, black 40%, black 60%, transparent 100%),
    linear-gradient(to bottom, black 96%, transparent);
  mask-composite: intersect;
}

.md-typeset .hero__title,
.md-typeset .hero__lead { max-width: min(100%, 26rem); }

.md-typeset .hero__actions,
.md-typeset .hero__specs { max-width: 55%; }

@media (max-width: 760px) {
  .md-typeset .hero { padding-bottom: 16rem; }
  .md-typeset .hero::before { inset: auto 0 0 0; width: 100%; height: 16rem; opacity: 1; }
  .md-typeset .hero__actions,
  .md-typeset .hero__specs { max-width: 100%; }
}
</style>

<div class="hero" markdown>

<h1 class="hero__title" aria-label="Ask your codebase and documentation. Get answers with sources.">
  <span aria-hidden="true">Ask your <span class="hero__typed">codebase</span> Get answers with sources.</span>
</h1>

A local RAG pipeline for Python and Markdown, built from scratch.
Retrieval and generation run on your own machine.
{ .hero__lead }

<div class="hero__actions" markdown>
[Get started](Installation.md){ .hero__btn .hero__btn--primary }
[See the architecture](Architecture.md){ .hero__btn }
</div>

<dl class="hero__specs">
  <div><dt>Retrieval</dt><dd>BM25, semantic and hybrid</dd></div>
  <div><dt>Model</dt><dd>Qwen, running locally</dd></div>
  <div><dt>Interfaces</dt><dd>CLI and FastAPI</dd></div>
</dl>

</div>

<script>
(() => {
  const el = document.querySelector(".hero__typed");
  if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const words = ["codebase", "documentation"];
  let word = 0, length = words[0].length, deleting = true;

  function tick() {
    if (!el.isConnected) return;
    length += deleting ? -1 : 1;
    el.textContent = words[word].slice(0, length);

    let delay = deleting ? 40 : 80;
    if (!deleting && length === words[word].length) {
      deleting = true;
      delay = 1800;
    } else if (deleting && length === 0) {
      deleting = false;
      word = (word + 1) % words.length;
      delay = 350;
    }
    setTimeout(tick, delay);
  }

  setTimeout(tick, 1800);
})();
</script>


## End-to-end flow

```mermaid
flowchart LR
  C[Python and Markdown corpus] --> P[Chunkers]
  P --> J[Persisted chunks]
  J --> I[Lexical, semantic, or hybrid indexes]
  Q[Question] --> R[Retriever]
  I --> R
  R --> S[Ranked source ranges]
  S --> X[Resolve indexed chunks]
  X --> L[Local grounded answer]
  S --> E[Recall at k evaluation]
```

## Project capabilities

- **Lexical retrieval:** BM25 indexes for code, Markdown, or the combined corpus.
- **Semantic retrieval:** normalized Sentence Transformers embeddings in LanceDB.
- **Hybrid retrieval:** reciprocal-rank fusion of lexical and semantic rankings.
- **Answer generation:** source resolution and grounded context for Qwen.
- **Evaluation:** local Recall@k and the external Moulinette workflow.
- **Caching:** SQLite storage of completed retrieval results.
- **HTTP API:** FastAPI search and answer endpoints with health checking.

## Documentation

Start with [installation](Installation.md), then follow [usage](Usage.md).
The [architecture](Architecture.md) page explains the components and data flow.
The [API reference](reference/http-api.md), [CLI reference](reference/cli.md),
and [performance results](Performance.md) cover public interfaces and recorded
measurements.