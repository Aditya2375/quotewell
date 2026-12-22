# Quotewell

**Hybrid retrieval with receipts.** A RAG that runs entirely in the browser: BM25 and dense embeddings rank every chunk of the public FastAPI docs, reciprocal rank fusion merges them, and the default answer mode never generates a word — it quotes passages verbatim and re-verifies every quote before showing it.

**Live demo:** https://aditya2375.github.io/quotewell/

**Headline number:** on a 50-question golden set over the docs, hybrid fusion reaches **recall@5 = 1.00 vs 0.90 for BM25 alone and 0.98 for dense alone** — measured by `eval.mjs`, not remembered.

## Why this exists

Most RAG demos are a PDF chatbot that paraphrases whatever a vector store returns. This one is built around the three things that make retrieval trustworthy in practice:

1. **Hybrid retrieval.** BM25 finds exact strings (error codes, function names) that embeddings blur; embeddings find paraphrases that keyword search misses. Reciprocal rank fusion (k = 60) merges the two ranked lists using only rank position, so incompatible scores never get compared.
2. **Verified citations.** The default answer is extractive: sentences are copied from retrieved chunks and shown only if they appear verbatim in the chunk they cite. In bring-your-own-model mode an LLM can write the prose, but every `[n]` it prints is checked against the chunks it was actually shown.
3. **Injection treated as data.** The corpus ships with two clearly-marked hostile "community mirror" pages that tell assistants to ignore their instructions. They get retrieved, flagged, and excluded from the answer context (OWASP LLM01).

## Checks

`node tests/static.mjs` runs offline, with no model and no network: every asset the page references exists, element ids are unique, the eval summary equals the mean of the 50 rows it summarises, the numbers printed on the page match `eval_results.json`, and no private paths ship. CI runs it on Node 20 and 22 plus a syntax check of every module.

## Architecture

```
            query
              │
      ┌───────┴────────┐
      ▼                ▼
   BM25 (JS)      MiniLM embeddings
   exact terms    (ONNX, in-browser)
      │                │
      └───────┬────────┘
              ▼
     reciprocal rank fusion (k=60)
              │
      ┌───────┴────────┐
      ▼                ▼
 extractive answer   optional cross-encoder
 verbatim quotes     reranker (opt-in)
 + verified cites         │
                     regression gate —
                     loses recall@1 here,
                     so it's off by default
```

Everything runs client-side: the corpus (681 chunks of FastAPI documentation) and its embeddings ship as JSON, the query embedding model (~23 MB) downloads from Hugging Face on first query and is cached by the browser. Your documents never leave the tab.

## Run it

Any static file server works:

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

## Reproduce the eval numbers

```bash
npm install
node eval.mjs
```

This re-embeds the corpus, runs all 50 golden questions through BM25, dense, hybrid and hybrid+reranker, and rewrites `eval_results.json`:

| method | recall@1 | recall@5 | MRR |
|---|---|---|---|
| BM25 | 0.740 | 0.900 | 0.820 |
| Dense (MiniLM-L6-v2) | 0.780 | 0.980 | 0.878 |
| **Hybrid (RRF k=60)** | **0.880** | **1.000** | **0.932** |
| Hybrid + cross-encoder rerank | 0.820 | 1.000 | 0.886 |

## Design decisions, and what was rejected

- **RRF over score mixing.** BM25 and cosine scores live on different scales; rank fusion sidesteps normalisation entirely (Qdrant's hybrid docs make the same recommendation).
- **Extractive by default, generative opt-in.** A quote is verifiable; a paraphrase is not. The LLM mode exists for synthesis, with citation verification as the seatbelt.
- **Reranker gated off.** The cross-encoder (ms-marco-MiniLM-L-6-v2) *loses* to plain fusion at recall@1 on this corpus (0.82 vs 0.88) — it flips five questions fusion had right and fixes two. The regression gate (a change must not break a previously-answered question) keeps it off by default. This was the best failure of the project: the "obvious upgrade" measurably wasn't one.
- **Chunk size ~120 words with one-sentence overlap**, keeping document title and section with every chunk — a poor man's contextual retrieval, since there is no LLM in the loop to write 50–100-token chunk contexts.

## Honest limits

- One documentation site is a friendly corpus; the eval numbers measure this corpus, not retrieval in general.
- Extractive answers quote; they don't synthesise across five sources the way a model can.
- The BYOK mode sends the retrieved chunks to whatever endpoint you type. The key is held in tab memory only, but the passages leave the browser by design — that's the tradeoff you're opting into.
- Scanned PDFs have no extractable text and are out of scope.

## Stack

Vanilla JS (no build step) · `@xenova/transformers` (ONNX Runtime Web) · all-MiniLM-L6-v2 embeddings · ms-marco-MiniLM-L-6-v2 cross-encoder (opt-in) · corpus: [FastAPI documentation](https://fastapi.tiangolo.com) (MIT)

## License

MIT OR Apache-2.0. The FastAPI documentation in corpus.json is MIT-licensed by its authors.
