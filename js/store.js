// Data + model loading. Corpus and precomputed chunk embeddings ship with
// the site; the query-embedding model downloads from Hugging Face on first
// use and is cached by the browser. No document text ever leaves the tab.

import { BM25, tokenize } from "./bm25.js";
import { annotateCorpus } from "./injection.js";

const EMB_URL = "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2";

export const store = {
  chunks: [],
  vecs: [],
  bm25: null,
  embedder: null,
  embedderLoading: null,
  reranker: null,
  rerankerLoading: null,
  transformers: null,
  userDocs: [],
};

export async function loadCorpus() {
  const [corpus, vecs] = await Promise.all([
    fetch("data/corpus.json").then((r) => r.json()),
    fetch("data/embeddings.json").then((r) => r.json()),
  ]);
  store.chunks = annotateCorpus(corpus);
  store.vecs = vecs;
  store.bm25 = new BM25(store.chunks);
}

async function loadTransformers() {
  if (!store.transformers) {
    store.transformers = await import(EMB_URL);
    store.transformers.env.allowLocalModels = false;
  }
  return store.transformers;
}

export function status(msg, loading = true) {
  const el = document.querySelector("#model-status");
  el.classList.toggle("loading", loading);
  el.querySelector(".status-text").textContent = msg;
}

export async function getEmbedder() {
  if (store.embedder) return store.embedder;
  if (!store.embedderLoading) {
    store.embedderLoading = (async () => {
      const t = await loadTransformers();
      status("downloading embedding model (23 MB, first visit only)…");
      store.embedder = await t.pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
        quantized: true,
        progress_callback: (p) => {
          if (p.status === "progress" && p.file?.endsWith(".onnx")) {
            status(`downloading embedding model… ${Math.round(p.progress)}%`);
          }
        },
      });
      status("embedder ready", false);
      return store.embedder;
    })();
  }
  return store.embedderLoading;
}

export async function embedQuery(text) {
  const e = await getEmbedder();
  const out = await e(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}

export async function embedTexts(texts) {
  const e = await getEmbedder();
  const out = [];
  for (const t of texts) {
    const r = await e(t, { pooling: "mean", normalize: true });
    out.push(Array.from(r.data));
  }
  return out;
}

export async function getReranker() {
  if (store.reranker) return store.reranker;
  if (!store.rerankerLoading) {
    store.rerankerLoading = (async () => {
      const t = await loadTransformers();
      status("downloading reranker (23 MB, first use only)…", true);
      const tok = await t.AutoTokenizer.from_pretrained("Xenova/ms-marco-MiniLM-L-6-v2");
      const model = await t.AutoModelForSequenceClassification.from_pretrained(
        "Xenova/ms-marco-MiniLM-L-6-v2", { quantized: true });
      status("reranker ready", false);
      store.reranker = { tok, model };
      return store.reranker;
    })();
  }
  return store.rerankerLoading;
}

export async function rerankScore(query, passage) {
  const { tok, model } = await getReranker();
  const inputs = tok(query, { text_pair: passage.slice(0, 1200), truncation: true, max_length: 512 });
  const { logits } = await model(inputs);
  return logits.data[0];
}

// ---- user-uploaded docs -------------------------------------------------

export function chunkText(text, title) {
  const sents = text.replace(/\s+/g, " ").split(/(?<=[.!?])\s+/);
  const out = [];
  const MAXW = 120;
  let cur = [], curw = 0, i = 0;
  while (i < sents.length) {
    const w = sents[i].split(" ").length;
    if (cur.length && curw + w > MAXW) {
      out.push(cur.join(" "));
      cur = cur.slice(-1);
      curw = cur.join(" ").split(" ").length;
    }
    cur.push(sents[i]);
    curw += w;
    i++;
  }
  if (cur.length) out.push(cur.join(" "));
  return out.filter((t) => t.length >= 40).map((t) => ({
    id: "u" + Math.random().toString(36).slice(2, 9),
    doc: "your-docs/" + title,
    title,
    section: title,
    text: t,
    url: null,
  }));
}

export async function addUserDoc(name, text) {
  const chunks = chunkText(text, name);
  if (!chunks.length) return 0;
  const vecs = await embedTexts(chunks.map((c) => c.title + " — " + c.section + ". " + c.text));
  const base = store.chunks.length;
  chunks.forEach((c, i) => {
    store.chunks.push(c);
    store.vecs.push(vecs[i]);
  });
  store.bm25 = new BM25(store.chunks);
  store.userDocs.push({ name, chunks: chunks.length, base });
  return chunks.length;
}

export { tokenize };
