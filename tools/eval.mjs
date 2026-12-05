// Eval harness: computes recall@k / MRR for BM25 vs dense vs RRF hybrid vs
// hybrid+rerank over the golden set, and writes data/embeddings.json +
// data/eval_results.json. Run with node from /tmp/ragwork.
import { pipeline, env, AutoTokenizer, AutoModelForSequenceClassification } from "@xenova/transformers";
env.allowRemoteModels = true;
env.localModelPath = "./models/"; // optional: place models here to run offline
env.remoteHost = "https://huggingface.co";
import { BM25 } from "../js/bm25.js";
import { rrf, denseRank, hitAt, mrr } from "../js/fusion.js";
import { annotateCorpus } from "../js/injection.js";
import fs from "node:fs";

const corpus = annotateCorpus(JSON.parse(fs.readFileSync("../data/corpus.json", "utf8")));
const golden = JSON.parse(fs.readFileSync("../data/golden.json", "utf8"));

const EMB_MODEL = "Xenova/all-MiniLM-L6-v2";
const RERANK_MODEL = "Xenova/ms-marco-MiniLM-L6-v2";

console.log("loading embedder...");
const embedder = await pipeline("feature-extraction", EMB_MODEL, { quantized: true });
async function embed(texts) {
  const out = [];
  for (const t of texts) {
    const r = await embedder(t, { pooling: "mean", normalize: true });
    out.push(Array.from(r.data));
  }
  return out;
}

console.log("embedding corpus (" + corpus.length + " chunks)...");
const corpusTexts = corpus.map((c) => c.title + " — " + c.section + ". " + c.text);
const corpusVecs = await embed(corpusTexts);
fs.writeFileSync(
  "../data/embeddings.json",
  JSON.stringify(corpusVecs.map((v) => v.map((x) => Math.round(x * 1e5) / 1e5)))
);
console.log("embeddings saved");

console.log("embedding queries...");
const queryVecs = await embed(golden.map((g) => g.q));

console.log("loading reranker...");
const rrTok = await AutoTokenizer.from_pretrained("Xenova/ms-marco-MiniLM-L-6-v2");
const rrModel = await AutoModelForSequenceClassification.from_pretrained("Xenova/ms-marco-MiniLM-L-6-v2", { quantized: true });
async function reranker(q, pair) {
  const inputs = rrTok(q, { text_pair: pair, truncation: true, max_length: 512 });
  const { logits } = await rrModel(inputs);
  return logits.data[0];
}

const bm25 = new BM25(corpus);
const rows = [];
const agg = { bm25: { h1: 0, h5: 0, m: 0 }, dense: { h1: 0, h5: 0, m: 0 }, hybrid: { h1: 0, h5: 0, m: 0 }, rerank: { h1: 0, h5: 0, m: 0 } };

for (let qi = 0; qi < golden.length; qi++) {
  const g = golden[qi];
  const b = bm25.rank(g.q, 25).map((r) => ({ ...r, src: "bm25" }));
  const d = denseRank(queryVecs[qi], corpusVecs, 25).map((r) => ({ ...r, src: "dense" }));
  const fused = rrf([b, d]);
  // rerank top 25 of fused with cross-encoder
  const top = fused.slice(0, 25);
  const rr = [];
  for (const t of top) {
    const logit = await reranker(g.q, corpus[t.i].text.slice(0, 1200));
    rr.push({ i: t.i, s: logit, sources: t.sources });
  }
  rr.sort((a, b) => b.s - a.s || a.i - b.i);
  const views = { bm25: b, dense: d, hybrid: fused, rerank: rr };
  const row = { q: g.q, relevant: g.relevant };
  for (const k of Object.keys(views)) {
    const v = views[k];
    row[k] = {
      hit1: hitAt(v, g.relevant, corpus, 1),
      hit5: hitAt(v, g.relevant, corpus, 5),
      mrr: +mrr(v, g.relevant, corpus).toFixed(3),
      top5: v.slice(0, 5).map((r) => corpus[r.i].doc),
    };
    agg[k].h1 += row[k].hit1; agg[k].h5 += row[k].hit5; agg[k].m += row[k].mrr;
  }
  rows.push(row);
  if ((qi + 1) % 10 === 0) console.log(`${qi + 1}/${golden.length}`);
}
const n = golden.length;
const summary = {};
for (const k of Object.keys(agg)) {
  summary[k] = {
    "recall@1": +(agg[k].h1 / n).toFixed(3),
    "recall@5": +(agg[k].h5 / n).toFixed(3),
    mrr: +(agg[k].m / n).toFixed(3),
  };
}
fs.writeFileSync("../data/eval_results.json", JSON.stringify({ n, summary, rows }, null, 1));
console.log(JSON.stringify(summary, null, 1));
// regression gate: every query that hybrid answered at rank 1 must keep it under rerank
const worse = rows.filter((r) => r.hybrid.hit1 === 1 && r.rerank.hit1 === 0).map((r) => r.q);
console.log("rerank regressions:", worse.length, worse);
console.log("EVAL DONE");
