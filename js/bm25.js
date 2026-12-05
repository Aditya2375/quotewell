// BM25 lexical retrieval over the chunk corpus. No dependencies.

const TOKEN_RE = /[a-z0-9]+(?:[-_./][a-z0-9]+)*/g;

export function tokenize(text) {
  const raw = text.toLowerCase().match(TOKEN_RE) || [];
  const out = [];
  for (const t of raw) {
    out.push(t);
    // also index the pieces of compound tokens (path_operation -> path, operation)
    if (/[-_./]/.test(t)) {
      for (const p of t.split(/[-_./]+/)) {
        if (p.length > 1) out.push(p);
      }
    }
  }
  return out;
}

export class BM25 {
  constructor(chunks, { k1 = 1.5, b = 0.75 } = {}) {
    this.k1 = k1;
    this.b = b;
    this.chunks = chunks;
    this.tf = new Array(chunks.length);
    this.len = new Array(chunks.length);
    this.df = new Map();
    let total = 0;
    chunks.forEach((c, i) => {
      const toks = tokenize(c.title + " " + c.section + " " + c.text);
      const counts = new Map();
      for (const t of toks) counts.set(t, (counts.get(t) || 0) + 1);
      this.tf[i] = counts;
      this.len[i] = toks.length;
      total += toks.length;
      for (const t of counts.keys()) this.df.set(t, (this.df.get(t) || 0) + 1);
    });
    this.avgdl = total / chunks.length || 1;
    this.N = chunks.length;
  }

  idf(t) {
    const df = this.df.get(t) || 0;
    // Robertson-Sparck Jones idf, floored at 0 for very common terms
    return Math.max(0, Math.log((this.N - df + 0.5) / (df + 0.5)));
  }

  score(query) {
    const q = tokenize(query);
    const scores = new Array(this.N).fill(0);
    for (const t of q) {
      const idf = this.idf(t);
      if (idf === 0) continue;
      for (let i = 0; i < this.N; i++) {
        const f = this.tf[i].get(t);
        if (!f) continue;
        const norm = 1 - this.b + (this.b * this.len[i]) / this.avgdl;
        scores[i] += idf * ((f * (this.k1 + 1)) / (f + this.k1 * norm));
      }
    }
    return scores;
  }

  rank(query, top = 25) {
    return this.score(query)
      .map((s, i) => ({ i, s }))
      .filter((r) => r.s > 0)
      .sort((a, b) => b.s - a.s || a.i - b.i)
      .slice(0, top);
  }
}
