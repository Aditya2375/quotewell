// Reciprocal rank fusion and score helpers.

export function rrf(rankings, k = 60) {
  const score = new Map();
  const seen = new Map();
  for (const ranking of rankings) {
    ranking.forEach((r, pos) => {
      score.set(r.i, (score.get(r.i) || 0) + 1 / (k + pos + 1));
      if (!seen.has(r.i)) seen.set(r.i, {});
      seen.get(r.i)[r.src] = { rank: pos + 1, score: r.s };
    });
  }
  return [...score.entries()]
    .map(([i, s]) => ({ i, s, sources: seen.get(i) }))
    .sort((a, b) => b.s - a.s || a.i - b.i);
}

export function denseRank(queryVec, corpusVecs, top = 25) {
  const scores = new Array(corpusVecs.length);
  for (let i = 0; i < corpusVecs.length; i++) {
    const v = corpusVecs[i];
    let s = 0;
    for (let j = 0; j < queryVec.length; j++) s += queryVec[j] * v[j];
    scores[i] = { i, s };
  }
  scores.sort((a, b) => b.s - a.s || a.i - b.i);
  return scores.slice(0, top);
}

export function hitAt(rankings, relevantDocs, chunks, k) {
  const set = new Set(relevantDocs);
  for (const r of rankings.slice(0, k)) {
    if (set.has(chunks[r.i].doc)) return 1;
  }
  return 0;
}

export function mrr(rankings, relevantDocs, chunks) {
  const set = new Set(relevantDocs);
  for (let p = 0; p < rankings.length; p++) {
    if (set.has(chunks[rankings[p].i].doc)) return 1 / (p + 1);
  }
  return 0;
}
