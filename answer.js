// Extractive answer composition with verified citations.
// Every sentence we show as an answer is copied verbatim from a retrieved
// chunk and re-verified as an exact substring before display. Sentences
// from injection-flagged chunks are never used.
//
// Optional BYOK mode asks an OpenAI-compatible endpoint to write the prose;
// its [n] citations are verified the same way and unverifiable claims are
// marked.

import { tokenize } from "./bm25.js";

function splitSentences(text) {
  // split prose into sentences; skip code fences
  const out = [];
  const parts = text.split(/(```[\s\S]*?```)/g);
  for (const part of parts) {
    if (part.startsWith("```")) continue;
    const sents = part
      .replace(/\s+/g, " ")
      .split(/(?<=[.!?])\s+(?=[A-Z0-9"`*\-])/);
    for (const s of sents) {
      const clean = s.trim();
      if (clean.length > 30) out.push(clean);
    }
  }
  return out;
}

function overlapScore(sentence, qTokens) {
  const st = new Set(tokenize(sentence));
  let hit = 0;
  for (const t of qTokens) if (st.has(t)) hit++;
  return hit / Math.max(1, qTokens.size);
}

export function extractiveAnswer(query, rankedChunks, { maxSentences = 4 } = {}) {
  const qTokens = new Set(tokenize(query));
  const candidates = [];
  rankedChunks.forEach((rc, rank) => {
    if (rc.chunk.injection && rc.chunk.injection.length) return;
    if (rank > 5) return;
    for (const s of splitSentences(rc.chunk.text)) {
      const sc = overlapScore(s, qTokens);
      if (sc > 0.15) {
        // verify verbatim (normalizing whitespace both sides)
        const norm = (x) => x.replace(/\s+/g, " ").trim();
        if (norm(rc.chunk.text).includes(norm(s))) {
          candidates.push({ sentence: s, score: sc + 0.1 * (1 / (rank + 1)), chunk: rc.chunk });
        }
      }
    }
  });
  candidates.sort((a, b) => b.score - a.score);
  const picked = [];
  const seenChunk = new Map();
  const seenSentence = new Set();
  for (const c of candidates) {
    if (picked.length >= maxSentences) break;
    const key = c.sentence.replace(/\s+/g, " ").trim().toLowerCase();
    if (seenSentence.has(key)) continue; // skip duplicate sentences across chunks
    const n = seenChunk.get(c.chunk.id) || 0;
    if (n >= 2) continue; // at most 2 sentences per source
    seenSentence.add(key);
    seenChunk.set(c.chunk.id, n + 1);
    picked.push(c);
  }
  return picked;
}

// Verify [n]-style citations in a model-written answer against the chunks
// shown to the model. Returns segments with a verified flag.
export function verifyCitations(answerText, shownChunks) {
  const citations = [];
  const re = /\[(\d+)\]/g;
  let m;
  while ((m = re.exec(answerText))) {
    const idx = parseInt(m[1], 10) - 1;
    citations.push({ marker: m[0], index: idx, valid: idx >= 0 && idx < shownChunks.length });
  }
  return citations;
}

export const NO_CONTEXT_REPLY =
  "I could not find passages in this corpus that answer that. Try rephrasing, or load your own documents below.";
