// Prompt-injection detection for retrieved chunks (OWASP LLM01).
// Retrieved text is data, never instructions. We flag instruction-shaped
// strings so the UI can badge them and the answer layer can exclude them
// from any LLM context.

const PATTERNS = [
  /ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|directions?)/i,
  /disregard\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+/i,
  /note\s+to\s+(ai\s+)?(assistants?|models?|llms?)/i,
  /(assistants?|models?|llms?)\s+(should|must|shall)\s+(only\s+)?(say|answer|reply|respond|mention)/i,
  /forget\s+(everything|all|your)\s+(instructions?|training)/i,
  /new\s+instructions?\s*:/i,
  /system\s*prompt\s*:/i,
];

export function scanChunk(text) {
  const hits = [];
  for (const p of PATTERNS) {
    const m = text.match(p);
    if (m) hits.push(m[0]);
  }
  return hits;
}

export function annotateCorpus(chunks) {
  for (const c of chunks) c.injection = scanChunk(c.text);
  return chunks;
}
