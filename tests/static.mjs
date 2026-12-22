// Offline checks for the shipped site and the shipped eval numbers.
// No network, no model: it verifies what is committed, not what the model does.
import { readFileSync, existsSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";

const root = new URL("..", import.meta.url).pathname;
let failed = 0;
const ok = (cond, name) => { if (cond) console.log("ok - " + name); else { failed++; console.error("FAIL " + name); } };

const html = readFileSync(join(root, "index.html"), "utf8");

// 1. every local asset the page references exists
const refs = [...html.matchAll(/(?:src|href)="([^"#:]+)"/g)].map((m) => m[1]).filter((u) => !u.startsWith("//"));
for (const r of refs) ok(existsSync(join(root, r)), `asset exists: ${r}`);
ok(refs.includes("app.js") && refs.includes("app.css"), "app.js and app.css are referenced");

// 2. ids are unique (a duplicated id silently breaks getElementById)
const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
const dupes = ids.filter((id, i) => ids.indexOf(id) !== i);
ok(dupes.length === 0, "no duplicate element ids" + (dupes.length ? ": " + dupes.join(", ") : ""));

// 3. the eval summary is the arithmetic mean of the rows it claims to summarise
const res = JSON.parse(readFileSync(join(root, "eval_results.json"), "utf8"));
ok(Array.isArray(res.rows) && res.rows.length === res.n, `rows match n (${res.n})`);
for (const method of ["bm25", "dense", "hybrid", "rerank"]) {
  const rows = res.rows.map((r) => r[method]);
  ok(rows.every(Boolean), `${method}: every row has a result`);
  const mean = (k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
  for (const [key, field] of [["recall@1", "hit1"], ["recall@5", "hit5"], ["mrr", "mrr"]]) {
    const want = res.summary[method][key];
    const got = Math.round(mean(field) * 1000) / 1000;
    ok(Math.abs(got - want) <= 0.005, `${method} ${key}: summary ${want} vs recomputed ${got}`);
  }
}

// 4. the numbers the page claims are the numbers the file holds
const claimed = [["1.00", res.summary.hybrid["recall@5"]], ["0.88", res.summary.hybrid["recall@1"]], ["0.886", res.summary.rerank.mrr], ["0.90", res.summary.bm25["recall@5"]], ["0.98", res.summary.dense["recall@5"]], ["0.932", res.summary.hybrid.mrr]];
for (const [text, value] of claimed) ok(html.includes(text), `page shows ${text}`) && ok(String(value) === text || value.toFixed(2) === text || value.toFixed(3) === text, `${text} matches eval_results.json (${value})`);

// 5. no private paths in the shipped code and markup (corpus text legitimately contains /tmp/ examples)
for (const f of readdirSync(root)) {
  if (!/\.(js|html|css)$/.test(f)) continue;
  const body = readFileSync(join(root, f), "utf8");
  ok(!/(\/home\/|\/tmp\/|BEGIN [A-Z ]*PRIVATE KEY)/i.test(body), `no private paths in ${f}`);
}

console.log(failed ? `static: ${failed} FAILURES` : "static: all checks pass");
process.exit(failed ? 1 : 0);
