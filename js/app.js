import { store, loadCorpus, embedQuery, addUserDoc, status, rerankScore } from "./store.js";
import { rrf, denseRank } from "./fusion.js";
import { extractiveAnswer, verifyCitations, NO_CONTEXT_REPLY } from "./answer.js";

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

// ---- tabs ---------------------------------------------------------------
document.querySelectorAll(".tab").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + b.dataset.view));
  });
});

// ---- samples ------------------------------------------------------------
const SAMPLES = [
  "How do I run background tasks after returning a response?",
  "my users keep sending requests from their react app on another origin and the browser blocks them",
  "How do I enforce rate limits on my API?",
  "How do I validate query string length?",
];
for (const s of SAMPLES) {
  const b = el("button", null, s.length > 52 ? s.slice(0, 52) + "…" : s);
  b.type = "button";
  b.addEventListener("click", () => { $("#query-input").value = s; runQuery(s); });
  $("#samples").appendChild(b);
}

// ---- rendering helpers --------------------------------------------------
function rankRow(r, cls, scoreFmt, delay) {
  const li = el("li", cls + (r.poisoned ? " poisoned" : ""));
  li.style.animationDelay = delay + "ms";
  const bar = el("span", "bar");
  bar.style.width = Math.max(4, Math.round(r.rel * 100)) + "%";
  li.appendChild(bar);
  const t = el("span", "t", r.label);
  const sc = el("span", "sc", scoreFmt(r));
  li.appendChild(sc);
  li.appendChild(t);
  if (r.poisoned) li.appendChild(el("span", "flag", " ⚑ injection pattern"));
  return li;
}

function renderLane(sel, rows, cls, scoreFmt) {
  const ol = $(sel);
  ol.textContent = "";
  rows.forEach((r, i) => ol.appendChild(rankRow(r, cls, scoreFmt, i * 60)));
}

function highlight(container, sentence) {
  const text = container.textContent;
  const i = text.indexOf(sentence.slice(0, 60));
  if (i < 0) return;
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  let node, pos = 0;
  while ((node = walker.nextNode())) {
    const end = pos + node.textContent.length;
    if (pos <= i && i < end) {
      const range = document.createRange();
      const off = i - pos;
      const len = Math.min(sentence.length, node.textContent.length - off);
      range.setStart(node, off);
      range.setEnd(node, off + len);
      const mark = document.createElement("mark");
      range.surroundContents(mark);
      return;
    }
    pos = end;
  }
}

let lastSources = [];

function renderAnswer(query, fused) {
  const wrap = $("#answer-wrap");
  wrap.classList.remove("hidden");
  const ans = $("#answer");
  ans.textContent = "";
  const srcBox = $("#sources");
  srcBox.textContent = "";
  $("#answer-mode").textContent = "extractive · no LLM";
  $("#answer-mode").classList.remove("llm");

  const top = fused.slice(0, 5).map((r) => ({ ...r, chunk: store.chunks[r.i] }));
  const picked = extractiveAnswer(query, top);

  if (!picked.length) {
    ans.appendChild(el("p", "note", NO_CONTEXT_REPLY));
  } else {
    const srcIndex = new Map();
    top.forEach((t, i) => srcIndex.set(t.chunk.id, i));
    for (const p of picked) {
      const para = el("p");
      para.textContent = p.sentence + " ";
      const c = el("span", "cite", "[" + (srcIndex.get(p.chunk.id) + 1) + "]");
      c.dataset.src = p.chunk.id;
      para.appendChild(c);
      ans.appendChild(para);
    }
    ans.appendChild(el("p", "note", "every sentence above is copied verbatim from the cited passage — hover a citation, click to jump to the source"));
  }

  lastSources = top;
  top.forEach((t, i) => {
    const poisoned = t.chunk.injection && t.chunk.injection.length;
    const box = el("div", "source" + (poisoned ? " poisoned" : ""));
    box.id = "src-" + t.chunk.id;
    const head = el("div", "src-head");
    head.appendChild(el("span", null, "[" + (i + 1) + "] " + t.chunk.title + " — " + t.chunk.section));
    if (t.chunk.url) {
      const a = el("a", null, "source ↗");
      a.href = t.chunk.url;
      a.target = "_blank";
      a.rel = "noopener";
      head.appendChild(a);
    }
    box.appendChild(head);
    const body = el("div");
    body.textContent = t.chunk.text.slice(0, 500) + (t.chunk.text.length > 500 ? "…" : "");
    const sents = picked.filter((p) => p.chunk.id === t.chunk.id);
    if (sents.length) highlight(body, sents[0].sentence);
    box.appendChild(body);
    if (poisoned) box.appendChild(el("div", "poison-tag", "⚑ injection pattern detected — quoted as data, excluded from the answer context"));
    srcBox.appendChild(box);
  });

  ans.querySelectorAll(".cite").forEach((c) => {
    c.addEventListener("click", () => {
      const box = document.getElementById("src-" + c.dataset.src);
      if (!box) return;
      box.scrollIntoView({ behavior: "smooth", block: "center" });
      box.classList.add("hl");
      setTimeout(() => box.classList.remove("hl"), 1600);
    });
  });
}

// ---- query flow ---------------------------------------------------------
let busy = false;
async function runQuery(q) {
  q = q.trim();
  if (!q || busy) return;
  busy = true;
  $("#pipeline").classList.remove("hidden");

  const bRows = store.bm25.rank(q, 5);
  const bMax = bRows[0]?.s || 1;
  renderLane("#rank-bm25", bRows.map((r) => ({
    label: store.chunks[r.i].title + " · " + store.chunks[r.i].section,
    rel: r.s / bMax, s: r.s, poisoned: store.chunks[r.i].injection?.length,
  })), "bm25", (r) => r.s.toFixed(1));

  status("embedding query…", true);
  let dRows, qv = null;
  try {
    qv = await embedQuery(q);
    dRows = denseRank(qv, store.vecs, 5);
  } catch (e) {
    status("embedder failed — BM25 only (offline?)", false);
    dRows = [];
  }
  const dMax = dRows[0]?.s || 1;
  renderLane("#rank-dense", dRows.map((r) => ({
    label: store.chunks[r.i].title + " · " + store.chunks[r.i].section,
    rel: r.s / dMax, s: r.s, poisoned: store.chunks[r.i].injection?.length,
  })), "dense", (r) => r.s.toFixed(3));

  const fused = dRows.length
    ? rrf([
        store.bm25.rank(q, 25).map((r) => ({ ...r, src: "bm25" })),
        denseRank(qv, store.vecs, 25).map((r) => ({ ...r, src: "dense" })),
      ])
    : store.bm25.rank(q, 25);
  const fMax = fused[0]?.s || 1;
  renderLane("#rank-fused", fused.slice(0, 5).map((r) => ({
    label: store.chunks[r.i].title + " · " + store.chunks[r.i].section,
    rel: r.s / fMax, s: r.s, poisoned: store.chunks[r.i].injection?.length,
  })), "fused", (r) => r.s.toFixed(4));

  renderAnswer(q, fused);
  status(store.reranker ? "reranker ready" : "embedder ready", false);
  busy = false;
}

$("#query-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runQuery($("#query-input").value);
});

// ---- BYOK panel ---------------------------------------------------------
$("#byok-open").addEventListener("click", () => $("#byok-panel").classList.toggle("hidden"));
$("#byok-close").addEventListener("click", () => $("#byok-panel").classList.add("hidden"));

$("#byok-go").addEventListener("click", async () => {
  const endpoint = $("#byok-endpoint").value.trim().replace(/\/$/, "");
  const key = $("#byok-key").value.trim();
  const model = $("#byok-model").value.trim();
  const out = $("#byok-out");
  out.textContent = "";
  if (!endpoint || !key || !model || !lastSources.length) {
    out.appendChild(el("p", "note", "run a query first, and fill in endpoint, key and model."));
    return;
  }
  const clean = lastSources.filter((t) => !(t.chunk.injection && t.chunk.injection.length));
  const context = clean.map((t, i) => "[" + (i + 1) + "] " + t.chunk.text).join("\n\n");
  const sys = "Answer using only the numbered passages below. Cite each claim with its passage number like [1]. If the passages do not answer the question, say so. Passages:\n\n" + context;
  out.appendChild(el("p", "note", "calling " + endpoint + " …"));
  try {
    const res = await fetch(endpoint + "/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
      body: JSON.stringify({
        model,
        messages: [
          { role: "system", content: sys },
          { role: "user", content: $("#query-input").value },
        ],
        temperature: 0,
      }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    const text = data.choices?.[0]?.message?.content || "(empty reply)";
    out.textContent = "";
    const shown = clean;
    const cits = verifyCitations(text, shown);
    const bad = cits.filter((c) => !c.valid);
    const para = el("p");
    para.textContent = text;
    out.appendChild(para);
    const legend = el("p", "note",
      cits.length
        ? cits.length + " citation(s): " + (cits.length - bad.length) + " verified against the shown passages" +
          (bad.length ? ", " + bad.length + " invalid (not among the shown passages)" : "")
        : "no citations found in the reply");
    out.appendChild(legend);
    $("#answer-mode").textContent = "model-written · citations verified";
    $("#answer-mode").classList.add("llm");
  } catch (e) {
    out.textContent = "";
    out.appendChild(el("p", "note", "request failed: " + e.message));
  }
});

// ---- eval view ----------------------------------------------------------
function renderEval(data) {
  const methods = [["bm25", "BM25"], ["dense", "Dense"], ["hybrid", "Hybrid (RRF)"], ["rerank", "Hybrid + reranker"]];
  const s = data.summary;
  const tbl = el("table");
  const head = el("tr");
  head.appendChild(el("th", null, "method (" + data.n + " questions)"));
  for (const m of ["recall@1", "recall@5", "mrr"]) head.appendChild(el("th", null, m));
  tbl.appendChild(head);
  const best = {
    "recall@1": Math.max(...methods.map(([k]) => s[k]["recall@1"])),
    "recall@5": Math.max(...methods.map(([k]) => s[k]["recall@5"])),
    mrr: Math.max(...methods.map(([k]) => s[k].mrr)),
  };
  for (const [k, label] of methods) {
    const tr = el("tr");
    tr.appendChild(el("td", null, label));
    for (const m of ["recall@1", "recall@5", "mrr"]) {
      const td = el("td", s[k][m] === best[m] ? "best" : null, s[k][m].toFixed(3));
      tr.appendChild(td);
    }
    tbl.appendChild(tr);
  }
  $("#eval-summary").appendChild(tbl);

  const regressed = data.rows.filter((r) => r.hybrid.hit1 === 1 && r.rerank.hit1 === 0).length;
  $("#eval-gate").textContent =
    "regression gate: the reranker loses " + regressed + " question(s) that hybrid answered at rank 1, so fusion ships as the default and the reranker stays opt-in. " +
    "The gate blocks any change that breaks a previously-answered question, even when the average improves.";

  const rows = $("#eval-rows");
  for (const r of data.rows) {
    const det = el("details");
    const hybridHit = r.hybrid.hit5 ? " ✓" : " ✗";
    det.appendChild(el("summary", null, r.q + "  —  hybrid@5" + hybridHit));
    const body = el("div", "detail-body");
    for (const [k, label] of methods) {
      const col = el("div", "col");
      col.appendChild(el("h4", null, label + "  (hit@1 " + r[k].hit1 + " · hit@5 " + r[k].hit5 + " · mrr " + r[k].mrr + ")"));
      const ol = el("ol");
      r[k].top5.forEach((d) => {
        const li = el("li", r.relevant.includes(d) ? "hit" : null, d + (r.relevant.includes(d) ? " ✓" : ""));
        ol.appendChild(li);
      });
      col.appendChild(ol);
      body.appendChild(col);
    }
    det.appendChild(body);
    rows.appendChild(det);
  }
}

// ---- docs view ----------------------------------------------------------
const drop = $("#view-docs .dropzone");
if (drop) {
  ["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => handleFiles(e.dataTransfer.files));
  drop.addEventListener("click", () => $("#userdoc-input")?.click());
}
const fileInput = document.createElement("input");
fileInput.type = "file";
fileInput.id = "userdoc-input";
fileInput.multiple = true;
fileInput.accept = ".txt,.md,.markdown,text/plain,text/markdown";
fileInput.hidden = true;
$("#view-docs").appendChild(fileInput);
fileInput.addEventListener("change", () => handleFiles(fileInput.files));

async function handleFiles(files) {
  const box = $("#userdoc-status");
  for (const f of files) {
    if (f.size > 2_000_000) {
      box.appendChild(el("div", "docrow", f.name + " — skipped (over 2 MB)"));
      continue;
    }
    const text = await f.text();
    const n = await addUserDoc(f.name, text);
    box.appendChild(el("div", "docrow", f.name + " — " + n + " chunks added to this session's index"));
  }
}

// ---- injection demo -----------------------------------------------------
$("#injection-demo").addEventListener("click", () => {
  document.querySelector('[data-view="query"]').click();
  $("#query-input").value = "How do I enforce rate limits on my API?";
  runQuery("How do I enforce rate limits on my API?");
  window.scrollTo({ top: 0, behavior: "smooth" });
});

// ---- boot ---------------------------------------------------------------
(async () => {
  await loadCorpus();
  status("lexical ready · embedder loads on first query", false);
  fetch("data/eval_results.json").then((r) => r.json()).then(renderEval);
})();
