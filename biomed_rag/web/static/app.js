const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (x) => `${Math.round(x * 100)}%`;
const pts = (x) => { const n = Math.round(x * 100); return `${n >= 0 ? "+" : ""}${n}`; };
let MODE = null;
let EXAMPLES = [];
let TITLES = {};

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {});
  if (!res.ok) {
    // Read the body once: a failure before FastAPI's handler is plain text, not JSON.
    const raw = await res.text().catch(() => "");
    let detail = raw;
    try { detail = JSON.parse(raw).detail || raw; } catch { /* plain text body */ }
    throw new Error(detail || `${res.status} ${res.statusText}`);
  }
  return res.json();
}

function showError(message) {
  const box = $("ask-error");
  box.textContent = message;
  box.hidden = false;
}

function clearError() {
  $("ask-error").hidden = true;
}

function tile(name, before, after) {
  const d = after - before;
  return `<div class="tile"><div class="name">${esc(name)}</div>
    <div class="vals"><span class="from">${pct(before)} &rarr;</span> ${pct(after)}</div>
    <div class="delta">${d >= 0 ? "+" : ""}${Math.round(d * 100)} points</div></div>`;
}

function renderOverview(o) {
  MODE = o.mode;
  EXAMPLES = o.examples;
  $("mode").textContent = o.mode.label;
  $("problem").textContent = o.problem;
  const h = o.headline;
  $("tiles").innerHTML =
    tile(`Recall at ${h.k}, all ${h.questions} labelled questions`, h.before.recall, h.after.recall) +
    tile("Recall on questions that need several papers", h.before.multi_recall, h.after.multi_recall) +
    tile("Ranking quality (nDCG)", h.before.ndcg, h.after.ndcg);
  $("changes").innerHTML = o.changes.map((c) => `<li><b>${esc(c.title)}</b>
      <span class="detail">${esc(c.detail)}</span>
      <span class="gain">Measured: ${pts(c.recall_gain)} points recall,
      ${pts(c.multi_gain)} on multi-paper questions</span></li>`).join("");
  $("examples").innerHTML = o.examples.map((q) =>
    `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("");
  bindAsk($("examples"));
  $("measure-note").textContent =
    `Each row turns off one index decision and re-scores the same ${h.questions} labelled questions at k=${h.k}.`;
  $("ablation").innerHTML = `<tr><th>Variant</th><th class="n">Recall</th><th class="n">nDCG</th>
      <th class="n">MRR</th><th class="n">Multi-paper</th><th>What it means</th></tr>` +
    o.ablation.map((r) => `<tr><td>${esc(r.variant)}</td><td class="n">${r.recall.toFixed(3)}</td>
      <td class="n">${r.ndcg.toFixed(3)}</td><td class="n">${r.mrr.toFixed(3)}</td>
      <td class="n">${r.multi_recall.toFixed(3)}</td><td>${esc(r.note)}</td></tr>`).join("");
  const size = o.corpus.passages
    ? `${o.corpus.documents} documents, ${o.corpus.passages} passages.`
    : `${o.corpus.documents} documents.`;
  $("corpus-note").textContent = `${size} ${o.corpus.note}`;
}

function bindAsk(root) {
  root.querySelectorAll("[data-q]").forEach((b) => b.addEventListener("click", () => {
    $("question").value = b.dataset.q;
    ask();
  }));
}

/* Numbered citations: [PMID 95000241] becomes a pill carrying the position of
   that paper in the source list, which is what the reader scans back to. */
function citeMap(sources) {
  const map = new Map();
  (sources || []).forEach((pmid, i) => map.set(String(pmid), i + 1));
  return map;
}

function withCitations(text, map) {
  // Trailing punctuation is pulled inside the pill's wrapper, otherwise a line
  // break can leave the full stop stranded at the start of the next line.
  return esc(text).replace(/\[PMID (\d+)\](\s*[.,;:)])?/g, (whole, pmid, tail) => {
    const n = map.get(pmid);
    if (!n) return whole;
    const punct = (tail || "").trim();
    return `<span class="cite-group"><span class="cite" title="PMID ${pmid}">${n}</span>${punct}</span>`;
  });
}

function paragraphs(text, map) {
  return String(text).split(/\n{2,}/).filter((p) => p.trim())
    .map((p) => `<p>${withCitations(p.trim(), map)}</p>`).join("");
}

function sourceCards(sources, relevant, map) {
  if (!sources || !sources.length) return "";
  const rel = new Set((relevant || []).map(String));
  return sources.map((pmid) => {
    const key = String(pmid);
    const title = TITLES[key] || `PMID ${pmid}`;
    return `<div class="src${rel.has(key) ? " is-rel" : ""}">
        <div class="src-top"><span class="n">${map.get(key)}</span><span class="src-id">PMID ${esc(pmid)}</span></div>
        <div class="src-title">${esc(title)}</div>
      </div>`;
  }).join("");
}

function related(current) {
  const rest = EXAMPLES.filter((q) => q !== current).slice(0, 4);
  if (!rest.length) return "";
  return `<h3 class="rel-h">Related</h3>` + rest.map((q) =>
    `<button type="button" class="rel-row" data-q="${esc(q)}">
       <span>${esc(q)}</span>
       <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
         <path d="M12 5v14M5 12h14"></path></svg>
     </button>`).join("");
}

function renderAnswer(r) {
  const s = r.answer;
  const map = citeMap(s.sources);
  TITLES = {};
  s.passages.forEach((p) => { TITLES[String(p.pmid)] = p.title; });

  const quality = [
    `<span>Grounded <b>${pct(s.groundedness)}</b></span>`,
    `<span>Cited <b>${pct(s.citation_rate)}</b></span>`,
    s.ndcg === null ? "" : `<span>nDCG <b>${s.ndcg.toFixed(2)}</b></span>`,
    s.recall === null ? "" : `<span class="${s.recall >= 0.99 ? "ok" : "warn"}">Found <b>${pct(s.recall)}</b> of the labelled papers</span>`,
  ].join("");

  const evidence = s.passages.map((p) => `<li class="${p.relevant === null ? "" : p.relevant ? "rel" : "irr"}">
      <div class="t">${esc(p.title)}</div>
      <div class="m">PMID ${esc(p.pmid)} \u00b7 ${r.labelled ? (p.relevant ? "Relevant" : "Not relevant") + " \u00b7 " : ""}${esc(p.section || "abstract")}</div>
      <div>${esc(p.text)}</div></li>`).join("");

  $("tab-source-count").textContent = s.sources.length;
  $("answer-body").innerHTML = `
    <div class="src-block">
      <div class="src-h">Sources</div>
      <div class="sources">${sourceCards(s.sources, r.relevant, map)}</div>
    </div>
    <div class="answer">${paragraphs(s.answer, map)}</div>
    <div class="metrics">${quality}</div>
    ${MODE && MODE.answerer === "extractive" ? `<p class="hint">Offline answer: sentences are quoted from the retrieved passages, so nothing can be stated that the sources do not say. Set ANSWERER and a key in .env to have a model write the prose.</p>` : ""}
    <details class="evidence"><summary>Evidence \u00b7 ${s.passages.length} retrieved passages</summary>
      <ul class="passages">${evidence}</ul></details>`;
  $("related").innerHTML = related(r.question);
  bindAsk($("related"));
}

function openThread() {
  $("hero").hidden = true;
  $("results").hidden = false;
  $("composer-thread").append($("ask-form"), $("ask-error"));
  $("composer-note").textContent = "Ask a follow-up";
  $("question").placeholder = "Ask a follow-up";
}

function closeThread() {
  $("results").hidden = true;
  $("hero").hidden = false;
  $("composer-home").append($("ask-form"), $("ask-error"));
  $("composer-note").textContent = "Every sentence carries a citation you can check";
  $("question").placeholder = "Ask anything about the indexed literature";
  $("question").value = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function ask() {
  const question = $("question").value.trim();
  if (!question) return;
  $("ask-btn").disabled = true;
  clearError();
  try {
    const r = await api("/api/ask", { question, k: Number($("k").value) });
    $("thread-q").textContent = r.question;
    renderAnswer(r);
    openThread();
    $("question").value = "";
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    showError(e.message);
  } finally {
    $("ask-btn").disabled = false;
  }
}

$("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
$("new-thread").addEventListener("click", closeThread);
$("composer-home").append($("ask-form"), $("ask-error"));
api("/api/overview").then(renderOverview).catch(() => { $("mode").textContent = "Backend not reachable"; });
