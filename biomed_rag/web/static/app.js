const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (x) => `${Math.round(x * 100)}%`;
const pts = (x) => { const n = Math.round(x * 100); return `${n >= 0 ? "+" : ""}${n}`; };
let MODE = null;
let TITLES = {};

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {});
  if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
  return res.json();
}

function tile(name, before, after) {
  const d = after - before;
  return `<div class="tile"><div class="name">${esc(name)}</div>
    <div class="vals"><span class="from">${pct(before)} &rarr;</span> ${pct(after)}</div>
    <div class="delta">${d >= 0 ? "+" : ""}${Math.round(d * 100)} points</div></div>`;
}

function renderOverview(o) {
  MODE = o.mode;
  $("mode").textContent = o.mode.label;
  $("problem").textContent = o.problem;
  const h = o.headline;
  $("tiles").innerHTML =
    tile(`Recall at ${h.k}, all ${o.corpus.questions} labelled questions`, h.before.recall, h.after.recall) +
    tile("Recall on questions that need several papers", h.before.multi_recall, h.after.multi_recall) +
    tile("Ranking quality (nDCG)", h.before.ndcg, h.after.ndcg);
  $("changes").innerHTML = o.changes.map((c) => `<li><b>${esc(c.title)}</b>
      <span class="detail">${esc(c.detail)}</span>
      <span class="gain">Measured: ${pts(c.recall_gain)} points recall,
      ${pts(c.multi_gain)} on multi-paper questions</span></li>`).join("");
  $("examples").innerHTML = o.examples.map((q) =>
    `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("");
  document.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => {
    $("question").value = b.dataset.q; ask();
  }));
  $("measure-note").textContent =
    `Each row turns off one index decision and re-scores the same ${o.corpus.questions} labelled questions at k=${h.k}.`;
  $("ablation").innerHTML = `<tr><th>Variant</th><th class="n">Recall</th><th class="n">nDCG</th>
      <th class="n">MRR</th><th class="n">Multi-paper</th><th>What it means</th></tr>` +
    o.ablation.map((r) => `<tr><td>${esc(r.variant)}</td><td class="n">${r.recall.toFixed(3)}</td>
      <td class="n">${r.ndcg.toFixed(3)}</td><td class="n">${r.mrr.toFixed(3)}</td>
      <td class="n">${r.multi_recall.toFixed(3)}</td><td>${esc(r.note)}</td></tr>`).join("");
  $("corpus-note").textContent = `${o.corpus.documents} documents. ${o.corpus.note}`;
}

/* Numbered citations: [PMID 95000241] becomes a pill carrying the position of
   that paper in this side's source list, which is what the reader scans back to. */
function citeMap(sources) {
  const map = new Map();
  (sources || []).forEach((pmid, i) => map.set(String(pmid), i + 1));
  return map;
}

function withCitations(text, map) {
  return esc(text).replace(/\[PMID (\d+)\]/g, (whole, pmid) => {
    const n = map.get(pmid);
    return n ? `<span class="cite" title="PMID ${pmid}">${n}</span>` : whole;
  });
}

function sourceStrip(sources, relevant, map) {
  if (!sources || !sources.length) return "";
  const rel = new Set((relevant || []).map(String));
  const items = sources.map((pmid) => {
    const n = map.get(String(pmid));
    const title = TITLES[String(pmid)] || `PMID ${pmid}`;
    const short = title.length > 46 ? `${title.slice(0, 46)}\u2026` : title;
    return `<div class="src${rel.has(String(pmid)) ? " is-rel" : ""}" title="PMID ${esc(pmid)} \u00b7 ${esc(title)}">
      <span class="n">${n}</span><span>${esc(short)}</span></div>`;
  }).join("");
  return `<div class="src-h">Sources \u00b7 ${sources.length}</div><div class="sources">${items}</div>`;
}

function side(s, labelled, relevant) {
  const map = citeMap(s.sources);
  const score = s.recall === null ? "" :
    `<span class="score ${s.recall >= 0.99 ? "hi" : "lo"}">Found ${pct(s.recall)} of the right papers</span>`;
  const items = s.passages.map((p) => `<li class="${p.relevant === null ? "" : p.relevant ? "rel" : "irr"}">
      <div class="t">${esc(p.title)}</div>
      <div class="m">PMID ${esc(p.pmid)} \u00b7 ${labelled ? (p.relevant ? "Relevant" : "Not relevant") + " \u00b7 " : ""}${esc(p.section || "abstract")}</div>
      <div>${esc(p.text)}</div></li>`).join("");
  const metrics = `<div class="metrics">
      <span>Grounded <b>${pct(s.groundedness)}</b></span>
      <span>Cited <b>${pct(s.citation_rate)}</b></span>
      ${s.ndcg === null ? "" : `<span>nDCG <b>${s.ndcg.toFixed(2)}</b></span>`}
    </div>`;
  return `<header><h3>${esc(s.label)}</h3>${score}</header>
    <p class="desc">${esc(s.description)}</p>
    ${sourceStrip(s.sources, relevant, map)}
    <div class="answer"><p>${withCitations(s.answer, map)}</p></div>
    ${metrics}
    ${MODE && MODE.answerer === "extractive" ? `<p class="hint">Offline answer: sentences quoted from the retrieved passages, so it shows what was found rather than writing a summary. Set ANSWERER in .env to have a model write it.</p>` : ""}
    <div class="pass-h">Retrieved passages</div>
    <ul class="passages">${items}</ul>`;
}

async function ask() {
  const question = $("question").value.trim();
  if (!question) return;
  $("ask-btn").disabled = true;
  try {
    const r = await api("/api/compare", { question, k: Number($("k").value) });
    TITLES = {};
    [r.before, r.after].forEach((s) => s.passages.forEach((p) => { TITLES[String(p.pmid)] = p.title; }));
    $("thread-q").textContent = r.question;
    $("labelled").textContent = r.labelled
      ? `Labelled question (${r.kind}): ${r.relevant.length} paper(s) are marked relevant, shown in green.`
      : "Free-text question: no labels, so relevance is not scored.";
    $("before").innerHTML = side(r.before, r.labelled, r.relevant);
    $("after").innerHTML = side(r.after, r.labelled, r.relevant);
    $("results").hidden = false;
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    alert(e.message);
  } finally {
    $("ask-btn").disabled = false;
  }
}

$("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
$("new-thread").addEventListener("click", () => {
  $("question").value = "";
  $("results").hidden = true;
  $("question").focus();
  window.scrollTo({ top: 0, behavior: "smooth" });
});
api("/api/overview").then(renderOverview).catch(() => { $("mode").textContent = "Backend not reachable"; });
