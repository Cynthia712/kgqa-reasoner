const $ = (s) => document.querySelector(s);

const REL_CN = {
  starred_actors: "参演", directed_by: "执导", written_by: "编剧", release_year: "上映年份",
  has_genre: "类型", has_tags: "标签", in_language: "语言",
  has_imdb_rating: "IMDb 评分", has_imdb_votes: "IMDb 票数"
};
const relLabel = (r) => {
  if (!r) return "";
  const rev = r.startsWith("~");
  const base = rev ? r.slice(1) : r;
  return (rev ? "反向·" : "") + (REL_CN[base] || base);
};

async function loadExamples() {
  const box = $("#examples");
  const data = await (await fetch("/api/examples")).json();
  Object.entries(data).forEach(([hop, items]) => {
    items.slice(0, 2).forEach((it) => {
      const el = document.createElement("div");
      el.className = "chip";
      el.title = it.q;
      el.innerHTML = `<b>${hop}</b>${it.q}`;
      el.onclick = () => { $("#q").value = it.q; ask(); };
      box.appendChild(el);
    });
  });
}

async function loadStats() {
  const s = await (await fetch("/api/stats")).json();
  const cells = [
    ["三元组", s.triples.toLocaleString()],
    ["实体", s.entities.toLocaleString()],
    ["关系类型", Object.keys(s.relation_counts).length],
    ["模板索引", s.templates],
    ["校准温度 T", s.calibrator.temperature.toFixed(2)],
    ["GA 适应度", s.ga && s.ga.fitness !== undefined ? s.ga.fitness : "—"],
  ];
  $("#stats").innerHTML = cells.map(([k, v]) =>
    `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
}

function renderPath(head, chain) {
  const wrap = $("#path");
  if (!head) { wrap.innerHTML = '<span class="muted">未能链接到实体</span>'; return; }
  let html = `<div class="node head">${head.name}</div>`;
  chain.forEach((c) => {
    html += `<span class="edge">—${relLabel(c)}→</span>`;
  });
  html += `<div class="node">答案</div>`;
  wrap.innerHTML = html;
}

async function ask() {
  const question = $("#q").value.trim();
  if (!question) return;
  $("#go").disabled = true;
  $("#verdict").textContent = "推理中…";
  $("#verdict").className = "verdict";
  try {
    const res = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode: $("#mode").value }),
    });
    const d = await res.json();
    $("#latency").textContent = `耗时 ${d.latency_ms} ms`;

    // 答案区
    const a = d.answer;
    const v = $("#verdict");
    if (a.abstained) {
      v.textContent = `拒答（${a.reason}）：置信度或证据不足，避免给出幻觉答案`;
      v.className = "verdict warn";
      $("#entities").innerHTML = "";
    } else {
      v.textContent = `命中 ${a.size} 个答案`;
      v.className = "verdict ok";
      $("#entities").innerHTML = a.entities.map((e) => `<li>${e}</li>`).join("");
    }
    $("#reason").textContent = a.abstained ? "" :
      `推理链：${a.chain.join(" → ")}｜线索覆盖率 ${a.coverage}`;

    // 置信度
    const conf = $("#confidence");
    if (a.confidence !== null && a.confidence !== undefined) {
      conf.classList.remove("hidden");
      conf.querySelector("i").style.width = Math.min(100, a.confidence * 100) + "%";
      conf.querySelector(".conftext").textContent =
        `置信度 ${a.confidence.toFixed(3)}｜检索模板命中：${d.retrieval.matched ? "是（" + d.retrieval.templates_seen + " 条历史样本）" : "否"}`;
    } else conf.classList.add("hidden");

    renderPath(d.head, a.chain);

    // 线索
    if (d.head) {
      $("#head").innerHTML = `头实体：<b>${d.head.name}</b> <span>类型 ${d.head.type}｜度 ${d.head.degree}</span>`;
    } else $("#head").innerHTML = '<span class="muted">未识别到头实体</span>';
    const cues = Object.entries(d.cues || {});
    $("#cues").innerHTML = cues.length
      ? cues.map(([r, s]) => `<div class="cue"><b>${REL_CN[r] || r}</b> ${s.toFixed(2)}</div>`).join("")
      : '<span class="muted">无显著线索词</span>';

    // 候选
    $("#candbody").innerHTML = (d.candidates || []).map((c) => `
      <tr>
        <td class="mono">${c.chain.join(" → ")}</td>
        <td>${c.score.toFixed(3)}</td>
        <td>${c.retr.toFixed(2)}</td>
        <td>${c.size}</td>
        <td>${c.answers.slice(0, 3).join("、") || '<span class="muted">空</span>'}</td>
      </tr>`).join("") || '<tr><td colspan="5" class="muted">无候选</td></tr>';
  } catch (e) {
    $("#verdict").textContent = "请求失败：" + e;
    $("#verdict").className = "verdict bad";
  } finally {
    $("#go").disabled = false;
  }
}

$("#go").onclick = ask;
$("#q").addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });
$("#mode").onchange = () => { if ($("#q").value.trim()) ask(); };
loadExamples();
loadStats();

/* 自动演示模式：浏览器打开 http://127.0.0.1:5000/?demo=1 即自动逐题演示，用于录屏 */
const DEMO_SEQ = [
  { q: "what films did [Michelle Trachtenberg] star in", hold: 6000 },
  { q: "which person directed the movies starred by [John Krasinski]", hold: 6500 },
  { q: "the films that share directors with the film [Catch Me If You Can] were in which languages", hold: 9000 },
  { q: "who starred movies for the director of [Written on the Wind]", hold: 9000 },
  { q: "who directed [The Nonexistent Movie Of Atlantis]", hold: 7000 },
];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function typeInto(el, text) {
  el.value = "";
  for (const ch of text) { el.value += ch; await sleep(20); }
}

async function runDemo() {
  const waitMs = parseInt(new URLSearchParams(location.search).get("wait") || "2000", 10);
  await sleep(waitMs);
  for (const step of DEMO_SEQ) {
    window.scrollTo({ top: 0, behavior: "smooth" });
    $("#q").focus();
    await typeInto($("#q"), step.q);
    await sleep(400);
    await ask();
    await sleep(600);
    const grid = document.querySelector("section.grid");
    if (grid) grid.scrollIntoView({ block: "start", behavior: "smooth" });
    await sleep(step.hold);
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

if (new URLSearchParams(location.search).has("demo")) runDemo();
