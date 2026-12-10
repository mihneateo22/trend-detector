// Trend detector in the browser — the same rules as src/trends.py:
//   share(t, w) = posts of topic t in week w / all posts in week w
//   baseline    = mean and std of share over the PREVIOUS `window` weeks
//   z(t, w)     = (share - mean) / max(std, minStd)
//   emerging    = z >= threshold AND posts >= minPosts AND week >= report start

const EVENTS = [
  { name: "DeepSeek R1", date: "2025-01-20", keyword: "deepseek" },
  { name: "US tariffs", date: "2025-04-02", keyword: "tariffs" },
  { name: "Claude 4", date: "2025-05-22", keyword: "opus" },
  { name: "GPT-5", date: "2025-08-07", keyword: "gpt5" },
];
const STD_FLOORS = [0.0005, 0.001, 0.002, 0.005, 0.01];
const MIN_PERIODS = 6;
const DAY = 24 * 3600 * 1000;

// ---------------------------------------------------------------- the math

function mean(xs) {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

function std(xs) {                       // sample std (ddof=1), like pandas
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1));
}

function zScores(share, window, minStd) {
  const minPeriods = Math.min(MIN_PERIODS, window);
  return share.map((value, i) => {
    const past = share.slice(Math.max(0, i - window), i);   // current week excluded
    if (past.length < minPeriods) return null;
    return (value - mean(past)) / Math.max(std(past), minStd);
  });
}

function runDetector(model, settings) {
  const weeks = DATA.weeks;
  const reportStart = DATA.report_start;
  const flagged = [];
  const perTopic = {};

  for (const topic of model.topics) {
    const share = topic.counts.map((c, i) => c / model.totals[i]);
    const z = zScores(share, settings.window, settings.minStd);
    perTopic[topic.id] = { share, z };
    z.forEach((zi, i) => {
      if (zi !== null && zi >= settings.z && topic.counts[i] >= settings.minPosts && weeks[i] >= reportStart) {
        flagged.push({ topic: topic.id, i, week: weeks[i], z: zi, posts: topic.counts[i] });
      }
    });
  }
  return { flagged, perTopic, episodes: toEpisodes(flagged) };
}

// consecutive flagged weeks of the same topic = one episode
function toEpisodes(flagged) {
  const byTopic = {};
  for (const f of flagged) (byTopic[f.topic] ??= []).push(f);
  const episodes = [];
  for (const list of Object.values(byTopic)) {
    list.sort((a, b) => a.i - b.i);
    let current = null;
    for (const f of list) {
      if (current && f.i === current.lastI + 1) {
        current.weeks += 1;
        current.lastI = f.i;
        if (f.z > current.peakZ) Object.assign(current, { peakZ: f.z, peakWeek: f.week, posts: f.posts });
      } else {
        current = { topic: f.topic, start: f.week, weeks: 1, lastI: f.i, peakZ: f.z, peakWeek: f.week, posts: f.posts };
        episodes.push(current);
      }
    }
  }
  return episodes;
}

function checkEvents(model, flagged) {
  return EVENTS.map((ev) => {
    const d = new Date(ev.date);
    const monday = new Date(d - ((d.getUTCDay() + 6) % 7) * DAY);   // start of the event's week
    const hits = flagged.filter((f) => {
      const topic = model.topics.find((t) => t.id === f.topic);
      const near = Math.abs(new Date(f.week) - monday) <= 7 * DAY;
      return near && topic.words.split(" ").includes(ev.keyword);
    });
    const best = hits.sort((a, b) => b.z - a.z)[0];
    return { ...ev, caught: Boolean(best), best };
  });
}

// ---------------------------------------------------------------- friendly names

const NICE = {
  ai: "AI", gpt: "GPT", gpt4: "GPT-4", gpt4o: "GPT-4o", gpt45: "GPT-4.5", gpt5: "GPT-5", gpt51: "GPT-5.1",
  chatgpt: "ChatGPT", chatgpt5: "ChatGPT-5", openai: "OpenAI", openais: "OpenAI", deepseek: "DeepSeek",
  r1: "R1", o1: "o1", o3: "o3", o3mini: "o3-mini", o4: "o4", dalle: "DALL·E", tiktok: "TikTok",
  nvidia: "Nvidia", nvidias: "Nvidia", rtx: "RTX", ev: "EV", evs: "EVs", ip: "IP", dm: "DM", jsx: "JSX",
  us: "US", ceo: "CEO", api: "API", llm: "LLM", llms: "LLMs", mcp: "MCP", ui: "UI", vs: "vs",
  claude: "Claude", claudes: "Claude", anthropic: "Anthropic", sora: "Sora", gemini: "Gemini",
  grok: "Grok", musk: "Musk", trump: "Trump", trumps: "Trump", apple: "Apple", google: "Google",
  microsoft: "Microsoft", meta: "Meta", tesla: "Tesla", teslas: "Tesla", china: "China", chinese: "China",
  iphone: "iPhone", ios: "iOS", android: "Android", windows: "Windows", altman: "Altman", sam: "Sam",
  cursor: "Cursor", opus: "Opus", sonnet: "Sonnet", haiku: "Haiku", amazon: "Amazon", spotify: "Spotify",
};

// "deepseek_r1_deepseeks" -> "DeepSeek · R1"
function niceName(label) {
  const parts = [];
  for (const word of label.split("_")) {
    const pretty = NICE[word] ?? word.charAt(0).toUpperCase() + word.slice(1);
    const duplicate = parts.some((p) => p.toLowerCase() === pretty.toLowerCase() ||
      word.toLowerCase() === p.toLowerCase() + "s");
    if (!duplicate) parts.push(pretty);
  }
  return parts.join(" · ");
}

function strengthWord(z) {
  if (z >= 20) return "huge";
  if (z >= 10) return "very strong";
  if (z >= 5) return "strong";
  return "noticeable";
}

const fmtWeek = (w) => new Date(w).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
const fmtMonth = (w) => new Date(w).toLocaleDateString("en-GB", { month: "short", year: "numeric" });
const sum = (xs) => xs.reduce((a, b) => a + b, 0);

// ---------------------------------------------------------------- the page

if (typeof Chart !== "undefined") {   // dark theme for all charts
  Chart.defaults.color = "#9aa1ab";
  Chart.defaults.borderColor = "#23272d";
}

const PRESETS = {
  low: { window: 8, z: 5, minPosts: 50, minStd: 2 },
  normal: { window: 8, z: 2.5, minPosts: 30, minStd: 2 },   // the project's settings (README)
  high: { window: 8, z: 2, minPosts: 15, minStd: 2 },
};

const $ = (id) => document.getElementById(id);
let modelName = "BERTopic";
let state = null;
let currentTopic = null;
let selectedWeek = null;
let shareChart, zChart;

const model = () => DATA.models[modelName];
const topicById = (id) => model().topics.find((t) => t.id === id);

function settings() {
  return {
    window: Number($("window").value),
    z: Number($("z").value),
    minPosts: Number($("minPosts").value),
    minStd: STD_FLOORS[Number($("minStd").value)],
  };
}

function setActive(groupId, value) {
  document.querySelectorAll(`#${groupId} button`).forEach((b) => b.classList.toggle("active", b.dataset.value === value));
}

function applyPreset(name) {
  for (const [key, value] of Object.entries(PRESETS[name])) $(key).value = value;
  setActive("presetButtons", name);
  update();
}

function update() {
  const s = settings();
  $("windowVal").textContent = s.window;
  $("zVal").textContent = s.z;
  $("minPostsVal").textContent = s.minPosts;
  $("minStdVal").textContent = `${(s.minStd * 100).toFixed(2)} %`;

  state = runDetector(model(), s);
  const events = checkEvents(model(), state.flagged);

  $("kTopics").textContent = model().topics.length;
  $("kEpisodes").textContent = state.episodes.length;
  $("kEvents").textContent = `${events.filter((e) => e.caught).length} of ${events.length}`;

  renderEvents(events);
  renderSpikes();
  if (currentTopic === null || !topicById(currentTopic)) currentTopic = defaultTopic();
  drawTopic();
}

function renderEvents(events) {
  $("events").innerHTML = events.map((e) => e.caught
    ? `<button class="event yes" data-topic="${e.best.topic}">
         <span class="status">✓ Caught</span>
         <span class="name">${e.name}</span>
         <span class="detail">${fmtWeek(e.date)}<br>Topic “${niceName(topicById(e.best.topic).label)}”,
           ${strengthWord(e.best.z)} spike (${e.best.z.toFixed(1)})</span>
       </button>`
    : `<div class="event no">
         <span class="status">✗ Missed</span>
         <span class="name">${e.name}</span>
         <span class="detail">${fmtWeek(e.date)}<br>No matching topic spiked enough.</span>
       </div>`).join("");
}

function renderSpikes() {
  const top = [...state.episodes].sort((a, b) => b.peakZ - a.peakZ).slice(0, 10);
  if (!top.length) {
    $("spikes").innerHTML = `<div class="empty">Nothing is flagged with these settings. Try “Catch small things”.</div>`;
    return;
  }
  const maxZ = top[0].peakZ;
  $("spikes").innerHTML = top.map((e) => `
    <div class="spike" data-topic="${e.topic}" data-week="${e.peakWeek}" tabindex="0">
      <span class="when">${fmtMonth(e.peakWeek)}</span>
      <span class="what">${niceName(topicById(e.topic).label)}
        <small class="hint">${e.posts} posts in the peak week${e.weeks > 1 ? ` · lasted ${e.weeks} weeks` : ""}</small></span>
      <span class="meter"><span class="track"><span class="fill" style="width:${(100 * e.peakZ) / maxZ}%"></span></span>
        ${strengthWord(e.peakZ)} (${e.peakZ.toFixed(1)})</span>
    </div>`).join("");
}

function defaultTopic() {
  const gpt5 = model().topics.find((t) => t.words.split(" ").includes("gpt5"));
  return gpt5 ? gpt5.id : model().topics[0].id;
}

function fillSearch() {
  const sorted = [...model().topics].sort((a, b) => sum(b.counts) - sum(a.counts));
  $("topicList").innerHTML = sorted
    .map((t) => `<option value="${niceName(t.label)}">${t.words}</option>`).join("");
  $("search").value = "";
}

function openTopic(id, week = null) {
  currentTopic = Number(id);
  drawTopic(week);
  $("explorer").scrollIntoView({ behavior: "smooth", block: "start" });
}

// Chart.js plugin: dotted vertical lines at the four real events
const eventLines = {
  id: "eventLines",
  afterDraw(chart) {
    const { ctx, chartArea, scales } = chart;
    ctx.save();
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#9aa1ab";
    ctx.strokeStyle = "#4a515a";
    ctx.setLineDash([2, 3]);
    EVENTS.forEach((ev, k) => {
      const i = DATA.weeks.findIndex((w) => w > ev.date) - 1;
      if (i < 0) return;
      const x = scales.x.getPixelForValue(i);
      ctx.beginPath();
      ctx.moveTo(x, chartArea.top);
      ctx.lineTo(x, chartArea.bottom);
      ctx.stroke();
      ctx.fillText(ev.name, x + 3, chartArea.top + 10 + (k % 2) * 13);
    });
    ctx.restore();
  },
};

function drawTopic(week = null) {
  const topic = topicById(currentTopic);
  const { share, z } = state.perTopic[topic.id];
  const flaggedIdx = new Set(state.flagged.filter((f) => f.topic === topic.id).map((f) => f.i));
  const nFlagged = flaggedIdx.size;

  $("topicName").textContent = niceName(topic.label);
  $("topicMeta").textContent = `${sum(topic.counts).toLocaleString()} posts in total · ` +
    (nFlagged ? `flagged in ${nFlagged} week${nFlagged > 1 ? "s" : ""}` : "never flagged with these settings");
  $("topWords").textContent = topic.words.split(" ").join(", ");

  const colors = DATA.weeks.map((_, i) => (flaggedIdx.has(i) ? "#ff7a2f" : "rgba(0,0,0,0)"));
  const radius = DATA.weeks.map((_, i) => (flaggedIdx.has(i) ? 5 : 0));
  const labels = DATA.weeks.map(fmtMonth);

  const options = (yFormat, tooltipLabel) => ({
    animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: {
        filter: (item) => item.datasetIndex === 0,
        callbacks: { title: (items) => `Week of ${fmtWeek(DATA.weeks[items[0].dataIndex])}`, label: tooltipLabel },
      },
    },
    scales: {
      x: { ticks: { maxTicksLimit: 7, autoSkip: true }, grid: { display: false } },
      y: { ticks: { callback: yFormat }, grid: { color: "#23272d" } },
    },
    onClick: (_, elements) => {
      if (elements.length) { selectedWeek = DATA.weeks[elements[0].index]; showExamples(); }
    },
    onHover: (e, elements) => { e.native.target.style.cursor = elements.length ? "pointer" : "default"; },
  });

  shareChart?.destroy();
  shareChart = new Chart($("shareChart"), {
    type: "line",
    data: { labels, datasets: [{ data: share.map((v) => v * 100), borderColor: "#e8eaed", borderWidth: 1.6,
      tension: 0.2, fill: true, backgroundColor: "rgba(255,122,47,0.10)",
      pointBackgroundColor: colors, pointBorderColor: colors, pointRadius: radius, pointHoverRadius: 6 }] },
    options: options((v) => `${v}%`, (item) => {
      const i = item.dataIndex;
      return ` ${item.raw.toFixed(1)}% of all posts (${topic.counts[i]} posts)`;
    }),
    plugins: [eventLines],
  });

  const threshold = settings().z;
  zChart?.destroy();
  zChart = new Chart($("zChart"), {
    type: "line",
    data: { labels, datasets: [
      { data: z, borderColor: "#adb5bd", borderWidth: 1.6, tension: 0.2,
        pointBackgroundColor: colors, pointBorderColor: colors, pointRadius: radius, pointHoverRadius: 6 },
      { data: DATA.weeks.map(() => threshold), borderColor: "#ff7a2f", borderDash: [6, 4], borderWidth: 1.2, pointRadius: 0 },
    ] },
    options: options((v) => v, (item) => item.raw === null
      ? " not enough history yet"
      : ` strength ${item.raw.toFixed(1)}${item.raw >= threshold ? " → flagged" : ""}`),
    plugins: [eventLines],
  });

  if (week) {
    selectedWeek = week;
  } else {                               // default: the topic's strongest week
    let best = 0;
    z.forEach((v, i) => { if (v !== null && v > (z[best] ?? -Infinity)) best = i; });
    selectedWeek = DATA.weeks[best];
  }
  showExamples();
}

function showExamples() {
  const posts = model().examples[currentTopic]?.[selectedWeek] ?? [];
  $("weekLabel").textContent = `What people posted in the week of ${fmtWeek(selectedWeek)}`;
  $("examples").innerHTML = posts.length
    ? posts.map(([sub, title, id]) => `<li><a href="https://www.reddit.com/comments/${id}" target="_blank" rel="noopener">
        <span class="sub">r/${sub}</span><br>${escapeHtml(title)}</a></li>`).join("")
    : `<li class="empty">No posts in this topic that week.</li>`;
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

if (typeof document !== "undefined") {
  $("modelButtons").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    modelName = b.dataset.value;
    setActive("modelButtons", modelName);
    currentTopic = null;
    fillSearch();
    update();
  });
  $("presetButtons").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) applyPreset(b.dataset.value);
  });
  ["window", "z", "minPosts", "minStd"].forEach((id) => $(id).addEventListener("input", () => {
    setActive("presetButtons", null);       // custom settings
    update();
  }));
  $("advancedToggle").addEventListener("click", () => { $("advanced").hidden = !$("advanced").hidden; });
  $("reset").addEventListener("click", () => applyPreset("normal"));

  $("search").addEventListener("change", () => {
    const q = $("search").value.trim().toLowerCase();
    if (!q) return;
    const hit = model().topics.find((t) => niceName(t.label).toLowerCase() === q) ??
                model().topics.find((t) => t.words.includes(q) || niceName(t.label).toLowerCase().includes(q));
    if (hit) { currentTopic = hit.id; drawTopic(); $("search").blur(); }
  });
  $("events").addEventListener("click", (e) => {
    const card = e.target.closest("[data-topic]");
    if (card) openTopic(card.dataset.topic);
  });
  const openSpike = (e) => {
    const row = e.target.closest(".spike");
    if (row) openTopic(row.dataset.topic, row.dataset.week);
  };
  $("spikes").addEventListener("click", openSpike);
  $("spikes").addEventListener("keydown", (e) => { if (e.key === "Enter") openSpike(e); });

  fillSearch();
  applyPreset("normal");
}
