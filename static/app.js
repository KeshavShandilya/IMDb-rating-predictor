/**
 * CinePredict — Frontend Application Logic
 * Handles form interaction, API calls, animations, history management
 */

const API = "";   // same origin (Flask serves the static files)

// ── State ──────────────────────────────────────────────────────────────────
let history = JSON.parse(localStorage.getItem("cinepredict_history") || "[]");

// ── DOM refs ───────────────────────────────────────────────────────────────
const form          = document.getElementById("predictForm");
const resultPanel   = document.getElementById("resultPanel");
const resultContent = document.getElementById("resultContent");
const placeholder   = document.getElementById("resultPlaceholder");
const loadingOverlay = document.getElementById("loadingOverlay");

// ── Inject SVG gradient ────────────────────────────────────────────────────
(function injectSvgDefs() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "0"); svg.setAttribute("height", "0");
  svg.style.position = "absolute";
  svg.innerHTML = `
    <defs>
      <linearGradient id="dialGrad" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%"   stop-color="#f5c518"/>
        <stop offset="50%"  stop-color="#ff8c00"/>
        <stop offset="100%" stop-color="#6c63ff"/>
      </linearGradient>
    </defs>`;
  document.body.prepend(svg);
})();

// ── Load genres & model stats ──────────────────────────────────────────────
async function init() {
  try {
    const [genreRes, statsRes] = await Promise.all([
      fetch(`${API}/genres`),
      fetch(`${API}/stats`),
    ]);

    if (genreRes.ok) {
      const { genres, director_tiers, seasons } = await genreRes.json();
      populateSelect("genre", genres);
      populateSelect("directorTier", director_tiers.map(t => ({
        value: t,
        label: { Elite: "🌟 Elite", Veteran: "🎖️ Veteran", Rising: "🌱 Rising", Novice: "🎓 Novice" }[t] || t
      })));
      populateSelect("seasonRelease", seasons.map(s => ({
        value: s,
        label: { Summer: "☀️ Summer", Holiday: "🎄 Holiday", Spring: "🌸 Spring", Fall: "🍂 Fall" }[s] || s
      })));
    }

    if (statsRes.ok) {
      const stats = await statsRes.json();
      document.getElementById("metricMAE").textContent = stats.mae ?? "—";
      document.getElementById("metricR2").textContent  = stats.r2  ?? "—";
      document.getElementById("metricAcc").textContent = stats.accuracy_label ?? "—";
      document.getElementById("metricF1").textContent  = stats.f1  ?? "—";
      document.getElementById("modelStatus").textContent = "Model ready";
    }
  } catch {
    document.getElementById("modelStatus").textContent = "API offline";
  }

  renderHistory();
}

function populateSelect(id, items) {
  const sel = document.getElementById(id);
  items.forEach(item => {
    const opt = document.createElement("option");
    if (typeof item === "string") {
      opt.value = item; opt.textContent = item;
    } else {
      opt.value = item.value; opt.textContent = item.label;
    }
    sel.appendChild(opt);
  });
}

// ── Slider live update ─────────────────────────────────────────────────────
const castSlider = document.getElementById("castPower");
const castVal    = document.getElementById("castPowerVal");
castSlider.addEventListener("input", () => {
  const v = parseFloat(castSlider.value);
  castVal.textContent = v.toFixed(1);
  const pct = (v / 10) * 100;
  castSlider.style.setProperty("--pct", `${pct}%`);
});

// ── Toggle chips ───────────────────────────────────────────────────────────
document.querySelectorAll(".chip-toggle").forEach(btn => {
  btn.addEventListener("click", () => {
    const pressed = btn.getAttribute("aria-pressed") === "true";
    btn.setAttribute("aria-pressed", String(!pressed));
    btn.dataset.val = pressed ? "0" : "1";
  });
});

// ── Form submit ────────────────────────────────────────────────────────────
form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload = {
    genre:             document.getElementById("genre").value,
    budget_million:    parseFloat(document.getElementById("budget").value),
    runtime_minutes:   parseInt(document.getElementById("runtime").value),
    release_year:      parseInt(document.getElementById("year").value),
    num_votes:         parseInt(document.getElementById("votes").value) || 50000,
    director_tier:     document.getElementById("directorTier").value,
    cast_star_power:   parseFloat(castSlider.value),
    num_awards_won:    parseInt(document.getElementById("awards").value) || 0,
    is_sequel:         parseInt(document.getElementById("toggleSequel").dataset.val),
    is_adaptation:     parseInt(document.getElementById("toggleAdaptation").dataset.val),
    season_release:    document.getElementById("seasonRelease").value,
    production_co_tier: parseInt(document.getElementById("productionTier").value),
  };

  // Basic validation
  if (!payload.genre || !payload.budget_million || !payload.runtime_minutes
      || !payload.release_year || !payload.director_tier || !payload.season_release) {
    shakeBtn();
    return;
  }

  showLoading(true);

  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Server error");

    const title = document.getElementById("title").value.trim() || payload.genre + " Movie";
    showResult(data, title, payload);
    addToHistory(title, payload, data);
  } catch (err) {
    alert(`❌ Error: ${err.message}`);
  } finally {
    showLoading(false);
  }
});

// ── Show / Hide loading ────────────────────────────────────────────────────
function showLoading(on) {
  loadingOverlay.hidden = !on;
  document.getElementById("predictBtn").disabled = on;
}

// ── Render result ──────────────────────────────────────────────────────────
function showResult(data, title, payload) {
  placeholder.hidden  = true;
  resultContent.hidden = false;

  // Movie name
  document.getElementById("resultMovieName").textContent = `🎬 ${title}`;

  // Dial animation
  const rating = data.rating;
  const dialArc = document.getElementById("dialArc");
  const circumference = 2 * Math.PI * 80;   // 502.65
  const offset = circumference * (1 - rating / 10);
  dialArc.style.strokeDasharray  = circumference;
  dialArc.style.strokeDashoffset = circumference;     // reset
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      dialArc.style.strokeDashoffset = offset;
    });
  });

  // Animate score count-up
  const scoreEl = document.getElementById("dialScore");
  let start = 0; const end = rating; const dur = 1200;
  let startTime = null;
  function countUp(ts) {
    if (!startTime) startTime = ts;
    const progress = Math.min((ts - startTime) / dur, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    scoreEl.textContent = (start + (end - start) * ease).toFixed(1);
    if (progress < 1) requestAnimationFrame(countUp);
  }
  requestAnimationFrame(countUp);

  // Verdict
  const v = data.verdict;
  const verdictEl = document.getElementById("ratingVerdict");
  verdictEl.textContent = `${v.emoji} ${v.label}`;
  verdictEl.style.color       = v.color;
  verdictEl.style.borderColor = v.color;
  verdictEl.style.background  = hexAlpha(v.color, 0.12);

  // Confidence bar
  document.getElementById("confPct").textContent = `${data.confidence}%`;
  setTimeout(() => {
    document.getElementById("confBarFill").style.width = `${data.confidence}%`;
  }, 200);

  // Breakdown bars
  const bk = data.breakdown;
  setBBar("rfBar",  "rfVal",  bk.random_forest);
  setBBar("gbBar",  "gbVal",  bk.gradient_boost);
  setBBar("ensBar", "ensVal", bk.ensemble);

  // Scale bar
  renderScaleBar(rating);
}

function setBBar(barId, valId, score) {
  const pct = (score / 10) * 100;
  setTimeout(() => {
    document.getElementById(barId).style.width = `${pct}%`;
  }, 400);
  document.getElementById(valId).textContent = score.toFixed(2);
}

function renderScaleBar(rating) {
  const wrap = document.getElementById("scaleBar");
  const segments = [
    { label: "1-3",  color: "#dc2626", from: 1, to: 3 },
    { label: "3-5",  color: "#ea580c", from: 3, to: 5 },
    { label: "5-6.5",color: "#ca8a04", from: 5, to: 6.5 },
    { label: "6.5-8",color: "#16a34a", from: 6.5, to: 8 },
    { label: "8-10", color: "#ca8a04", from: 8, to: 10 },
  ];

  wrap.innerHTML = "";

  // Marker
  const markerPct = ((rating - 1) / 9) * 100;
  const marker = document.createElement("div");
  marker.className = "scale-marker";
  marker.textContent = `⭐ ${rating}`;
  marker.style.left = `${markerPct}%`;

  const inner = document.createElement("div");
  inner.style.cssText = "display:flex;width:100%;position:relative;height:28px;";

  segments.forEach(seg => {
    const width = ((seg.to - seg.from) / 9) * 100;
    const div = document.createElement("div");
    div.className = "scale-segment";
    div.style.width = `${width}%`;
    div.style.background = seg.color;
    div.textContent = seg.label;
    inner.appendChild(div);
  });

  inner.appendChild(marker);
  wrap.appendChild(inner);

  // Animate marker
  marker.style.left = "0%";
  setTimeout(() => { marker.style.left = `${markerPct}%`; }, 300);
}

// ── Reset ──────────────────────────────────────────────────────────────────
document.getElementById("resetBtn").addEventListener("click", () => {
  resultContent.hidden = true;
  placeholder.hidden   = false;
  form.reset();
  castVal.textContent  = "5.0";
  castSlider.value     = 5;
  castSlider.style.setProperty("--pct", "50%");
  document.querySelectorAll(".chip-toggle").forEach(b => {
    b.setAttribute("aria-pressed", "false"); b.dataset.val = "0";
  });
});

// ── History ────────────────────────────────────────────────────────────────
function addToHistory(title, payload, data) {
  history.unshift({
    title,
    genre:   payload.genre,
    budget:  payload.budget_million,
    runtime: payload.runtime_minutes,
    rating:  data.rating,
    verdict: data.verdict,
  });
  if (history.length > 20) history.pop();
  localStorage.setItem("cinepredict_history", JSON.stringify(history));
  renderHistory();
}

function renderHistory() {
  const section = document.getElementById("historySection");
  const tbody   = document.getElementById("historyBody");
  if (history.length === 0) { section.hidden = true; return; }
  section.hidden = false;

  tbody.innerHTML = history.map(h => `
    <tr>
      <td><strong>${esc(h.title)}</strong></td>
      <td>${esc(h.genre)}</td>
      <td>$${h.budget}M</td>
      <td>${h.runtime} min</td>
      <td><span class="rating-chip">⭐ ${h.rating}</span></td>
      <td>
        <span class="verdict-chip"
          style="color:${h.verdict.color};border-color:${h.verdict.color};
                 background:${hexAlpha(h.verdict.color, 0.12)}">
          ${h.verdict.emoji} ${h.verdict.label}
        </span>
      </td>
    </tr>
  `).join("");
}

document.getElementById("clearHistory").addEventListener("click", () => {
  history = []; localStorage.removeItem("cinepredict_history");
  renderHistory();
});

// ── Utilities ──────────────────────────────────────────────────────────────
function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function hexAlpha(hex, alpha) {
  const r = parseInt(hex.slice(1,3), 16);
  const g = parseInt(hex.slice(3,5), 16);
  const b = parseInt(hex.slice(5,7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function shakeBtn() {
  const btn = document.getElementById("predictBtn");
  btn.style.animation = "shake 0.4s ease";
  btn.addEventListener("animationend", () => { btn.style.animation = ""; }, { once: true });

  const style = document.getElementById("shakeStyle") || (() => {
    const s = document.createElement("style");
    s.id = "shakeStyle";
    s.textContent = `
      @keyframes shake {
        0%,100%{transform:translateX(0)}
        20%{transform:translateX(-8px)}
        40%{transform:translateX(8px)}
        60%{transform:translateX(-5px)}
        80%{transform:translateX(5px)}
      }`;
    document.head.appendChild(s);
    return s;
  })();
}

// ── Boot ───────────────────────────────────────────────────────────────────
init();
