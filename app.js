function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

// The score bands, straight out of data.json — analyze_votes.py owns them. The
// legend, the filter options, the histogram axis and every badge colour are
// generated from this, so renaming a band is a one-line change in the Python.
let TIERS = [];
let allMembers = [];
let CONGRESS = null;
let sortCol = "independence_score";
let sortDir = -1; // -1 = desc

function pct(v) {
  if (v == null) return "—";
  return v.toFixed(1) + "%";
}

// Colours are keyed by tier id in the stylesheet (--s0 … --s4), so nothing here
// has to know a hex value or a band name.
const tierColor = id => id == null ? "var(--muted)" : `var(--s${id})`;
const tierName  = id => (TIERS[id] || {}).name ?? "—";
// A score without a tier is one resting on too few votes to be named.
// The score's denominator: every vote on legislation, whether the parties split or agreed.
const legVotes = m => (m.partisan_votes || 0) + (m.consensus_votes || 0);
const labelText = m => m && m.independence_score != null && m.independence_tier == null
  ? "Too few votes" : tierName(m && m.independence_tier);

// "<1%", "1–5%", … derived from the same thresholds that assign the tier.
const trim = n => String(+n);
function tierRange(id) {
  const lo = id > 0 ? TIERS[id - 1].max : null, hi = TIERS[id].max;
  if (lo == null) return `<${trim(hi)}%`;
  if (hi == null) return `${trim(lo)}%+`;
  return `${trim(lo)}–${trim(hi)}%`;
}

// The filter's options; the value is the tier id, which is what filteredMembers
// compares against. Named so the self-check can assert on it without a DOM.
const tierOptions = () =>
  TIERS.map(t => `<option value="${t.id}">${esc(t.name)}</option>`).join("");

function renderSummaryCards(summary) {
  const cards = [
    { key: "house_dem",  label: "House · Dem",  cls: "dem", chamber: "House",  caucus: "D" },
    { key: "house_rep",  label: "House · Rep",  cls: "rep", chamber: "House",  caucus: "R" },
    { key: "senate_dem", label: "Senate · Dem", cls: "dem", chamber: "Senate", caucus: "D" },
    { key: "senate_rep", label: "Senate · Rep", cls: "rep", chamber: "Senate", caucus: "R" },
  ];

  const container = document.getElementById("summary-cards");
  container.innerHTML = cards.map(c => {
    // Early in a Congress nobody has cleared MIN_VOTES yet and group_stats
    // returns {}. Render an empty card rather than throwing — this runs before
    // the loading screen is hidden, so a throw here takes the whole page down.
    const s     = summary[c.key] || {};
    const dist  = s.label_dist   || [];   // counts indexed by tier id
    const total = s.count        || 0;

    const barSegs = !total ? "" : TIERS.map(t => {
      const count = dist[t.id] || 0;
      return `<div class="dist-bar-seg" title="${esc(t.name)}: ${count}" style="flex:${count};background:${tierColor(t.id)}"></div>`;
    }).join("");

    // Names, not counts: the histogram already carries the counts. Only labelled
    // members are named, so a score resting on a handful of votes cannot top a card.
    const peers = allMembers
      .filter(m => m.chamber === c.chamber && m.caucus === c.caucus && m.independence_tier != null
        && !hasLeft(m))
      .sort((x, y) => y.independence_score - x.independence_score
        || legVotes(x) - legVotes(y));   // equal scores: more votes is the firmer record
    const row = m => `
        <div class="dist-row">
          <div class="dist-row-dot" style="background:${tierColor(m.independence_tier)}"></div>
          <div class="dist-row-name"><a href="#/member/${esc(m.icpsr)}">${esc(m.name)}</a></div>
          <div class="dist-row-val">${pct(m.independence_score)}</div>
        </div>`;
    const rows = peers.slice(0, 3).map(row).join("");
    // The bottom of a caucus is usually a tie, so say how many share the last score shown.
    const low  = peers.length > 3 ? peers.slice(-3).reverse() : [];
    const more = low.length && peers.filter(m =>
      m.independence_score === low[2].independence_score).length
      - low.filter(m => m.independence_score === low[2].independence_score).length;
    const lows = !low.length ? "" : `
      <div class="card-sub card-sub-low">Marches in lockstep</div>
      <div class="dist-rows">${low.map(row).join("")}</div>${more ? `
      <div class="card-foot">and ${more} more at ${pct(low[2].independence_score)}</div>` : ""}`;
    const foot = !total || !TIERS[0] ? "" : `
      <div class="card-foot">${dist[0] || 0} of ${total} rate &ldquo;${esc(TIERS[0].name)}&rdquo;</div>`;

    return `
    <div class="card ${c.cls}">
      <div class="card-label">${c.label} <span class="card-count">${total} members</span></div>
      <div class="dist-bar">${barSegs}</div>
      ${rows ? `<div class="card-sub">Breaks ranks most</div>` : ""}
      <div class="dist-rows">${rows}</div>${lows}${foot}
    </div>`;
  }).join("");
}

function filteredMembers(ignoreLabel) {
  const q      = document.getElementById("search").value.toLowerCase();
  const chamber = document.getElementById("filter-chamber").value;
  const party   = document.getElementById("filter-party").value;
  const label   = document.getElementById("filter-label").value;
  const leaders = document.getElementById("filter-leadership").value;

  return allMembers.filter(m => {
    if (q && !m.name.toLowerCase().includes(q) && !(m.state||"").toLowerCase().includes(q)) return false;
    if (chamber && m.chamber !== chamber) return false;
    if (party  && m.party   !== party)   return false;
    if (leaders === "exclude" && m.leadership) return false;
    if (leaders === "only"    && !m.leadership) return false;
    if (label && !ignoreLabel && String(m.independence_tier) !== label) return false;
    return true;
  }).sort((a, b) => {
    // Consensus deviation is not comparable across chambers: the Senate's bucket is
    // a procedural residue a fraction the size of the House's suspension calendar,
    // so one Senate defection is worth several House ones. Sorting on it groups by chamber
    // first, which keeps the ranking meaningful inside each and never produces a
    // combined leaderboard. See the note under the table.
    if (sortCol === "consensus_deviation_pct" && a.chamber !== b.chamber)
      return a.chamber.localeCompare(b.chamber);

    let av = a[sortCol], bv = b[sortCol];
    // sortDir 1 = ascending, for numbers and strings alike, so the arrow in
    // updateSortHeaders is honest and nulls sort last in both directions
    if (av == null) av = sortDir === 1 ? Infinity : -Infinity;
    if (bv == null) bv = sortDir === 1 ? Infinity : -Infinity;
    if (typeof av === "string") return sortDir * av.localeCompare(bv);
    return sortDir * (av - bv);
  });
}

// Bars are scaled to the largest bin, not to the total: the point is the shape of
// the pile-up, and against 543 members every bin but one would otherwise be a stub.
// The axis under them is also the scale legend — chip, range and name, once.
function renderDistribution(rows) {
  const scored = rows.filter(m => m.independence_tier != null);
  const counts = TIERS.map(t => scored.filter(m => m.independence_tier === t.id).length);
  const max = Math.max(...counts, 1);
  const thin = rows.filter(m => m.independence_score != null && m.independence_tier == null).length;
  const share = i => scored.length ? ` · ${(counts[i] / scored.length * 100).toFixed(0)}%` : "";

  const few = `${thin}${scored.length ? " more" : ""} with too few votes for a label`;
  document.getElementById("hist-sub").textContent = !thin
    ? (scored.length ? `${scored.length} scored members by independence score` : "no scored members")
    : (scored.length ? `${scored.length} labelled members by independence score · ` : "") + few;

  const grid = document.getElementById("hist-grid");
  grid.innerHTML = TIERS.map((t, i) => `
    <div class="hist-col">
      <div class="hist-n">${counts[i]}${share(i)}</div>
      <div class="hist-bar" style="height:${counts[i] / max * 100}%;min-height:${
        counts[i] ? 2 : 0}px;background:${tierColor(t.id)}"></div>
    </div>`).join("");
  // The bars are divs; screen readers get the same numbers as a sentence.
  grid.setAttribute("aria-label", scored.length
    ? "Members by independence tier: " +
      TIERS.map((t, i) => `${t.name} ${counts[i]}`).join(", ")
    : "No scored members yet");

  document.getElementById("hist-x").innerHTML = TIERS.map(t => `
    <div><span class="hist-chip" style="background:${tierColor(t.id)}"></span
      ><span class="hist-range">${esc(tierRange(t.id))}</span
      ><span class="hist-name"><br>${esc(t.name)}</span></div>`).join("");
}

function renderTable() {
  const rows = filteredMembers();
  document.getElementById("count-pill").textContent = `${rows.length} members`;
  // The distribution ignores the label filter — picking one bin would otherwise
  // collapse the whole chart to that bin. Every other filter still applies.
  renderDistribution(filteredMembers(true));

  const tbody = document.getElementById("tbody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="no-results">${allMembers.length
      ? "NO RESULTS"
      : "NO MEMBERS SCORED YET &middot; TOO FEW VOTES RECORDED THIS CONGRESS"}</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map(m => {
    const tier = m.independence_tier;   // null without a score, or with too few votes to name one

    return `<tr class="clickable" data-icpsr="${esc(m.icpsr)}">
      <td class="td-name"><a href="#/member/${esc(m.icpsr)}">${esc(m.name)}</a>${
        [m.leadership, m.party_note].filter(Boolean).map(t =>
          `<span class="badge lead-badge">${esc(t)}</span>`).join("")}</td>
      <td><span class="party-pill party-${esc(m.party)}">${esc(m.party)}</span></td>
      <td class="td-muted">${esc(m.state) || "—"}</td>
      <td class="td-muted">${m.chamber}</td>
      <td class="num"><span class="score-num" style="color:${tierColor(tier)}">${
        pct(m.independence_score)}</span></td>
      <td><span class="badge"><i class="badge-dot" style="background:${
        tierColor(tier)}"></i>${esc(labelText(m))}</span></td>
      <td class="td-muted num">${pct(m.consensus_deviation_pct)}${m.consensus_votes
        ? ` <span class="denom">of ${m.consensus_votes}</span>` : ""}</td>
      <td class="td-muted num">${pct(m.nomination_deviation_pct)}${m.nomination_votes
        ? ` <span class="denom">of ${m.nomination_votes}</span>` : ""}</td>
      <td class="td-muted num">${pct(m.missed_pct)}</td>
    </tr>`;
  }).join("");
}

function updateSortHeaders() {
  // #main-table, not "thead th": the member detail table matches that too, it stays
  // in the DOM after you navigate back, and it has no .sort-arrow to write to — the
  // next header click threw and the table quietly stopped sorting.
  document.querySelectorAll("#main-table thead th").forEach(th => {
    const col = th.dataset.col;
    th.classList.toggle("sorted", col === sortCol);
    th.setAttribute("aria-sort", col !== sortCol ? "none"
      : sortDir === -1 ? "descending" : "ascending");
    const arrow = th.querySelector(".sort-arrow");
    if (col === sortCol) arrow.textContent = sortDir === -1 ? "↓" : "↑";
    else arrow.textContent = "↕";
  });
}

// A member whose last vote is well behind their chamber's has probably left office.
// They keep their row, score and rank, but the caucus cards don't hold them up by name.
const GONE_DAYS = 60;
function hasLeft(m) {
  if (!m || !m.last_vote) return false;
  const latest = allMembers.reduce((d, p) =>
    p.chamber === m.chamber && p.last_vote > d ? p.last_vote : d, m.last_vote);
  return Date.parse(latest) - Date.parse(m.last_vote) > GONE_DAYS * 864e5;
}

// Where a member stands among the colleagues they can fairly be compared with.
function caucusRank(m) {
  if (!m || m.independence_score == null) return "";
  const peers = allMembers.filter(p => p.chamber === m.chamber && p.caucus === m.caucus
    && p.independence_score != null);
  const above = peers.filter(p => p.independence_score > m.independence_score).length;
  const tied  = peers.filter(p => p.independence_score === m.independence_score).length > 1;
  const who   = `${peers.length} ${m.chamber} ${m.caucus === "D" ? "Democrats" : "Republicans"}`;
  if (m.independence_score === 0) return `Never broke ranks · last of ${who}`;
  const n = above + 1, v = n % 100;
  const nth = n + (["th", "st", "nd", "rd"][(v - 20) % 10] || ["th", "st", "nd", "rd"][v] || "th");
  return `${tied ? "Tied " : ""}${n === 1 ? (tied ? "most" : "Most") : nth + " most"} independent of ${who}`;
}

// Voteview's page for one roll call, e.g. RH1190042.
const voteUrl = v => CONGRESS && v.rollnumber && /^[HS]/.test(v.chamber || "")
  ? `https://voteview.com/rollcall/R${v.chamber[0]}${String(CONGRESS).padStart(3, "0")}${String(v.rollnumber).padStart(4, "0")}`
  : null;

async function renderDetail(icpsr) {
  const el   = document.getElementById("detail-view");
  const back = `<a class="back-link" href="#/">&larr; Back to all members</a>`;
  const idx  = allMembers.find(m => String(m.icpsr) === icpsr);
  const stale = () => location.hash !== `#/member/${icpsr}`;
  el.innerHTML = back + `<div class="no-results">LOADING&hellip;</div>`;
  window.scrollTo(0, 0);

  let d;
  try {
    const res = await fetch(`members/${encodeURIComponent(icpsr)}.json`);
    if (!res.ok) throw new Error("HTTP " + res.status);
    d = await res.json();
  } catch (err) {
    console.error(err);
    if (stale()) return;
    el.innerHTML = back + `<div class="no-results">NO DETAIL DATA FOR ICPSR ${esc(icpsr)} (${esc(err.message)})</div>`;
    return;
  }
  if (stale()) return;

  const missed  = d.missed || {};
  const dissents = d.dissents || [];
  // the per-member file caps its list; dissent_count in the index is the true total
  const total = idx && idx.dissent_count != null ? idx.dissent_count : dissents.length;

  const rows = dissents.map(v => `<tr>
      <td class="td-muted">${esc(v.date)}</td>
      <td class="td-muted">${esc(v.bill_number) || "—"}</td>
      <td class="td-desc">${voteUrl(v)
        ? `<a href="${esc(voteUrl(v))}" target="_blank" rel="noopener">${esc(v.vote_question) || "See the vote"}</a>`
        : esc(v.vote_question) || "—"}<div class="stat-note">${esc(v.vote_desc)}</div></td>
      <td class="td-muted">${esc(v.kind)}</td>
      <td class="td-muted">${esc(v.member_vote)} vs ${esc(v.party_position)}</td>
      <td class="td-muted">${esc(v.vote_result) || "—"}</td>
    </tr>`).join("");

  el.innerHTML = back + `
    <h2>${esc(d.name)}</h2>
    <div class="detail-sub">${esc(d.party)} · ${esc(d.state)} · ${esc(d.chamber)}${
      d.leadership ? " · " + esc(d.leadership) : ""}${
      d.party_note ? " · " + esc(d.party_note) : ""}${
      hasLeft(idx) ? " · Last voted " + new Date(idx.last_vote + "T00:00:00Z").toLocaleDateString(
        "en-US", { month: "short", year: "numeric", timeZone: "UTC" }) : ""}</div>
    <div class="detail-stats">
      <div class="stat">
        <div class="card-label">Independence Score</div>
        <div class="stat-val" style="color:${tierColor(idx && idx.independence_tier)}">${
          pct(idx && idx.independence_score)}</div>
        <div class="stat-note"><span class="badge"><i class="badge-dot" style="background:${
          tierColor(idx && idx.independence_tier)}"></i>${esc(labelText(idx))
          }</span> weighted, on ${idx && legVotes(idx) || "—"} votes on legislation</div>
        <div class="stat-note">${esc(caucusRank(idx))}</div>
      </div>
      <div class="stat">
        <div class="card-label">Party-split Dev.</div>
        <div class="stat-val">${pct(idx && idx.partisan_deviation_pct)}</div>
        <div class="stat-note">of ${idx && idx.partisan_votes || "—"} votes where the parties split · part of the score</div>
      </div>
      <div class="stat">
        <div class="card-label">Consensus Dev.</div>
        <div class="stat-val">${pct(idx && idx.consensus_deviation_pct)}</div>
        <div class="stat-note">of ${idx && idx.consensus_votes || "—"} votes where the parties agreed · part of the score</div>
      </div>${idx && idx.nomination_votes ? `
      <div class="stat">
        <div class="card-label">Nomination Dev.</div>
        <div class="stat-val">${pct(idx.nomination_deviation_pct)}</div>
        <div class="stat-note">of ${idx.nomination_votes} nomination votes · not in the score</div>
      </div>` : ""}
      <div class="stat">
        <div class="card-label">Dissenting Votes</div>
        <div class="stat-val">${total}</div>
        <div class="stat-note">${total > dissents.length ? `showing ${dissents.length} most recent` : "most recent first"}</div>
      </div>
      <div class="stat">
        <div class="card-label">Missed Votes</div>
        <div class="stat-val">${missed.pct == null ? "—" : pct(missed.pct)}</div>
        <div class="stat-note">${missed.missed ?? "—"} of ${missed.eligible ?? "—"} eligible</div>
      </div>
    </div>
    ${dissents.length ? `<div class="detail-table-wrap"><table>
      <thead><tr>
        <th scope="col">Date</th><th scope="col">Bill</th><th scope="col">Question</th><th scope="col">Kind</th><th scope="col">Vote vs Party</th><th scope="col">Result</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table></div>` : `<div class="no-results">NO DISSENTING VOTES</div>`}`;
}

function route() {
  const m = location.hash.match(/^#\/member\/(\d+)$/);
  document.getElementById("main-view").style.display   = m ? "none" : "block";
  document.getElementById("detail-view").style.display = m ? "block" : "none";
  if (m) renderDetail(m[1]);
  // A plain fragment link (e.g. #about) navigated while main-view was hidden:
  // the browser's own fragment scroll found nothing, so redo it now that the
  // target view is visible. location.hash is URL-bar-controlled and not
  // necessarily a valid selector, so guard the lookup.
  else if (location.hash && location.hash !== "#") {
    try { document.querySelector(location.hash)?.scrollIntoView(); }
    catch { /* not a valid selector */ }
  }
}

// ── Caucus drift over time ────────────────────────────────────────────────────
// Small multiples, two series each, rather than one four-series chart: party is
// the hue, chamber is the panel. The build computes each point from dated
// rollcalls over a trailing window, so a change shows up when it happens. An
// average of season-to-date member scores converges and goes flat.
const SERIES_KEYS = ["house_dem", "house_rep", "senate_dem", "senate_rep"];
const TREND_MIN_POINTS = 3;   // two points is a segment, not a trend

function renderTrend(trend) {
  const points = trend?.points ?? [];
  // One y scale for both panels, so the same height means the same rate in each.
  const top = Math.max(0, ...points.flatMap(p =>
    ["house_dem", "house_rep", "senate_dem", "senate_rep"].map(k => p[k] ?? 0)));
  const panels = [
    { title: "House",  d: "house_dem",  r: "house_rep"  },
    { title: "Senate", d: "senate_dem", r: "senate_rep" },
  ].map(p => trendPanel(p, points, top)).filter(Boolean);
  if (!panels.length) return;

  document.getElementById("trend-grid").innerHTML = panels.join("");
  document.getElementById("trend-sub").textContent =
    `Caucus defection on legislation · trailing ${trend.window_days} days`;
  document.getElementById("trend").dataset.state = "ready";
  wireTrendHover();
}

// null means the window held too few rollcalls to have a rate.
const seriesPoints = (points, key) => points.map(p => ({ date: p.date, v: p[key] ?? null }));
const rated = pts => pts.filter(p => p.v != null);

function trendPanel({ title, d, r }, points, top = 0) {
  const has = p => p[d] != null || p[r] != null;
  const first = points.findIndex(has);
  const span = first < 0 ? [] : points.slice(first, points.findLastIndex(has) + 1);
  const demAll = seriesPoints(span, d), repAll = seriesPoints(span, r);
  const dem = rated(demAll), rep = rated(repAll);
  if (dem.length < TREND_MIN_POINTS && rep.length < TREND_MIN_POINTS) return null;

  const W = 360, H = 170, P = { t: 12, r: 46, b: 24, l: 32 };
  const all  = [...dem, ...rep];
  const tOf  = p => Date.parse(p.date);
  const t0   = Math.min(...all.map(tOf)), t1 = Math.max(...all.map(tOf));
  const ymax = Math.max(1, Math.ceil(Math.max(top, ...all.map(p => p.v)) * 1.15));
  // Zero baseline: these are percentages where 0 is meaningful, and the caucuses
  // differ enough that suppressing it would invent drama out of half a point.
  const x = p => P.l + (t1 === t0 ? 0 : (tOf(p) - t0) / (t1 - t0)) * (W - P.l - P.r);
  const y = v => H - P.b - (v / ymax) * (H - P.t - P.b);

  const ticks = [0, ymax / 2, ymax].map(v => `
    <line class="gridline" x1="${P.l}" y1="${y(v).toFixed(1)}" x2="${W - P.r}" y2="${y(v).toFixed(1)}"/>
    <text class="axis-lbl" x="${P.l - 6}" y="${(y(v) + 3).toFixed(1)}" text-anchor="end">${v % 1 ? v.toFixed(1) : v}%</text>`
  ).join("");

  // Direct labels ride the line ends. When the two caucus averages converge the
  // labels would overlap, so nudge them apart — the dots stay on the real value.
  const endY = pts => pts.length >= 2 ? y(pts[pts.length - 1].v) : null;
  const [yd, yr] = [endY(dem), endY(rep)];
  let [offD, offR] = [0, 0];
  if (yd !== null && yr !== null && Math.abs(yd - yr) < 11) {
    const push = (11 - Math.abs(yd - yr)) / 2;
    [offD, offR] = yd <= yr ? [-push, push] : [push, -push];
  }

  const line = (all, color, off) => {
    const pts = rated(all);
    if (pts.length < 2) return "";
    // Lift the pen over an unrated window rather than bridging it. A point with
    // no rated neighbour gets "h0", which the round linecap paints as a dot.
    const path = all.map((p, i) => {
      if (p.v == null) return "";
      const joined = all[i - 1]?.v != null;
      const alone = !joined && all[i + 1]?.v == null;
      return `${joined ? "L" : "M"}${x(p).toFixed(1)},${y(p.v).toFixed(1)}${alone ? "h0" : ""}`;
    }).join("");
    const last = pts[pts.length - 1];
    return `<path class="series" d="${path}" stroke="${color}"/>
      <circle class="end-dot" cx="${x(last).toFixed(1)}" cy="${y(last.v).toFixed(1)}" r="4" fill="${color}"/>
      <text class="end-lbl" x="${(x(last) + 9).toFixed(1)}" y="${(y(last.v) + 3.5 + off).toFixed(1)}">${last.v.toFixed(1)}</text>`;
  };

  const fmtMs = ms => new Date(ms).toLocaleDateString("en-US",
    { month: "short", year: "numeric", timeZone: "UTC" });
  const xLabels = [t0, t1].map((ms, i) => `
    <text class="axis-lbl" x="${i ? W - P.r : P.l}" y="${H - P.b + 14}"
          text-anchor="${i ? "end" : "start"}">${fmtMs(ms)}</text>`).join("");

  return `<div class="trend-panel">
    <h4>${title}</h4>
    <svg viewBox="0 0 ${W} ${H}" role="img"
         aria-label="${title} party defection rate by caucus over time"
         data-dem="${esc(JSON.stringify(dem))}" data-rep="${esc(JSON.stringify(rep))}"
         data-geom="${esc(JSON.stringify({ W, H, P, t0, t1, ymax }))}">
      ${ticks}${xLabels}
      <line class="crosshair" y1="${P.t}" y2="${H - P.b}"/>
      ${line(demAll, "var(--dem-line)", offD)}${line(repAll, "var(--rep-line)", offR)}
      <rect class="hit" x="${P.l}" y="${P.t}" width="${W - P.l - P.r}" height="${H - P.t - P.b}"/>
    </svg>
    ${trendTable(dem, rep)}
  </div>`;
}

// The chart's only way to read an intermediate point is a mousemove tooltip —
// no keyboard path, nothing in the accessibility tree between the endpoints. A
// plain table is a simpler nonvisual alternative than a keyboard chart
// controller, and it's free: the dated values are already computed above.
function trendTable(dem, rep) {
  const dates = [...new Set([...dem, ...rep].map(p => p.date))].sort();
  const valAt = (pts, date) => pts.find(p => p.date === date)?.v;
  const fmtCell = v => v == null ? "—" : v.toFixed(2);
  const rows = dates.map(date => `
    <tr><td>${esc(date)}</td><td>${fmtCell(valAt(dem, date))}</td><td>${fmtCell(valAt(rep, date))}</td></tr>`
  ).join("");
  return `<details class="trend-table">
    <summary>Show values as a table</summary>
    <table>
      <thead><tr><th scope="col">Date</th><th scope="col">Democratic</th><th scope="col">Republican</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  </details>`;
}

function wireTrendHover() {
  const tip = document.getElementById("trend-tip");
  document.querySelectorAll(".trend-panel svg").forEach(svg => {
    const dem = JSON.parse(svg.dataset.dem), rep = JSON.parse(svg.dataset.rep);
    const { W, P, t0, t1 } = JSON.parse(svg.dataset.geom);
    const hair = svg.querySelector(".crosshair");
    const at = p => P.l + (t1 === t0 ? 0 : (Date.parse(p.date) - t0) / (t1 - t0)) * (W - P.l - P.r);
    const dates = [...new Set([...dem, ...rep].map(p => p.date))].sort();

    svg.querySelector(".hit").addEventListener("mousemove", e => {
      const box = svg.getBoundingClientRect();
      const sx  = (e.clientX - box.left) / box.width * W;     // viewBox units
      const near = dates.reduce((a, b) =>
        Math.abs(at({ date: b }) - sx) < Math.abs(at({ date: a }) - sx) ? b : a);
      hair.setAttribute("x1", at({ date: near }));
      hair.setAttribute("x2", at({ date: near }));
      hair.style.opacity = ".4";

      const row = (pts, color, name) => {
        const p = pts.find(q => q.date === near);
        return p ? `<div class="tip-row"><span><i style="background:${color}"></i> ${name}</span>
                    <span>${p.v.toFixed(2)}</span></div>` : "";
      };
      tip.innerHTML = `<div class="tip-date">${esc(near)}</div>
        ${row(dem, "var(--dem-line)", "Dem")}${row(rep, "var(--rep-line)", "Rep")}`;
      tip.style.left    = Math.min(e.clientX + 14, innerWidth - 150) + "px";
      tip.style.top     = (e.clientY - 12) + "px";
      tip.style.opacity = "1";
    });

    svg.querySelector(".hit").addEventListener("mouseleave", () => {
      hair.style.opacity = "0";
      tip.style.opacity  = "0";
    });
  });
}

async function init() {
  const res  = await fetch("data.json");
  const data = await res.json();

  allMembers = data.members;
  CONGRESS = data.congress;
  TIERS = data.tiers;

  // Options come from the tier table for the same reason the legend does: one
  // rename in analyze_votes.py, and nothing here needs touching.
  document.getElementById("filter-label").insertAdjacentHTML("beforeend", tierOptions());

  document.getElementById("eyebrow").textContent =
    `${data.congress}th Congress · Updated weekly`;
  const scored = allMembers.filter(m => m.independence_score != null).length;
  document.getElementById("updated-at").textContent =
    `${scored} of ${allMembers.length} members scored · Last updated: ` +
    new Date(data.updated_at).toLocaleDateString("en-US", {
      year: "numeric", month: "long", day: "numeric"
    });

  renderSummaryCards(data.summary);
  renderTable();
  // Never let the trend block the page: it is the one section allowed to be absent.
  try { renderTrend(data.trend); } catch (err) { console.warn("trend skipped:", err); }
  route();
  window.addEventListener("hashchange", route);

  document.getElementById("tbody").addEventListener("click", e => {
    if (e.target.closest("a")) return;   // let the anchor do its own thing
    const tr = e.target.closest("tr[data-icpsr]");
    if (tr) location.hash = `#/member/${tr.dataset.icpsr}`;
  });

  document.getElementById("loading").style.display = "none";
  document.getElementById("app").style.display     = "block";

  // Controls
  ["search","filter-chamber","filter-party","filter-label","filter-leadership"].forEach(id =>
    document.getElementById(id).addEventListener("input", renderTable)
  );

  // Sort
  document.querySelectorAll("#main-table thead th[data-col]").forEach(th => {
    const sort = () => {
      const col = th.dataset.col;
      if (col === sortCol) sortDir *= -1;
      else { sortCol = col; sortDir = col === "name" || col === "state" || col === "chamber" ? 1 : -1; }
      updateSortHeaders();
      renderTable();
    };
    th.tabIndex = 0;
    th.addEventListener("click", sort);
    th.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sort(); }
    });
  });
  updateSortHeaders();   // stamp aria-sort on the initial column
}

init().catch(err => {
  document.getElementById("loading").innerHTML =
    `<div style="color:var(--rep);font-family:'DM Mono',monospace;font-size:.8rem">Failed to load data.json</div>`;
  console.error(err);
});
