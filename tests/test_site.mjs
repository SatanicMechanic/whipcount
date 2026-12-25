#!/usr/bin/env node
/**
 * Self-check for docs/index.html. Runs the page's own JS against synthetic
 * payloads under a stub DOM — no browser, no dependencies.
 *
 *     node tests/test_site.mjs
 *
 * Covers what breaks at the turn of a Congress:
 *   1. January payload — 0 members, every summary group {}. renderSummaryCards
 *      runs before the loading screen is hidden, so a throw there is a blank site.
 *   2. Trend chart — a window too thin to have a rate is a gap, and a payload
 *      without a trend block must not break the page.
 *   3. End labels must not collide when the two caucus averages converge.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const GROUPS = ["all", "house", "senate", "house_dem", "house_rep", "senate_dem", "senate_rep"];
const SERIES = ["house_dem", "house_rep", "senate_dem", "senate_rep"];

// The score bands are defined once, in analyze_votes.py, and shipped in data.json.
// Read them from there rather than restating them: that is the whole point of the
// tier table, and it means a rename in the Python is exercised here for free.
const TIERS = [...fs.readFileSync(path.join(ROOT, "analyze_votes.py"), "utf8")
  .matchAll(/\{"id": (\d+),\s+"max": ([\d.]+|None),\s+"name": "([^"]+)"\}/g)]
  .map(m => ({ id: +m[1], max: m[2] === "None" ? null : +m[2], name: m[3] }));
if (TIERS.length !== 5) throw new Error(`parsed ${TIERS.length} tiers from analyze_votes.py, want 5`);

let failures = 0;
const check = (name, ok, detail = "") => {
  if (!ok) failures++;
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${detail ? "  " + detail : ""}`);
};

// ── Stub DOM ─────────────────────────────────────────────────────────────────
const els = {};
const el = id => (els[id] ??= {
  id, innerHTML: "", textContent: "", value: "", style: {}, dataset: {}, attrs: {},
  querySelector: () => null, querySelectorAll: () => [], addEventListener: () => {},
  setAttribute(k, v) { this.attrs[k] = v; },
});
globalThis.document = { getElementById: el, querySelectorAll: () => [], addEventListener: () => {} };
globalThis.window = { addEventListener: () => {} };
globalThis.location = { hash: "" };

const html = fs.readFileSync(path.join(ROOT, "docs", "index.html"), "utf8");
const app = fs.readFileSync(path.join(ROOT, "docs", "app.js"), "utf8");
const src = app.replace(/init\(\)\.catch\([\s\S]*$/, "");   // don't boot the page
const page = await import("data:text/javascript;base64," + Buffer.from(
  src + "\nexport {renderSummaryCards, renderTable, renderTrend, trendPanel, updateSortHeaders, caucusRank, voteUrl, hasLeft};" +
        "\nexport function setCongress(c){ CONGRESS = c; }" +
        "\nexport function setMembers(m){ allMembers = m; }" +
        "\nexport function allMembersForTest(){ return allMembers; }" +
        "\nexport function setSort(c,d){ sortCol = c; sortDir = d; }" +
        "\nexport function setTiers(t){ TIERS = t; }" +
        "\nexport {tierOptions};" +
        "\nexport {filteredMembers};").toString("base64"));

page.setTiers(TIERS);

// ── 1. The January payload ───────────────────────────────────────────────────
console.log("\nJanuary payload (0 members, every summary group empty)");
const empty = { congress: 120, members: [], summary: Object.fromEntries(GROUPS.map(g => [g, {}])) };
try {
  page.setMembers(empty.members);
  page.renderSummaryCards(empty.summary);
  check("renderSummaryCards survives empty groups", true);
} catch (e) {
  check("renderSummaryCards survives empty groups", false, e.message);
}
check("cards show a zero count", els["summary-cards"].innerHTML.includes("0 members"));
check("no NaN/undefined in cards", !/NaN|undefined/.test(els["summary-cards"].innerHTML));
try {
  page.renderTable();
  check("renderTable survives zero members", els["tbody"].innerHTML.includes("NO MEMBERS SCORED YET"));
} catch (e) {
  check("renderTable survives zero members", false, e.message);
}
check("distribution survives zero members", els["hist-sub"].textContent === "no scored members");
check("no NaN/undefined in empty distribution", !/NaN|undefined/.test(els["hist-grid"].innerHTML));

// ── 1b. The distribution histogram ───────────────────────────────────────────
// The pile-up is the finding, so the chart has to survive one bin holding nearly
// everyone: bars scale to the largest bin, not the total.
console.log("\nDistribution histogram");
const member = (score, tier) => ({
  icpsr: Math.random(), name: "X", party: "D", state: "NY", chamber: "House",
  independence_score: score, independence_tier: tier, missed_pct: 0,
  party_unity_pct: 100, consensus_deviation_pct: 0, partisan_votes: 100,
  consensus_votes: 10, nomination_deviation_pct: null, nomination_votes: 0, leadership: null,
});
const skewed = [
  ...Array.from({ length: 90 }, () => member(0.4, 0)),
  ...Array.from({ length: 9 },  () => member(3.0, 1)),
  member(33.0, 4),
];
page.setMembers(skewed);
page.renderTable();
const distGrid = els["hist-grid"].innerHTML;
check("all five bins rendered", (distGrid.match(/hist-bar/g) || []).length === 5);
check("largest bin is full height", /height:100%/.test(distGrid));
check("counts and shares shown", distGrid.includes("90 · 90%") && distGrid.includes("1 · 1%"));
check("empty bins render at zero, not NaN", distGrid.includes("height:0%") && !/NaN|undefined/.test(distGrid));
check("subtitle counts scored members", els["hist-sub"].textContent.startsWith("100 scored members"));
check("empty bins draw nothing at all", /height:0%;min-height:0px/.test(distGrid));
// Ranges are derived from the same cut points the tiers carry, so re-thresholding
// cannot leave a stale literal here. The first is escaped — a bare "<0.5%" would
// start a tag.
const firstRange = `&lt;${+TIERS[0].max}%`, lastRange = `${+TIERS.at(-2).max}%+`;
check("axis carries chip, range and every tier name",
  TIERS.every(t => els["hist-x"].innerHTML.includes(t.name)) &&
  els["hist-x"].innerHTML.includes(firstRange) &&
  els["hist-x"].innerHTML.includes(lastRange),
  els["hist-x"].innerHTML.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim());
check("bars have a text alternative", /Mindless Drone 90/.test(els["hist-grid"].attrs["aria-label"]));
check("filter options are generated from the same table",
  page.tierOptions() === TIERS.map(t => `<option value="${t.id}">${t.name}</option>`).join(""),
  page.tierOptions());

// Picking one bin from the label filter must not collapse the chart to that bin —
// the histogram is the context for the filtered table, so it ignores that one filter.
els["filter-label"].value = "1";   // tier id, not the display name
page.renderTable();
check("label filter narrows the table", els["tbody"].innerHTML.match(/<tr/g).length === 9);
check("label filter leaves the distribution whole",
  els["hist-sub"].textContent.startsWith("100 scored members") &&
  els["hist-grid"].innerHTML.includes("90 · 90%"));
els["filter-label"].value = "";

// A score on too few votes is listed, never named or binned, and both views say why.
page.setMembers([member(0.4, 0), { ...member(3.0, null), party_note: "Was R until Mar 2025" }]);
page.renderTable();
check("a thin score says so", els["tbody"].innerHTML.includes("Too few votes"));
check("a switcher's row carries the note", els["tbody"].innerHTML.includes("Was R until Mar 2025"));
check("the histogram counts the unlabelled apart", els["hist-sub"].textContent ===
  "1 labelled members by independence score · 1 more with too few votes for a label");
// Cards name both ends of a caucus; a score too thin to label is never named.
const D = (name, score, tier, votes = 100) =>
  ({ ...member(score, tier), name, caucus: "D", partisan_votes: votes });
const gone = { ...D("Gone", 0, 0, 500), last_vote: "2025-01-10" };   // left office: scored, not named
page.setMembers([{ ...D("Top", 30, 4), last_vote: "2025-12-01" }, gone, D("Thin", 50, null), D("Mid", 2, 1), D("Low", 0.2, 0),
  D("ZeroA", 0, 0, 400), D("ZeroB", 0, 0, 300), D("ZeroC", 0, 0, 200), D("ZeroD", 0, 0, 100)]);
page.renderSummaryCards({ house_dem: { count: 9, label_dist: [6, 1, 0, 0, 1] } });
const card = els["summary-cards"].innerHTML.split('class="card ')[1];
const [topHalf, lowHalf] = card.split("Marches in lockstep");
check("cards name who breaks ranks most", topHalf.includes(">Top<") && !card.includes(">Thin<"));
check("cards name the lockstep end, firmest record first",
  lowHalf.indexOf(">ZeroA<") > -1 && lowHalf.indexOf(">ZeroA<") < lowHalf.indexOf(">ZeroC<")
  && !lowHalf.includes(">ZeroD<"), lowHalf.replace(/<[^>]+>|\s+/g, " ").slice(0, 120));
check("a tie at the bottom is counted, not hidden", lowHalf.includes("and 1 more at 0.0%"));
check("cards keep the bottom-band count", card.includes("6 of 9 rate"));
check("a member who has left is not named on a card", !card.includes(">Gone<") && page.hasLeft(gone)
  && !page.hasLeft(D("NoDate", 1, 0)));

// Rank is within chamber and caucus, counts ties as ties, and never praises a zero.
const ranked = n => page.caucusRank(page.allMembersForTest().find(m => m.name === n));
check("rank: first", ranked("Thin") === "Most independent of 9 House Democrats", ranked("Thin"));
check("rank: ordinal", ranked("Mid") === "3rd most independent of 9 House Democrats", ranked("Mid"));
check("rank: zero score", ranked("ZeroA") === "Never broke ranks · last of 9 House Democrats", ranked("ZeroA"));
check("rank: none without a score", page.caucusRank(D("X", null, null)) === "");
page.setCongress(119);
check("the page carries a dated version linking to the change list",
  /class="version" href="https:\/\/github\.com\/[^"]+\/pull\/\d+"[^>]*>v\d{4}\.\d{2}\.\d{2}</.test(html));
check("vote link", page.voteUrl({ chamber: "Senate", rollnumber: 498 }) === "https://voteview.com/rollcall/RS1190498"
  && page.voteUrl({ chamber: "House", rollnumber: null }) === null);

// ── 1c. Consensus deviation is never ranked across chambers ─────────────────
// The Senate's consensus bucket is a ~65-vote procedural residue against the
// House's ~191 suspension bills, so a combined leaderboard on that column would
// compare two different things. Sorting it groups by chamber instead.
console.log("\nConsensus deviation sort");
const mixed = [
  { ...member(1, 1), name: "SenHigh", chamber: "Senate", consensus_deviation_pct: 60, consensus_votes: 65 },
  { ...member(1, 1), name: "HouseHigh", chamber: "House", consensus_deviation_pct: 40, consensus_votes: 191 },
  { ...member(1, 1), name: "HouseLow", chamber: "House", consensus_deviation_pct: 5, consensus_votes: 191 },
  { ...member(1, 1), name: "SenLow", chamber: "Senate", consensus_deviation_pct: 2, consensus_votes: 65 },
];
page.setMembers(mixed);
page.setSort("consensus_deviation_pct", -1);
const order = page.filteredMembers().map(m => m.name);
check("chambers grouped, not interleaved", order.join() === "HouseHigh,HouseLow,SenHigh,SenLow", order.join());
check("still ranked within each chamber",
  order.indexOf("HouseHigh") < order.indexOf("HouseLow") &&
  order.indexOf("SenHigh") < order.indexOf("SenLow"));
page.renderTable();
check("denominator shown beside the rate", els["tbody"].innerHTML.includes("of 65"));
page.setSort("independence_score", -1);

// ── 1c-bis. Nomination deviation is its own column ───────────────────────────
console.log("\nNomination deviation column");
page.setMembers([
  { ...member(1, 0), name: "Sen", chamber: "Senate", nomination_deviation_pct: 12.5, nomination_votes: 437 },
]);
page.renderTable();
const senRow = els["tbody"].innerHTML;
check("Senate rate shown with its denominator", senRow.includes("12.5%") && senRow.includes("of 437"));
const thead = html.slice(html.indexOf('id="main-table"'), html.indexOf("</thead>", html.indexOf('id="main-table"')));
const nHeads = (thead.match(/data-col=/g) || []).length, nCells = (senRow.match(/<td/g) || []).length;
check("one cell per column header", nHeads === nCells && thead.includes('data-col="nomination_deviation_pct"'),
  `${nHeads} headers, ${nCells} cells`);
page.setMembers([{ ...member(1, 0), name: "Rep" }]);
page.renderTable();
check("a member with no nomination votes shows no denominator",
  !/of 0\b/.test(els["tbody"].innerHTML));

// ── 1d. Sort headers ─────────────────────────────────────────────────────────
// A member page leaves its own <thead><th> in the DOM after you navigate back —
// they have no .sort-arrow, so anything selecting "thead th" globally throws on
// the next header click and the table silently stops sorting.
console.log("\nSort headers");
const th = (col) => ({
  dataset: col ? { col } : {},
  classList: { toggle(){} },
  attrs: {}, setAttribute(k, v) { this.attrs[k] = v; },
  querySelector: sel => col && sel === ".sort-arrow" ? { textContent: "" } : null,
});
const mainThs = [th("name"), th("independence_score")];
const detailTh = th(null);                       // a member page's Date column
document.querySelectorAll = sel =>
  sel.includes("#main-table") ? mainThs : [...mainThs, detailTh];
let threw = null;
try { page.updateSortHeaders(); } catch (e) { threw = e.message; }
check("survives a member page's headers still in the DOM", threw === null, threw || "");
check("aria-sort stamped on the sorted column",
  mainThs[1].attrs["aria-sort"] === "descending", JSON.stringify(mainThs[1].attrs));
check("aria-sort not stamped on unrelated tables",
  detailTh.attrs["aria-sort"] === undefined, JSON.stringify(detailTh.attrs));
document.querySelectorAll = () => [];

// ── 1e. No third-party origins ───────────────────────────────────────────────
// The CSP is meta-only (GitHub Pages sets no headers), so it is the whole defence
// and it says 'self'. A resource pointing anywhere else is dead on arrival — the
// page would silently lose its fonts rather than fall back to them. GoatCounter
// is the one deliberate exception, allowlisted in the CSP itself.
console.log("\nThird-party resources");
const external = [...(html + app).matchAll(/(?:src|href)="(https?:\/\/[^"]+)"/g)]
  .map(m => m[1])
  .filter(u => !/^https:\/\/voteview\.com/.test(u))   // the data credit in the footer, an <a>
  .filter(u => !/^https:\/\/github\.com\/SatanicMechanic\/whipcount\//.test(u))   // the version's change list, an <a>
  .filter(u => !/^https:\/\/gc\.zgo\.at\//.test(u));  // GoatCounter's counter script
check("no unexpected third-party resources loaded", external.length === 0, external.join(" "));
check("every tier has a colour", TIERS.every(t => html.includes(`--s${t.id}:`)));
check("member page shows the nomination card", app.includes("nomination votes · not in the score"));
// The score pools two kinds of vote; the member page has to show both parts.
check("member page shows both parts of the score",
  app.includes("votes where the parties split · part of the score") &&
  app.includes("votes where the parties agreed · part of the score"));
check("CSP declared",/http-equiv="Content-Security-Policy"/.test(html));
const scriptSrc = html.match(/content="default-src[^"]*?script-src ([^;"]*)/)?.[1];
check("script-src has no 'unsafe-inline'", !!scriptSrc && !scriptSrc.includes("'unsafe-inline'"), scriptSrc);
// From <body> on: the CSP comment in the head mentions tags in prose.
const scripts = html.slice(html.indexOf("<body")).match(/<script\b[^>]*>/gi) ?? [];
check("no inline script blocks", scripts.length > 0 && scripts.every(s => /\ssrc=/.test(s)), scripts.join(" "));
check("cross-origin scripts carry an integrity hash",
  scripts.filter(s => /\ssrc="http/.test(s)).every(s => /\sintegrity="sha384-[^"]+"/.test(s)), scripts.join(" "));
check("fonts are served from this repo",
  (html.match(/src: url\(fonts\/[^)]+\.woff2\)/g) || []).length >= 4);

// ── 2. Trend chart ───────────────────────────────────────────────────────────
// The build computes each point over a trailing window; the page only draws.
// A window with no rate is a gap — never a zero, never bridged.
const DAY = 86400000;
const points = (n, value = (k, i) => 1 + i * .2) => Array.from({ length: n }, (_, i) => ({
  date: new Date(Date.UTC(2027, 0, 12) + i * 7 * DAY).toISOString().slice(0, 10),
  ...Object.fromEntries(SERIES.map(k => [k, value(k, i)])),
}));
const draw = pts => {
  els["trend"] = els["trend-grid"] = els["trend-sub"] = undefined;
  page.renderTrend(pts && { window_days: 180, points: pts });
  return els["trend-grid"]?.innerHTML ?? "";
};
const shown = () => els["trend"]?.dataset.state === "ready";
const paths = grid => [...grid.matchAll(/class="series" d="([^"]+)"/g)].map(m => m[1]);
const moves = d => (d.match(/M/g) || []).length;
const vertices = d => (d.match(/[ML]/g) || []).length;

console.log("\nTrend chart · trailing-window series");
let grid = draw(points(10, (k, i) => i < 2 ? null : 1 + i * .2));
check("shown", shown());
check("two panels", (grid.match(/trend-panel/g) || []).length === 2);
check("four series drawn", paths(grid).length === 4);
check("no NaN/undefined/null reaches the page", !/NaN|Infinity|undefined|null/.test(grid));
check("leading empty windows are not plotted",
  paths(grid).every(d => vertices(d) === 8 && moves(d) === 1), paths(grid).map(vertices).join());
check("subtitle states the window", (els["trend-sub"]?.textContent ?? "").includes("180 days"),
  els["trend-sub"]?.textContent);
check("axis labels carry the year", /class="axis-lbl"[^>]*>[A-Z][a-z]{2} 2027</.test(grid));
check("chart is labelled as a defection rate", grid.includes('aria-label="House party defection rate'));

console.log("\nTrend chart · gaps");
grid = draw(points(10, (k, i) => k === "senate_rep" && i === 5 ? null : 2));
check("a thin window breaks the line", paths(grid).map(moves).join() === "1,1,1,2", paths(grid).map(moves).join());
check("the gap is not drawn as a point", paths(grid).map(vertices).join() === "10,10,10,9",
  paths(grid).map(vertices).join());
grid = draw(points(7, (k, i) => k === "senate_rep" && (i === 4 || i === 6) ? null : 2));
// Point 5 sits between two gaps, and a bare move-to paints nothing.
check("an isolated point is still visible", /M[\d.]+,[\d.]+h0/.test(paths(grid)[3] ?? ""), paths(grid)[3]);

console.log("\nTrend chart · gate");
draw(points(2));
check("hidden with only two points", !shown());
draw(points(10, () => null));
check("hidden when no window has a rate", !shown());
draw([]);
check("hidden at the start of a Congress", !shown());
let trendThrew = null;
try { draw(undefined); } catch (e) { trendThrew = e.message; }
check("data.json without a trend block is survivable", trendThrew === null && !shown(), trendThrew || "");

// ── 3. Label collision ───────────────────────────────────────────────────────
console.log("\nConverged caucuses (averages 0.04 apart)");
const conv = points(4, (k, i) => 5 + (k.endsWith("dem") ? .02 : -.02) * i);
const panel = page.trendPanel({ title: "House", d: "house_dem", r: "house_rep" }, conv);
const ys = [...panel.matchAll(/class="end-lbl" x="[\d.]+" y="([\d.]+)"/g)].map(m => +m[1]);
check("end labels stay >= 10px apart", Math.abs(ys[0] - ys[1]) >= 10,
  `gap ${Math.abs(ys[0] - ys[1]).toFixed(1)}px`);

// data-* are HTML-escaped now (a snapshot date is untrusted text); the browser
// decodes them on dataset access, so the test has to decode them too.
const unesc = t => t.replace(/&quot;/g, '"').replace(/&lt;/g, "<")
                    .replace(/&gt;/g, ">").replace(/&amp;/g, "&");
check("chart data attributes are escaped", /data-geom="[^']*"/.test(panel));
const { W, P } = JSON.parse(unesc(panel.match(/data-geom="([^"]+)"/)[1]));
const dots = [...panel.matchAll(/cx="([\d.]+)" cy="([\d.]+)"/g)].map(m => [+m[1], +m[2]]);
check("marks stay inside the plot box", dots.every(([x]) => x >= P.l - .5 && x <= W - P.r + .5));

console.log(failures ? `\n${failures} failure(s)` : "\nall good");
process.exit(failures ? 1 : 0);
