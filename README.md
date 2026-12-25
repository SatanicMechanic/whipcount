# Congressional Independence Index

A weekly-updated dashboard scoring every member of Congress on how often they vote against the majority of their own party.

Nothing here is pinned to one Congress. Which one is in scope is derived from the date — the 1st convened in 1789 and each runs two years — so the weekly job rolls itself over on January 3 of every odd year. A Congress convenes weeks before Voteview publishes its first files, so until that data lands the build falls back one Congress and keeps serving the outgoing one, then switches on its own. `VOTES_CONGRESS` pins a specific one for rebuilding an old term; `party_code` is normalised on the way in because older files ship it as a float (`200.0`), which would otherwise leave every member of an older Congress uncaucused and unscored.

## How scores work

Each member receives an **Independence Score**: how often they voted against their party majority across every vote on legislation, *weighted by how united the rest of the party was*. Breaking ranks on a vote where your colleagues were unanimous is real independence; picking a side when they were split 50/50 is not. Each vote's weight is `|Yeas - Nays| / (Yeas + Nays)` among the member's caucus colleagues, with the member's own vote left out so a dissenter does not dilute the line they broke — 1.0 when the colleagues vote as a bloc, 0.0 when they are evenly divided. A vote on which the whole caucus tied has no line at all. "Legislation" means every vote that is not on a nomination, so it includes procedural votes and the election of the Speaker.

**Nomination deviation** is the same measure over votes on presidential nominations, which only the Senate holds. It has its own column and is not part of the score. Which way a confirmation vote counts as breaking ranks depends largely on who holds the White House: Susan Collins's rate on nominations fell from 54% in the 118th to 3% in the 119th, while her score on legislation went from 18.5% to 28.4%. Nominations were 55% of the Senate's party-split votes in the 119th. They are identified by Voteview's `PN` bill number, plus the resolutions that consider nominations en bloc, which carry an `SRES` number.

The score covers two kinds of vote, and each vote counts once. On a **party-split** vote the two party majorities disagreed, and breaking ranks means siding with the other party. On a **bipartisan** vote they agreed, and breaking ranks means voting No when both parties voted Yes, or the reverse. The two rates are published separately as `partisan_deviation_pct` and `consensus_deviation_pct`, with their vote counts, and the score is their weight-pooled total. The score has been defined three ways. First it was the plain average of the two rates, which gave the bipartisan votes half the score however few there were: about 31 units of weight against 340 in the 119th Senate, enough to rank Bernie Sanders above John Fetterman. Then it was the party-split rate alone, which left out the member who votes No when everyone else votes Yes: Thomas Massie's 44% on 173 bipartisan votes counted for nothing. Pooling counts both, in proportion to how many votes there were. A bipartisan vote is weighted by the member's own colleagues, like any other; the other party's cohesion decides only which kind of vote it is.

The consensus column carries its denominator (`66% of 51`) because the chambers do not supply comparable ones. Most of the House's bipartisan rollcalls are suspension-of-the-rules bills — the classic noncontroversial passage vote — and it holds between three and four times as many as the Senate, whose bucket includes many cloture motions and motions to proceed that happened to align. One Senate defection therefore moves that rate several times as far. (119th, data to September 2026: House 191, Senate 53.) Pooling handles this in the score, because a chamber with few bipartisan votes gets little of its score from them. For the column on its own, sorting groups the chambers rather than ranking them against each other. Filtering the bucket down to substantive passage votes was measured and rejected when the Senate bucket still held 13 nomination votes: it barely moved the House (191 -> ~148) and cut the Senate from 66 to ~21, and it would mean matching `vote_question` strings that Voteview can rename at any time.

| Tier | Score | Label |
|------|-------|-------|
| 0 | < 1.5%   | Mindless Drone |
| 1 | 1.5–4%   | Pushover      |
| 2 | 4–8%     | Free Agent |
| 3 | 8–20%    | Heretic |
| 4 | 20%+     | Lone Wolf |

The cuts were measured against the 117th, 118th and 119th: every band is occupied in all three and the top stays rare (5–6 members a term). The bottom band is wide on purpose — between a third and three fifths of each Congress — because a narrower cut could not be supported by the data: one vote moves a typical score by up to 0.2 points in the House and 0.3 in the Senate, so a line at 0.5% relabelled members on a single roll call. Every name reads the same direction — the scale disparages loyalty and credits deviation — which is why tier 2 is `Free Agent` and not `Loose Cannon`, the one rung that insulted the dissenter.

The bands live in exactly one place — `TIERS` in `analyze_votes.py` — and ship in `data.json` as `tiers`. The site builds its scale legend, filter options, histogram axis, ranges and every badge colour from that table, so renaming a band is a one-line edit and the site test reads the names back out of the Python to prove it. Members carry `independence_tier` — the id only, since `tiers` is in the same file and a stored copy of a derived name is one more thing that can drift. Snapshot distributions are archived as `label_dist`, a list indexed by tier id rather than a dict keyed by name: the archive is the one thing that cannot be regenerated, and it has to survive a rename.

**Attendance** is tracked separately and does *not* feed into the score. Over every rollcall their chamber held between their first and last recorded vote, `missed %` counts the ones with no Yea or Nay from them — Present, Not Voting, and the ones Voteview has no row for at all. That last case matters: the Speaker votes at his own discretion and is simply absent from a large share of House rollcalls, which a row count would score as perfect attendance. Bounding by first and last vote keeps members who arrived or left mid-congress from being charged for votes held outside their service. Showing up is not the same thing as being independent, so the two numbers stay apart.

Yea and Nay each cover a range of Voteview cast codes (1–3 and 4–6); all of them are counted. Only decisive Yea/Nay votes go into the score denominators. Scores are cumulative over the whole term rather than a rolling window, which is why they barely move week to week. Members with fewer than `MIN_VOTES` (30) recorded votes, or fewer than 30 votes on legislation (the score's own denominator), are left unscored — too small a denominator to mean anything. A tier label needs more: `MIN_LABEL_WEIGHT` (67) of cohesion weight, about 67 votes on which colleagues were united, so that one vote cannot move a member further than the bottom band is wide. A score below that is published with `independence_tier: null` and is not counted in `label_dist`.

**Party switchers** get a second row from Voteview, under a new ICPSR with the same `bioguide_id`. A member who stays in the same caucus is merged into one record under the first ICPSR: the colleagues they are compared with haven't changed. A member who changes caucus keeps two records, each scored against the colleagues of the time, each gated on its own votes and each counted in the totals. Both cases set `party_note`. Voteview records party but not caucus, so anyone outside the two parties needs a line in `INDEPENDENT_CAUCUS`; until it is added their votes under the new ICPSR are left unscored and the weekly run opens an issue.

**Read the score within a caucus, not just across the aisle.** The majority schedules the votes, so it mostly brings up ones that unite itself and split the minority. In the 119th the Senate medians are 0.89 (D) against 0.41 (R), while the House's are 0.61 and 0.70. Part of the Senate gap is agenda control, not temperament, so a Senate Democrat and a Senate Republican with the same score are not equally independent.

The table shows nine columns. `partisan_deviation_pct`, `partisan_votes` and the per-vote detail are on each member's page, and `party_unity_pct` stays in `data.json` only. The caucus cards name the three members at each end of a caucus. A member whose latest Yea or Nay (`last_vote`) is more than 60 days older than their chamber's most recent one has probably left office, so they are left off the cards; they stay in the table, the ranks and the totals.

Each member's page gives their rank within their own chamber and caucus (`3rd most independent of 218 House Democrats`), worked out in the page from the published scores; a member who never broke ranks is reported as last, with no ordinal. Every dissenting vote on that page links to its Voteview roll call, `https://voteview.com/rollcall/R` + chamber letter + three-digit Congress + four-digit roll number (`RH1190001`). Voteview does not link to the bill text, so the link stops there.

Fields nothing reads are not published: `consensus_loyalty_pct` was `100 - consensus_deviation_pct`, and `district` was never rendered.

**One procedural vote is left out for the Senate majority leader.** When cloture fails, the leader usually switches to Nay, because only a senator on the winning side can move to reconsider. A Nay by the majority leader on a rejected cloture motion that their party supported counts neither for nor against them, in the score, the dissent list or the chart. Voteview records the vote and not the motive, so this is a rule applied to every such vote. Without it, John Thune scores 3.48% on the 119th (data to September 2026), almost all of it from this tactic; with it, 0.15%.

**Floor leaders are flagged, not excluded.** The Speaker plus each party's leader and whip in each chamber carry a `leadership` field; the table badges them and the filter can hide or isolate them. They schedule the votes they then vote on, so their loyalty is partly loyalty to an agenda they set themselves — in the 119th the Speaker came out among the most loyal handful of his caucus, on the subset of votes he chose to cast. Excluding them outright would drop the first names anyone looks up, so the call is left to the reader.

**The scoring is symmetric between the parties.** Rescoring the 119th with the Democratic and Republican labels exchanged in the source data leaves all 543 members' scores identical. Exchanging Yea and Nay changes one member, the Senate majority leader, because the cloture rule above applies only to a Nay. What no formula removes is agenda control, described above.

## Versioning

The page header carries a date version (`v2026.12.26`) linking to the pull request that describes the change. It is typed by hand in `docs/index.html` and bumped only when the maths or the display changes, so the weekly data refresh does not move it. There are no releases and no changelog; the linked pull request is the record. A fork should point the link at its own repository, and add that address to the allowed outbound links in `tests/test_site.mjs`.

## Self-checks

Three suites, no dependencies between them and none installed for them:

| | What it covers |
|---|---|
| `python3 tests/test_scoring.py` | The scoring pipeline against a synthetic Voteview fixture, plus every upstream-drift path |
| `node tests/test_site.mjs` | The page's functions against a stub DOM — sorting, filtering, the trend chart, the tier table |
| `node tests/test_browser.mjs` | The real page in a real browser: CSP violations, console errors, failed requests, and what actually rendered |

The browser check exists because the other two cannot see what the browser decides. It builds the fixture site, serves it over HTTP so `'self'` means something, and drives a headless Chromium over the remote-debugging protocol using node's built-in WebSocket — no browser-automation dependency and no downloaded browser binaries. It picks up Chrome, Chromium, Edge or Brave, in that order; `CHROME_PATH` overrides. It gates the weekly publish, which force-pushes the site with nobody watching.

## History

Each weekly run archives a summary-only snapshot to `docs/history/`, tagged with its Congress, as a record of what the site said that week. There is no per-member series: it was measured, and the median member moves 0.02 points week over week while the only large swings are new arrivals thrashing on a small denominator. About 100 lines a week instead of 4,500. The page does not read the archive. Snapshots dated before 2026-12-26 used the party-split-only score, so their averages and band counts are not comparable with later ones.

The **Caucus drift** chart shows whether a caucus is holding together *now*, House and Senate as separate panels on one shared vertical scale. A season-to-date figure cannot show that, because it flattens as votes pile up. A few members can still drive the line (in the 119th, five Republican senators account for about three fifths of their caucus's defections), so a rise means more breaking of ranks, not necessarily a caucus-wide shift. So the build computes it from dated rollcalls: each weekly point is the whole caucus's weighted deviation on legislation, the same votes as the score, over the trailing 180 days. A window holding fewer than 30 such votes gets no point, and the line breaks there instead of bridging it. Because it needs no archive, any Congress gets the chart as soon as it has voted enough.

**The Speaker is derived, not configured.** It is the only leadership post decided by a recorded vote, so Voteview already has it: `vote_question` is `Election of the Speaker` and the winner sits in `vote_result` as `Surname (ST)` (the 118th and 119th; the 116th and 117th files give the surname alone, so rebuilding those leaves the Speaker unflagged). The build takes the most recent such vote and matches it to a member, which means a mid-Congress replacement — 2023's McCarthy to Johnson — resolves with no edit at all. If the name doesn't match exactly one member, the Speaker goes unflagged and it is reported rather than guessed.

The other four posts per chamber are not derivable at any price: both parties elect their floor leaders and whips in closed conference and caucus meetings that never produce a rollcall. `Election of the Speaker` is the only leadership question Voteview records, and the Senate has no equivalent at all. Those four stay in `LEADERSHIP_BY_CONGRESS`, keyed by Congress because ICPSR numbers follow the person and not the post — one flat table carried forward would keep calling a former whip "Whip" for the rest of his career. An unlisted Congress leaves them unflagged and files an issue, which is how each new term gets the table filled in.

## Watching the data source

Voteview is a third party that can change its files whenever it likes, so the build checks what it gets. A missing or renamed column stops the run — there is no sensible way to score without it. A `chamber`, `party_code`, or `cast_code` the script doesn't recognise is the more dangerous case, because nothing would otherwise go wrong: an unknown cast code just falls into the "missed" bucket and the index is quietly incorrect. Those are recorded and the build still publishes.

Anything unexpected lands in `schema-drift.txt`, and the weekly workflow turns a non-empty report into a GitHub issue — commenting on the open one rather than filing a new issue every Monday. A clean run deletes the file, so a fixed problem stops nagging. Two maintenance conditions ride the same channel: an unmapped member who needs a caucus decision, and a Congress with no leadership table. That last one is what makes the January rollover a task in the tracker rather than a silent omission. The decision goes in `INDEPENDENT_CAUCUS` — `"D"`, `"R"`, or `None` for neither — and the weekly run goes quiet.

Data sourced from [Voteview.com](https://voteview.com). Sanders and King are scored against the Democratic caucus they align with, and Kiley against the Republican one (the House Clerk lists Kiley's caucus as R); all three are displayed as Independent. Anyone else Voteview codes as Independent has no caucus to measure deviation against and is left out of the index — the build prints their names so the omission is never silent. The President appears in Voteview's vote files (announced positions are recorded as cast codes) and is excluded entirely. So are the six non-voting delegates (DC, PR, VI, GU, AS, MP): barred from final-passage votes, their record is a Committee-of-the-Whole subset of a few dozen votes against a chamber norm of hundreds, and the resulting "missed" rate — well past 80% — is the franchise rather than attendance. Ranking them beside voting members would compare two different things, so they are dropped from the index and from the party-cohesion tallies — the build prints their names.

## Running your own copy

This one is already deployed; the steps below are for standing up a fork.

### 1. Create repo and push files

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

### 2. Enable GitHub Pages

- Go to repo **Settings → Pages**
- Source: **Deploy from a branch**
- Branch: `site` · Folder: `/ (root)`
- The `site` branch is created by the Action on its first run — run the Action before setting this.
- Click **Save**

### 3. Run the Action once to generate initial data

- Go to **Actions → Update Voting Index**
- Click **Run workflow**

After ~30 seconds the built `docs/` tree is force-pushed to the `site` branch and the site is live. The bulk outputs (`data.json`, `members/`) are gitignored on `main` and only ever exist on `site`; the only thing committed back is `docs/history/`, which cannot be regenerated. It goes to the `history` branch, not `main`, because `main` requires the `validate` check on every push and an unattended bot commit can't have it.

The Action runs automatically every Monday at 7:50am UTC thereafter.

## Local development

```bash
uv run --with requests python3 analyze_votes.py          # generates docs/data.json, docs/members/, docs/history/
python3 tests/test_scoring.py     # scoring self-check, no network needed
node tests/test_site.mjs          # site self-check: table, cards, ranks, trend chart
node tests/test_browser.mjs       # the real page in a headless browser
cd docs && python3 -m http.server 8000
# open http://localhost:8000
```

---
# disclaimer

The author has zero background in data science, python, or anything else.  This may all be hallucinatory AI slop.  Enter at your own risk. ooooh, scaaaaary...
