#!/usr/bin/env python3
"""
Congressional Voting Independence Index
Downloads Voteview data, scores each member, outputs JSON for GitHub Pages site.

Nothing is pinned to one Congress: which one is in scope comes from today's date,
so the weekly job rolls itself over every odd January. Set VOTES_CONGRESS to pin
a specific one for rebuilding an old term.
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict
from contextlib import suppress
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────────
VOTEVIEW_BASE = "https://voteview.com/static/data/out"
# VOTES_DATA_DIR relocates the CSV directory. VOTES_OFFLINE=1 skips the download
# and reuses whatever is already there. They are separate on purpose: relocating
# the cache must never silently stop fetching and republish stale data.
DATA_DIR = Path(os.environ.get("VOTES_DATA_DIR", "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OFFLINE = os.environ.get("VOTES_OFFLINE") == "1"


def congress_on(day):
    """Which Congress is sitting on `day`.

    The 1st convened in 1789 and each runs two years, so the arithmetic is
    exact — no table to maintain. A Congress convenes on January 3 of the odd
    year, so shift back two days to keep Jan 1-2 with the outgoing one.
    """
    return ((day - timedelta(days=2)).year - 1789) // 2 + 1


# VOTES_CONGRESS pins a specific Congress — needed to rebuild an old one, and
# what the self-check uses so its fixture doesn't expire on New Year's Day.
CONGRESS = int(os.environ.get("VOTES_CONGRESS") or congress_on(datetime.now(timezone.utc).date()))
PINNED = bool(os.environ.get("VOTES_CONGRESS"))

MIN_VOTES = 30       # exclude members with fewer than this many classified votes
# A label needs this much cohesion weight behind the score, about 67 votes on which the
# member's colleagues were united. With less, one vote can move them further than the
# bottom band is wide (100 / 67 = 1.5).
MIN_LABEL_WEIGHT = 67
MAX_DISSENTS = 500   # per-member detail file cap

# ── Download ───────────────────────────────────────────────────────────────────
# ponytail: no local cache — CI checks out fresh and gitignores data/, so a
# conditional-GET cache never survives between runs. Just fetch every time.
if OFFLINE:
    print(f"! OFFLINE — reusing the CSVs already in {DATA_DIR}, downloading nothing")
else:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    # Voteview is one university host and a transient 5xx used to skip the whole
    # weekly publish. 404 stays un-retried: it is the "not published yet" answer
    # the fallback below depends on.
    http = requests.Session()
    http.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}))))

    def download(congress):
        """Fetch all six CSVs. False if Voteview has none for this Congress yet."""
        for kind in ("votes", "members", "rollcalls"):
            for ch in ("H", "S"):
                url = f"{VOTEVIEW_BASE}/{kind}/{ch}{congress}_{kind}.csv"
                r = http.get(url, timeout=60)
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                (DATA_DIR / Path(url).name).write_bytes(r.content)
                print(f"Downloaded: {url}")
        return True

    # A Congress convenes January 3, but Voteview publishes days or weeks later,
    # and the two chambers don't necessarily land together. Fall back one Congress
    # rather than failing every weekly run during the gap — the site keeps serving
    # the outgoing Congress until the new one's data lands, then switches itself.
    if not download(CONGRESS):
        if PINNED:
            raise SystemExit(f"Voteview has no data for Congress {CONGRESS}")
        print(f"! Voteview has no Congress {CONGRESS} data yet — using {CONGRESS - 1}")
        CONGRESS -= 1
        if not download(CONGRESS):
            raise SystemExit(f"Voteview has no data for Congress {CONGRESS}")

# ── Upstream schema ────────────────────────────────────────────────────────────
# Voteview is a third party that can change its files at any time. A renamed
# column would otherwise surface as a bare KeyError hundreds of lines down; a new
# cast_code or chamber value would not surface at all — it would silently stop
# being counted, and the index would just be quietly wrong. Check both, write
# anything unexpected to the drift report, and let CI open an issue from it.
REQUIRED_COLUMNS = {
    "members":   {"icpsr", "chamber", "state_abbrev", "party_code", "bioname", "bioguide_id"},
    "votes":     {"icpsr", "chamber", "rollnumber", "cast_code"},
    "rollcalls": {"chamber", "rollnumber", "date", "bill_number",
                  "vote_question", "vote_desc", "vote_result"},
}
KNOWN_CHAMBERS = {"House", "Senate", "President"}
KNOWN_CAST_CODES = set(range(10))   # 0 not a member · 1-6 Yea/Nay · 7-8 Present · 9 Not Voting
KNOWN_PARTY_CODES = {"100", "200", "328"}
SCHEMA_REPORT = Path(os.environ.get("VOTES_SCHEMA_REPORT", "schema-drift.txt"))
MAX_DRIFT_LINES = 25   # backstop: an issue body has a size limit, and so does a reader
drift = {}   # key -> first message seen; insertion-ordered


def note_drift(key, msg):
    """Record one line per distinct `key`, keeping the first example seen.

    Keyed rather than deduped by message text: the messages carry an example
    rollcall or member, so a whole cast_code family changing would otherwise
    emit a line per row — hundreds of thousands of them, and an issue body far
    past GitHub's limit.
    """
    drift.setdefault(key, msg)


def fail_schema(msg):
    """Unrecoverable drift: record it for CI, then stop."""
    SCHEMA_REPORT.write_text(msg + "\n")
    raise SystemExit(f"! {msg}")


def as_int(raw, field, context):
    """int(raw), or None plus one drift line — never an exception.

    A traceback here is the worst outcome available: it writes no schema-drift.txt,
    so the workflow's report step finds nothing, files no issue, and skips the
    publish. The site then serves the last good build indefinitely with no signal.
    Keyed by field, not by value: a column that changes format changes it on every
    row, and one line per row would be hundreds of thousands of them.
    """
    try:
        return int(raw)
    except (ValueError, TypeError):
        note_drift(("non-numeric", field),
                   f"{field}: expected a number, got {raw!r} (e.g. {context}) "
                   f"— those rows are skipped")
        return None


def party_code(raw):
    """Normalise Voteview's party_code, which older files ship as a float.

    The 117th writes "200.0" where the 119th writes "200", so a plain string match
    leaves every member of an older Congress uncaucused and unscored — and
    VOTES_CONGRESS is the documented way to rebuild an old term. A value that is
    not numeric at all passes through untouched, to be caught by the check against
    KNOWN_PARTY_CODES rather than swallowed here.
    """
    try:
        return str(int(float(raw)))
    except (ValueError, TypeError):
        return raw


def read_csv(name, kind):
    with open(DATA_DIR / name, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = set(reader.fieldnames or [])   # not set(rows[0]) — files can be empty
    missing = REQUIRED_COLUMNS[kind] - header
    if missing:
        fail_schema(f"{name}: Voteview dropped or renamed column(s): {', '.join(sorted(missing))}")
    return rows

# ── Members ────────────────────────────────────────────────────────────────────
# 100=D, 200=R, 328=Independent. Voteview records a member's party, not the caucus they
# sit with, so everyone outside the two parties needs a line here: "D", "R", or None once
# confirmed to sit with neither. Until then they are reported and left unscored. For the
# House, clerk.house.gov/xml/lists/MemberData.xml has a <caucus> field.
CAUCUS        = {"100": "D", "200": "R"}
DISPLAY_PARTY = {"100": "D", "200": "R", "328": "I"}
INDEPENDENT_CAUCUS = {
    29147: "D",   # Sanders (VT)
    41300: "D",   # King (ME)
    92336: "R",   # Kiley (CA), after leaving the party in March 2026
}

# Non-voting delegates. They are barred from final-passage votes, so their
# record is a Committee-of-the-Whole subset — tens of votes against a chamber
# norm of hundreds — and their "missed" rate is the franchise, not attendance.
# Ranking them against voting members compares two different things, so they
# are dropped outright (unlike leaders, who are only flagged).
DELEGATE_STATES = {"DC", "PR", "VI", "GU", "AS", "MP"}

# Floor leaders schedule the votes they then vote on, so their loyalty is partly
# loyalty to their own agenda. Flagged rather than excluded — they are the first
# names a reader looks up.
#
# The Speaker is NOT here: it is elected on the floor, so it comes out of the
# rollcall data further down. These are the posts both parties fill in closed
# conference and caucus meetings, which produce no vote for Voteview to record.
#
# Keyed by Congress on purpose. ICPSR numbers follow the person, not the post, so
# one flat table carried forward would keep calling a former whip "Whip" for the
# rest of his career. An unlisted Congress flags nobody and says so at the end of
# the build — a missing badge is recoverable, a wrong one is a false claim.
LEADERSHIP_BY_CONGRESS = {
    119: {
        20759: "Majority Leader",  # Scalise (R-LA)
        21531: "Majority Whip",    # Emmer (R-MN)
        21343: "Minority Leader",  # Jeffries (D-NY)
        21375: "Minority Whip",    # Clark (D-MA)
        29754: "Majority Leader",  # Thune (R-SD)
        40707: "Majority Whip",    # Barrasso (R-WY)
        14858: "Minority Leader",  # Schumer (D-NY)
        15021: "Minority Whip",    # Durbin (D-IL)
    },
}
LEADERSHIP = LEADERSHIP_BY_CONGRESS.get(CONGRESS, {})

members_all = {}
delegates = []
for ch in ("H", "S"):
    for m in read_csv(f"{ch}{CONGRESS}_members.csv", "members"):
        # Voteview carries the president's announced positions as ordinary
        # cast_code rows under chamber "President". They are not votes: drop the
        # row so they reach neither the party cohesion tally nor the index.
        if m["chamber"] not in KNOWN_CHAMBERS:
            note_drift(("chamber", m["chamber"]),
                       f"members: unrecognised chamber {m['chamber']!r} "
                       f"(e.g. {m['bioname']}) — skipped")
        m["party_code"] = party_code(m["party_code"])
        if m["party_code"] not in KNOWN_PARTY_CODES:
            note_drift(("party_code", m["party_code"]),
                       f"members: unrecognised party_code {m['party_code']!r} "
                       f"(e.g. {m['bioname']}) — member left unscored")
        if m["chamber"] not in ("House", "Senate"):
            continue
        if m["state_abbrev"] in DELEGATE_STATES:
            delegates.append(m["bioname"])
            continue
        icpsr = as_int(m["icpsr"], "members.icpsr", m["bioname"])
        if icpsr is None:
            continue
        m["caucus"] = INDEPENDENT_CAUCUS.get(icpsr, CAUCUS.get(m["party_code"])) or "O"
        m["display_party"] = DISPLAY_PARTY.get(m["party_code"], "O")
        members_all[icpsr] = m

# ── Votes ──────────────────────────────────────────────────────────────────────
# cast_code: 0=not a member, 1-3=Yea, 4-6=Nay, 7-8=Present, 9=Not Voting.
# Normalize the Yea/Nay families to 1/6 so comparisons are one equality test.
def normalize(code):
    if 1 <= code <= 3: return 1
    if 4 <= code <= 6: return 6
    return code

# ponytail: whole file in memory — 119th is ~370k rows / ~25MB. Stream if a
# future congress makes that hurt.
votes = []                     # (chamber, rollnumber, icpsr, cast) — decisive only
rolls_seen = defaultdict(set)  # chamber -> every rollnumber it held
# Keyed by (icpsr, chamber), not icpsr: rollnumbers restart per chamber, so a
# member who serves in both during one Congress (a House member appointed to a
# Senate vacancy) would otherwise get a span mixing the two numbering schemes and
# a cast_count spanning both — making missed = eligible - cast_count negative.
span = {}                      # (icpsr, chamber) -> [first roll, last roll]
cast_count = Counter()         # (icpsr, chamber) -> decisive votes actually cast

for ch in ("H", "S"):
    for v in read_csv(f"{ch}{CONGRESS}_votes.csv", "votes"):
        chamber, roll = v["chamber"], as_int(v["rollnumber"], "votes.rollnumber",
                                             f"{v['chamber']} {v['rollnumber']!r}")
        if roll is None:
            continue
        if chamber not in KNOWN_CHAMBERS:
            # Not fatal and not skippable: dropping the rows would empty the index.
            # The damage is the join against rollcalls.csv, which is keyed by that
            # file's chamber value — dissents come out with no date, bill number,
            # question or result, and nothing else goes visibly wrong.
            note_drift(("votes chamber", chamber),
                       f"votes: unrecognised chamber {chamber!r} "
                       f"(e.g. rollcall {roll}) — dissents lose their bill context")
        rolls_seen[chamber].add(roll)
        raw = as_int(v["cast_code"], "votes.cast_code", f"{chamber} rollcall {roll}")
        if raw is None:
            continue
        if raw not in KNOWN_CAST_CODES:
            # normalize() passes an unknown code straight through, where it lands
            # in the "missed" bucket. Silent miscounting is the failure to catch.
            note_drift(("cast_code", raw),
                       f"votes: unrecognised cast_code {raw} "
                       f"(e.g. {chamber} rollcall {roll}) — counted as a missed vote")
        code = normalize(raw)
        if code == 0:
            continue
        icpsr = as_int(v["icpsr"], "votes.icpsr", f"{chamber} rollcall {roll}")
        if icpsr is None:
            continue
        key = (icpsr, chamber)
        if key in span:
            s = span[key]
            s[0], s[1] = min(s[0], roll), max(s[1], roll)
        else:
            span[key] = [roll, roll]
        if code in (1, 6):
            cast_count[key] += 1
            votes.append((chamber, roll, icpsr, code))

# Attendance denominator: every rollcall the chamber held between a member's
# first and last appearance. Voteview drops the row entirely when a member
# doesn't vote rather than coding it 9 — the Speaker is absent from ~23% of
# House rollcalls this way — so counting rows would hand him perfect attendance.
# Bounding by first/last keeps mid-congress arrivals and departures from being
# charged for votes held outside their service.
# ponytail: a member absent for their own first or last rollcalls has that
# stretch fall outside the span, undercounting their misses by those few votes.
eligible = Counter()  # icpsr -> rollcalls held while they served
missed = Counter()    # icpsr -> those with no Yea/Nay recorded
for (icpsr, chamber), (first, last) in span.items():
    # Summed across chambers, so a member who switched mid-Congress is measured
    # against each chamber's own rollcalls over the stretch they served in it.
    held = sum(1 for r in rolls_seen[chamber] if first <= r <= last)
    eligible[icpsr] += held
    missed[icpsr] += held - cast_count[(icpsr, chamber)]

# ── Rollcall context ───────────────────────────────────────────────────────────
# Confirmation votes are scored apart from legislation: whether one counts as breaking
# ranks depends on who holds the White House more than on the senator. A nomination is
# a PN bill_number, or the resolution that takes a batch of them up en bloc.
EN_BLOC_NOMINATIONS = ("An executive resolution authorizing the en bloc consideration "
                       "in Executive Session")
nominations = set()   # (chamber, rollnumber)
rollcalls = {}
for ch in ("H", "S"):
    for r in read_csv(f"{ch}{CONGRESS}_rollcalls.csv", "rollcalls"):
        if None in r.values():   # a short row: DictReader fills the missing cells with None
            note_drift("rollcalls row", f"rollcalls: truncated row ({ch} {r['rollnumber']!r})")
            r = {k: v or "" for k, v in r.items()}
        roll = as_int(r["rollnumber"], "rollcalls.rollnumber",
                      f"{r['chamber']} {r['rollnumber']!r}")
        if roll is None:
            continue
        if r["chamber"] not in KNOWN_CHAMBERS:
            # members and votes both report an unrecognised chamber; this is the
            # third source of that same string. If only this file renames it,
            # dissents silently lose their date/bill/question/result — the build
            # still exits 0 with no drift warning unless this is reported too.
            note_drift(("rollcalls chamber", r["chamber"]),
                       f"rollcalls: unrecognised chamber {r['chamber']!r} "
                       f"(e.g. rollcall {roll}) — dissents lose their bill context")
        if r["bill_number"].startswith("PN") or r["vote_desc"].startswith(EN_BLOC_NOMINATIONS):
            nominations.add((r["chamber"], roll))
        elif r["vote_question"] == "On the Nomination":
            note_drift("nomination",
                       f"rollcalls: {r['chamber']} {roll} is a nomination vote whose bill_number "
                       f"{r['bill_number']!r} is not PN — nominations may be leaking into the score")
        rollcalls[(r["chamber"], roll)] = {
            "date": r["date"],
            "bill_number": r["bill_number"],
            "vote_question": r["vote_question"],
            "vote_desc": r["vote_desc"][:240],
            "vote_result": r["vote_result"],
        }

# ── Party switchers ────────────────────────────────────────────────────────────
# Voteview gives a member who changes party a second row, under a new ICPSR, with the
# same bioguide_id. Staying in the same caucus makes it one record, since the colleagues
# they are compared with haven't changed. Changing caucus keeps two, each measured
# against the colleagues of the time.
def vote_days(icpsr):
    """Dates this ICPSR cast a vote, oldest first; unreadable ones are skipped."""
    days = []
    for chamber, roll, who, _ in votes:
        if who == icpsr:
            with suppress(KeyError, ValueError):
                days.append(date.fromisoformat(rollcalls[(chamber, roll)]["date"]))
    return sorted(days)

stints = defaultdict(list)   # bioguide_id -> ICPSRs
for icpsr, m in members_all.items():
    if m["bioguide_id"]:
        stints[m["bioguide_id"]].append(icpsr)

for ids in (i for i in stints.values() if len(i) > 1):
    days = {i: vote_days(i) for i in ids}
    ids.sort(key=lambda i: days[i][0] if days[i] else date.max)   # no votes yet: newest
    current = ids[0]
    for later in ids[1:]:
        old, new = members_all[current], members_all[later]
        last = f"{days[current][-1]:%b %Y}" if days[current] else ""
        until = f" until {last}" if last else ""
        if old["caucus"] == new["caucus"] and new["caucus"] in ("D", "R"):
            # Merged under the first ICPSR, so links to the member keep working.
            votes = [(ch, roll, current if who == later else who, code)
                     for ch, roll, who, code in votes]
            eligible[current] += eligible.pop(later, 0)
            missed[current] += missed.pop(later, 0)
            old["party_note"] = f"Was {old['display_party']}{until}"
            old["display_party"], old["chamber"] = new["display_party"], new["chamber"]
            days[current] += days[later]
            del members_all[later]
        else:
            then = f"then {new['display_party']}"
            old["party_note"] = f"Until {last} · {then}" if last else f"Earlier · {then}"
            new["party_note"] = f"Was {old['display_party']}{until}"
            current = later

# Each member's latest Yea or Nay, taken after the merge above so a switcher has one.
# The page uses it to keep members who have left off the caucus cards.
last_vote = {}
for chamber, roll, who, _ in votes:
    held = rollcalls.get((chamber, roll), {}).get("date") or ""
    if held > last_vote.get(who, ""):
        last_vote[who] = held

# ── Speaker, derived from the floor ────────────────────────────────────────────
# The Speaker is the one leadership post decided by a recorded vote, so Voteview
# already has it: vote_question "Election of the Speaker", winner in vote_result
# as "Surname (ST)". Taking the latest such vote also makes a mid-Congress change
# — 2023's McCarthy to Johnson — resolve itself with no edit.
#
# Floor leaders and whips are not derivable at any price: both parties choose
# them in closed conference and caucus meetings that never reach a rollcall.
# There is exactly one "Election of the Speaker" question in the 119th and no
# Senate equivalent, so those eight stay in LEADERSHIP_BY_CONGRESS by hand.
SPEAKER_QUESTION = "Election of the Speaker"
elections = sorted((r["date"], r["vote_result"]) for r in rollcalls.values()
                   if r["vote_question"] == SPEAKER_QUESTION)
if elections:
    won = elections[-1][1]                       # most recent election wins
    surname, _, state = won.partition(" (")
    hits = [i for i, m in members_all.items()
            if m["chamber"] == "House" and m["state_abbrev"] == state.rstrip(")")
            and m["bioname"].split(",")[0].strip().casefold() == surname.strip().casefold()]
    if len(hits) == 1:
        LEADERSHIP = {**LEADERSHIP, hits[0]: "Speaker"}
        print(f"  Speaker (from rollcall): {members_all[hits[0]]['bioname']}")
    else:
        note_drift("speaker", f"could not match Speaker {won!r} to exactly one member "
                   f"({len(hits)} matched) — Speaker not flagged")
else:
    note_drift("speaker", f"no {SPEAKER_QUESTION!r} rollcall found — Speaker not flagged")

# ── Party majority position + cohesion weight per rollcall ─────────────────────
# tally[(chamber, rollnumber)][party] = Counter of normalized cast codes
tally = defaultdict(lambda: {"D": Counter(), "R": Counter()})
for chamber, roll, icpsr, code in votes:
    m = members_all.get(icpsr)
    if m and m["caucus"] in ("D", "R"):
        tally[(chamber, roll)][m["caucus"]][code] += 1

# rollcall -> {"D_pos","R_pos","D_weight","R_weight","vote_type"}
# These whole-caucus figures classify the rollcall; each member is then judged against
# their colleagues alone (colleague_weight below).
positions = {}
for key, parties in tally.items():
    # A Senate vote with neither a bill number nor a question (or no rollcall row at
    # all) may be a nomination we can't recognise: leave it out rather than score it.
    row = rollcalls.get(key, {})
    if key[0] == "Senate" and not (row.get("bill_number") or row.get("vote_question")):
        note_drift("unidentified rollcall", f"rollcalls: Senate {key[1]} has votes but no bill "
                                            "number or question — left out of every score")
        continue
    info = {}
    for p, counts in parties.items():
        if not counts:
            break
        # tie-break to Yea so the result is deterministic, not dict-order luck
        pos = max((1, 6), key=lambda c: (counts[c], c == 1))
        # cohesion: 0.0 at a 50/50 party split, 1.0 at unanimous
        info[f"{p}_pos"] = pos
        info[f"{p}_weight"] = (counts[pos] / sum(counts.values()) - 0.5) * 2
    if len(info) != 4:
        continue  # a party cast no decisive votes on this rollcall — unclassifiable
    # A tied caucus (weight 0.0) has no real majority, so it can never establish
    # bipartisan consensus — that would count every dissenter at full consensus
    # weight against a "majority" that doesn't exist. It still counts as partisan
    # (at its own zero weight), which is also what tests a clear-majority member
    # of the other caucus against.
    tied = info["D_weight"] == 0.0 or info["R_weight"] == 0.0
    info["vote_type"] = ("partisan" if tied or info["D_pos"] != info["R_pos"]
                         else "consensus")
    positions[key] = info

def colleague_weight(counts, code):
    """Cohesion of the rest of the caucus, leaving this member's own vote out.

    0.0 means there was no line to break: the caucus, or everyone else in it, split
    evenly. Dropping one vote can tie a majority but never reverse it, so the caucus
    position itself needs no recomputing."""
    yea, nay = counts[1] - (code == 1), counts[6] - (code == 6)
    if counts[1] == counts[6] or yea == nay:
        return 0.0
    return abs(yea - nay) / (yea + nay)

def is_reconsider_switch(role, rollcall, code, party_pos):
    """True when a leader's vote is a procedural switch, not a break with the party.

    When cloture fails, a Senate majority leader usually changes to Nay, because only
    a senator on the winning side may move to reconsider. Voteview records the Nay and
    not the motive, so this is a rule, not a finding about any one vote.

    role      LEADERSHIP.get(icpsr): "Majority Leader", "Minority Whip", ... or None
    rollcall  {"vote_question": "On Cloture on the Motion to Proceed",
               "vote_result": "Cloture on the Motion to Proceed Rejected", ...} or {}
    code      the member's vote, 1 = Yea, 6 = Nay
    party_pos the caucus majority's vote, same coding
    """
    return (role == "Majority Leader" and code == 6 and party_pos == 1
            and "Cloture" in rollcall.get("vote_question", "")
            and "Rejected" in rollcall.get("vote_result", ""))

# ── Score bands ────────────────────────────────────────────────────────────────
# The one place the bands are defined. It ships in data.json as "tiers", and the
# site builds its legend, filter options, histogram axis, ranges and badge colors
# from that — so a rename lands here and nowhere else. Colors are var(--s{id}) in
# the stylesheet, keyed by id for the same reason.
# "max" is exclusive: a score landing exactly on it takes the next tier up.
# Everything downstream keys on the id, not the name: history snapshots archive
# label_dist by tier, so a rename can never desync an old snapshot from a new one.
# The bottom band is wide on purpose. One vote moves a typical score by 0.1-0.25 points in
# the House and 0.3-0.9 in the Senate, so a narrower cut relabelled members on one roll call.
# History snapshots from before 2026-12-24 carry six label_dist entries, not five.
# Names all read the same direction — the scale disparages loyalty and credits
# deviation, so no rung may insult the dissenter ("Loose Cannon" did).
TIERS = [
    {"id": 0, "max": 1.5,  "name": "Mindless Drone"},
    {"id": 1, "max": 4.0,  "name": "Squeaky Wheel"},
    {"id": 2, "max": 8.0,  "name": "Free Agent"},
    {"id": 3, "max": 20.0, "name": "Heretic"},
    {"id": 4, "max": None, "name": "Lone Wolf"},
]

def independence_tier(score_pct):
    s = round(score_pct, 1)   # one decimal, as the page prints it: the label must agree with the number shown
    for t in TIERS:
        if t["max"] is None or s < t["max"]:
            return t["id"]

def pct(x):
    return round(x * 100, 2) if x is not None else None

# ── Score each member ──────────────────────────────────────────────────────────
by_member = defaultdict(list)
for chamber, roll, icpsr, code in votes:
    if (chamber, roll) in positions:
        by_member[icpsr].append((chamber, roll, code))

records = []
dissents_by_member = {}
for icpsr, cast in by_member.items():
    m = members_all.get(icpsr)
    if not m or m["caucus"] not in ("D", "R"):
        continue
    if len(cast) < MIN_VOTES:
        continue
    party = m["caucus"]
    other = "R" if party == "D" else "D"

    # Each keyed by kind: "partisan" (party-split legislation), "nomination"
    # (party-split confirmations) or "consensus" (bipartisan, either sort).
    n, broke = Counter(), Counter()          # unweighted
    total, against = Counter(), Counter()    # cohesion-weighted
    dissents = []

    for chamber, roll, code in cast:
        key = (chamber, roll)
        info = positions[key]
        if info["vote_type"] == "consensus":
            kind = "consensus"
        else:
            kind = "nomination" if key in nominations else "partisan"
        pos = info[f"{party}_pos"]
        if is_reconsider_switch(LEADERSHIP.get(icpsr), rollcalls.get(key, {}), code, pos):
            continue   # neither for nor against the line: out of the denominator too
        weight = colleague_weight(tally[key][party], code)
        defected = weight > 0 and code != pos
        if kind == "consensus":
            # A bipartisan vote only counts as much as its looser party was united.
            weight = min(weight, info[f"{other}_weight"])

        n[kind] += 1
        total[kind] += weight
        if defected:
            broke[kind] += 1
            against[kind] += weight
            dissents.append({
                **rollcalls.get((chamber, roll), {}),
                "chamber": chamber,
                "rollnumber": roll,
                "kind": kind,
                "member_vote": "Yea" if code == 1 else "Nay",
                "party_position": "Yea" if pos == 1 else "Nay",
                # Not rendered, deliberately kept: it is the per-vote audit trail for
                # the one number the whole method turns on, and the self-check reads it
                # to prove the formula. The 310KB it costs is spread across 543 files
                # fetched one at a time — 585 bytes per visitor, which buys a lot here.
                "weight": round(weight, 4),
            })

    party_unity = 1 - broke["partisan"] / n["partisan"] if n["partisan"] else None
    p_dev, c_dev, n_dev = (against[k] / total[k] if total[k] else None
                           for k in ("partisan", "consensus", "nomination"))

    # The headline score is cohesion-weighted partisan deviation on legislation, alone.
    # It used to be the mean of that and consensus deviation, but the two are different
    # behaviors on different scales: consensus deviation runs about twice as large
    # (119th medians 1.36% vs 0.67%), so the mean mostly tracked it and the
    # party-discipline signal, the actual subject of the site, contributed little.
    # Consensus deviation is published beside the score instead of blended into it.
    # No fallback to c_dev when a member has no partisan votes: scoring them on the
    # other scale is the same mix in miniature, and 30 consensus-only votes is a
    # reachable way to clear MIN_VOTES. They go out unscored; the site renders that.
    # Gate on partisan votes, the score's actual denominator, not on all classified votes.
    ind = p_dev if n["partisan"] >= MIN_VOTES else None

    dissents.sort(key=lambda d: d.get("date", ""), reverse=True)
    dissents_by_member[icpsr] = dissents

    records.append({
        "icpsr":               icpsr,
        "name":                m["bioname"],
        "party":               m["display_party"],
        "caucus":              party,
        "state":               m["state_abbrev"],
        "chamber":             m["chamber"],
        "leadership":          LEADERSHIP.get(icpsr),
        "party_note":          m.get("party_note"),
        "independence_score":  pct(ind),
        # The id only: "tiers" is three lines up in the same file, so the name is a
        # local join, and a stored copy of a derived value is the thing this index
        # deliberately does not publish.
        # From the published score, not the raw one: 0.4451 rounds to 0.4, but the page
        # rounds the stored 0.45 and prints 0.5.
        "independence_tier":   (independence_tier(pct(ind)) if ind is not None
                                and total["partisan"] >= MIN_LABEL_WEIGHT else None),
        # party_unity_pct is the one derived rate that stays: the page documents it
        # by name as the unweighted alternative to the score.
        "party_unity_pct":     pct(party_unity),
        "partisan_votes":      n["partisan"],
        "consensus_deviation_pct": pct(c_dev),
        "consensus_votes":     n["consensus"],
        "nomination_deviation_pct": pct(n_dev),
        "nomination_votes":    n["nomination"],
        "eligible_votes":      eligible[icpsr],
        "missed_votes":        missed[icpsr],
        "missed_pct":          pct(missed[icpsr] / eligible[icpsr]) if eligible[icpsr] else None,
        "dissent_count":       len(dissents),
        "last_vote":           last_vote.get(icpsr),
    })

members = sorted(records, key=lambda r: (r["chamber"], r["party"], r["name"]))

# ── Summary stats ──────────────────────────────────────────────────────────────
def group_stats(subset):
    # An empty group (no members at all) is distinct from a populated group where
    # nobody has a partisan denominator — the latter still has a member count and
    # attendance to report, and this is archived weekly into summary-only history,
    # so losing those here loses them for good.
    if not subset: return {}
    scores = [r["independence_score"] for r in subset if r["independence_score"] is not None]
    missed_pcts = [r["missed_pct"] for r in subset if r["missed_pct"] is not None]
    return {
        "count":      len(subset),
        "avg_independence": round(sum(scores) / len(scores), 2) if scores else None,
        "min_independence": round(min(scores), 2) if scores else None,
        "max_independence": round(max(scores), 2) if scores else None,
        "avg_missed_pct": round(sum(missed_pcts) / len(missed_pcts), 2) if missed_pcts else None,
        # A list indexed by tier id, not a dict keyed by name: this is archived
        # weekly and must survive a rename of the bands.
        "label_dist": [sum(1 for r in subset if r["independence_tier"] == t["id"])
                       for t in TIERS]
    }

summary = {
    "all":            group_stats(members),
    "house":          group_stats([r for r in members if r["chamber"] == "House"]),
    "senate":         group_stats([r for r in members if r["chamber"] == "Senate"]),
    "house_dem":      group_stats([r for r in members if r["chamber"] == "House"  and r["caucus"] == "D"]),
    "house_rep":      group_stats([r for r in members if r["chamber"] == "House"  and r["caucus"] == "R"]),
    "senate_dem":     group_stats([r for r in members if r["chamber"] == "Senate" and r["caucus"] == "D"]),
    "senate_rep":     group_stats([r for r in members if r["chamber"] == "Senate" and r["caucus"] == "R"]),
}

# ── Caucus drift ───────────────────────────────────────────────────────────────
# A trailing window, not the season-to-date average: a cumulative figure flattens as
# votes pile up, so it cannot show a change. Each point pools the caucus's party-split
# legislative votes, weighted as the score is, over the months before it.
TREND_WINDOW_DAYS = 180
TREND_MIN_ROLLCALLS = 30   # fewer than this in a window is a gap, not a point
TREND_SERIES = {("House", "D"): "house_dem", ("House", "R"): "house_rep",
                ("Senate", "D"): "senate_dem", ("Senate", "R"): "senate_rep"}

# series -> rollcall -> [date, weight, weight broken]. Keyed by the chamber the vote was
# cast in, so a member who moved mid-term counts where they sat at the time.
pooled = {name: {} for name in TREND_SERIES.values()}
for chamber, roll, icpsr, code in votes:
    key = (chamber, roll)
    info = positions.get(key)
    m = members_all.get(icpsr)
    if (not info or info["vote_type"] != "partisan" or key in nominations
            or not m or (chamber, m["caucus"]) not in TREND_SERIES or key not in rollcalls):
        continue
    if is_reconsider_switch(LEADERSHIP.get(icpsr), rollcalls[key], code, info[f"{m['caucus']}_pos"]):
        continue
    try:
        held = date.fromisoformat(rollcalls[key]["date"])
    except ValueError:
        held = None
    if not held or congress_on(held) != CONGRESS:   # one mistyped year would add centuries of points
        note_drift("rollcall date", f"rollcalls: {chamber} {roll} has a date outside this Congress "
                                    f"{rollcalls[key]['date']!r} — left out of the trend")
        continue
    weight = colleague_weight(tally[key][m["caucus"]], code)
    cell = pooled[TREND_SERIES[(chamber, m["caucus"])]].setdefault(key, [held, 0.0, 0.0])
    cell[1] += weight
    cell[2] += weight * (code != info[f"{m['caucus']}_pos"])

def window_rate(cells, day):
    window = [c for c in cells.values() if day - timedelta(days=TREND_WINDOW_DAYS) < c[0] <= day]
    total = sum(c[1] for c in window)
    if len(window) < TREND_MIN_ROLLCALLS or not total:
        return None
    return pct(sum(c[2] for c in window) / total)

# Weekly, counted back from the latest vote. A series whose latest window is too thin
# ends earlier.
vote_days = [c[0] for cells in pooled.values() for c in cells.values()]
trend_points = []
if vote_days:
    first, last = min(vote_days), max(vote_days)
    for weeks_back in range((last - first).days // 7, -1, -1):
        day = last - timedelta(weeks=weeks_back)
        trend_points.append({"date": day.isoformat(),
                             **{name: window_rate(cells, day) for name, cells in pooled.items()}})

# ── Write JSON ─────────────────────────────────────────────────────────────────
now = datetime.now(timezone.utc)
output = {
    "updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "congress":   CONGRESS,
    "tiers":      TIERS,
    "summary":    summary,
    "trend":      {"window_days": TREND_WINDOW_DAYS, "points": trend_points},
    "members":    members,
}

docs = Path(os.environ.get("VOTES_OUT_DIR", "docs"))
docs.mkdir(parents=True, exist_ok=True)
(docs / "data.json").write_text(json.dumps(output, indent=2))

# Per-member detail
member_dir = docs / "members"
member_dir.mkdir(parents=True, exist_ok=True)
for stale in member_dir.glob("*.json"):
    stale.unlink()  # a member can drop out (party switch, resignation)
for r in members:
    (member_dir / f"{r['icpsr']}.json").write_text(json.dumps({
        "icpsr": r["icpsr"], "name": r["name"], "party": r["party"],
        "state": r["state"], "chamber": r["chamber"], "leadership": r["leadership"],
        "party_note": r["party_note"],
        "dissents": dissents_by_member[r["icpsr"]][:MAX_DISSENTS],
        "missed": {"eligible": r["eligible_votes"], "missed": r["missed_votes"],
                   "pct": r["missed_pct"]},
    }))

# History snapshot — one per UTC day, overwritten on re-run.
# Summary only, to keep a weekly commit to ~60 lines instead of ~4500. Nothing on
# the page reads these: the drift chart is computed from dated rollcalls above.
# They stay as a weekly record of what the site said.
hist_dir = docs / "history"
hist_dir.mkdir(parents=True, exist_ok=True)
today = now.strftime("%Y-%m-%d")
# No updated_at in the snapshot: it would differ on every run and make a same-day
# re-run look like new history. "date" identifies it; data.json has the build time.
(hist_dir / f"{today}.json").write_text(json.dumps({
    "date": today,
    "congress": CONGRESS,
    "summary": summary,
}, indent=2))
# Each entry carries its congress so a trend view can select one without opening
# every snapshot — the 119th's archive must not bleed into the 120th's chart.
# Skip anything unreadable rather than letting one bad file kill every future
# build: this runs before the workflow commits, so an unguarded raise here would
# fail identically every week until someone hand-edited the archive.
# The date is also the only snapshot field the site renders as text, so it is
# checked, not trusted: docs/history/ is committed to the history branch, which makes
# a push there a write path into the published page. A name that is not exactly
# YYYY-MM-DD, or a file whose own "date" disagrees with its name, is left out.
SNAPSHOT_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

history_index = []
for p in sorted(hist_dir.glob("*.json")):
    if p.name == "index.json":
        continue
    try:
        entry = json.loads(p.read_text())
        if not isinstance(entry, dict):
            raise TypeError(f"snapshot is {type(entry).__name__}, not an object")
        if not SNAPSHOT_DATE.match(p.stem) or entry.get("date") != p.stem:
            print(f"! Skipping misnamed snapshot {p.name}")
            note_drift(("snapshot", p.name),
                       f"history/{p.name} is not a YYYY-MM-DD snapshot of its own date "
                       f"(carries {entry.get('date')!r}) — left out of index.json")
            continue
        history_index.append({"date": p.stem, "congress": entry["congress"]})
    except (json.JSONDecodeError, KeyError, OSError, TypeError) as e:
        print(f"! Skipping unreadable snapshot {p.name}: {type(e).__name__}")
        note_drift(("snapshot", p.name), f"history/{p.name} is unreadable "
                                         f"({type(e).__name__}) — left out of index.json")
(hist_dir / "index.json").write_text(json.dumps(history_index))

# A party code we don't map (Voteview's 328 for anyone who isn't Sanders or King)
# drops that member from the index entirely. Name them rather than quietly shrink.
unscored = sorted((i, m["bioname"]) for i, m in members_all.items()
                  if m["caucus"] not in ("D", "R"))
if unscored:
    print(f"! Unscored — no mapped caucus: {', '.join(n for _, n in unscored)}")
# Anyone new needs a person to decide which caucus, if any, they sit with — a log
# line nobody reads is how a member quietly vanishes from the index for a term.
# Already-reviewed cases stay off the report so the weekly run doesn't cry wolf.
newly_unscored = [f"{n} (ICPSR {i})" for i, n in unscored if i not in INDEPENDENT_CAUCUS]
if newly_unscored:
    note_drift("unscored", f"unscored — no mapped caucus, decide and add to "
               f"INDEPENDENT_CAUCUS as D, R or None: "
               f"{', '.join(newly_unscored)}")
if delegates:
    print(f"! Excluded — non-voting delegates: {', '.join(sorted(delegates))}")
if CONGRESS not in LEADERSHIP_BY_CONGRESS:
    print(f"! No leaders/whips table for Congress {CONGRESS} — Speaker still "
          f"derived from the floor vote. Add one to LEADERSHIP_BY_CONGRESS.")
    # Conference-elected posts need filling in once per Congress. Surfacing it as
    # an issue is what makes the January rollover a task, not a silent omission.
    note_drift("leadership", f"no leaders/whips table for Congress {CONGRESS} — the four floor "
               f"leaders and whips are unflagged (the Speaker is derived); add one "
               f"to LEADERSHIP_BY_CONGRESS in {Path(__file__).name}")

# The build still publishes on drift — the numbers are usually fine and stale is
# worse than slightly-off. CI turns a non-empty report into a GitHub issue.
if drift:
    msgs = list(drift.values())
    shown, rest = msgs[:MAX_DRIFT_LINES], len(msgs) - MAX_DRIFT_LINES
    lines = [f"- {d}" for d in shown]
    if rest > 0:
        lines.append(f"- ...and {rest} more kinds of drift (see the run log)")
    SCHEMA_REPORT.write_text("\n".join(lines) + "\n")
    print(f"! Upstream schema drift ({len(msgs)}) — wrote {SCHEMA_REPORT}")
    for d in msgs:
        print(f"    {d}")
elif SCHEMA_REPORT.exists():
    SCHEMA_REPORT.unlink()   # clean run — don't let a stale report reopen an issue

print(f"✓ Wrote {len(members)} members to {docs / 'data.json'}")
print(f"  Per-member files: {len(members)} · History snapshot: {today}")
print(f"  Updated: {output['updated_at']}")
