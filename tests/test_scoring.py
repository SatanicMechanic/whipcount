#!/usr/bin/env python3
"""
Self-check for analyze_votes.py. Builds a tiny synthetic Voteview dataset,
runs the real script against it offline, and asserts on the JSON it writes.

    python3 tests/test_scoring.py

Fixture: 7 Democrats (icpsr 1-5, 12, 13), 6 Republicans (icpsr 6-11), 40 House
rollcalls.
  rolls  1-20  partisan, D=Yea R=Nay. On roll 1 icpsr 9 breaks ranks (R 5-1).
  rolls 21-30  partisan, D=Nay (cast_code 4) vs R split 3-3 (tie -> Yea).
  rolls 31-40  consensus, everyone Yea. icpsr 4 dissents on roll 31,
               icpsr 5 on rolls 31-32. icpsr 11 is absent for rolls 38-40.
Three members have rows Voteview omits outright rather than coding 9, which is
how it records a member who simply didn't vote: icpsr 11 vanishes mid-tenure on
rolls 35-37 (the Speaker case — must count as missed), icpsr 12 arrives at roll
11 and icpsr 13 departs after roll 30 (neither may be charged for votes held
outside their service).
Some Yea/Nay votes use cast codes 2/4/5 so the normalization is exercised.
A president (icpsr 99912, chamber "President") casts Nay on rolls 1-20 the way
Voteview records announced positions; nothing about him may reach the output.
A non-voting delegate (icpsr 14, Guam, R) votes the Republican line on all 40
rollcalls — more than MIN_VOTES, and enough to move the R cohesion weights on
rolls 1 and 21 if he were ever counted. He must not be.
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMS = [1, 2, 3, 4, 5, 12, 13]
REPS = [6, 7, 8, 9, 10, 11]
PRESIDENT = 99912
DELEGATE = 14


def build_fixture(data_dir):
    with open(data_dir / "H119_members.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "icpsr", "district_code", "state_abbrev",
                    "party_code", "bioname", "bioguide_id"])
        # Distinct surnames: the Speaker is matched from the election rollcall by
        # "Surname (ST)", so a fixture where everyone shares one would only ever
        # exercise the ambiguity guard.
        for i in DEMS + REPS:
            w.writerow([119, "House", i, i, "CA", 100 if i in DEMS else 200, f"MEMBER{i}, No{i}", f"B{i}"])
        w.writerow([119, "President", PRESIDENT, 0, "USA", 200, "PRESIDENT, Fake", "B0"])
        w.writerow([119, "House", DELEGATE, 0, "GU", 200, "DELEGATE, Fake", "B1000"])

    with open(data_dir / "H119_rollcalls.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "date", "bill_number",
                    "vote_result", "vote_desc", "vote_question"])
        for n in range(1, 41):
            # Rolls 1 and 20 are Speaker elections — the later one must win, the
            # way 2023's McCarthy-to-Johnson change resolves without an edit.
            if n in (1, 20):
                w.writerow([119, "House", n, f"2025-{(n - 1) // 28 + 2:02d}-{(n - 1) % 28 + 1:02d}", "",
                            f"MEMBER{6 if n == 1 else 7} (CA)", "x" * 300,
                            "Election of the Speaker"])
            else:
                w.writerow([119, "House", n, f"2025-{(n - 1) // 28 + 2:02d}-{(n - 1) % 28 + 1:02d}", f"HR{n}", "Passed",
                            "x" * 300, "On Passage"])

    rows = []
    for n in range(1, 21):                       # unanimous-ish partisan
        for i in DEMS:
            rows.append((n, i, 2 if (n, i) == (3, 1) else 1))
        for i in REPS:
            yea = (n == 1 and i == 9)
            rows.append((n, i, 1 if yea else (5 if (n, i) == (4, 6) else 6)))
        rows.append((n, PRESIDENT, 6))       # announced position, not a vote
        rows.append((n, DELEGATE, 6))        # with the R line — never counted
    for n in range(21, 31):                      # 50/50 R split, D on the other side
        for i in DEMS:
            rows.append((n, i, 4))
        for i in REPS:
            rows.append((n, i, 1 if i in (6, 7, 8) else 6))
        rows.append((n, DELEGATE, 1))            # would break the 3-3 tie if counted
    for n in range(31, 41):                      # consensus
        for i in DEMS:
            dissent = (i == 4 and n == 31) or (i == 5 and n in (31, 32))
            rows.append((n, i, 6 if dissent else 1))
        for i in REPS:
            if i == 11 and n >= 38:
                rows.append((n, i, 7 if n == 38 else 9))   # present / not voting
            else:
                rows.append((n, i, 1))
        rows.append((n, DELEGATE, 1))

    # Rollcalls a member has no row for at all. Voteview drops the row rather
    # than coding it 9, so the attendance denominator can't be a row count.
    OMITTED = {11: range(35, 38), 12: range(1, 11), 13: range(31, 41)}
    rows = [(n, i, c) for n, i, c in rows if n not in OMITTED.get(i, ())]

    with open(data_dir / "H119_votes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "icpsr", "cast_code"])
        for n, i, code in rows:
            w.writerow([119, "House", n, i, code])

    # Empty Senate files — the script reads both chambers.
    with open(data_dir / "S119_members.csv", "w") as f:
        f.write("congress,chamber,icpsr,district_code,state_abbrev,party_code,bioname,bioguide_id\n")
    with open(data_dir / "S119_rollcalls.csv", "w") as f:
        f.write("congress,chamber,rollnumber,date,bill_number,vote_result,vote_desc,vote_question\n")
    with open(data_dir / "S119_votes.csv", "w") as f:
        f.write("congress,chamber,rollnumber,icpsr,cast_code\n")


def check_congress_rollover(data_dir, out_dir):
    """The Congress is derived from the date, so the weekly job rolls itself over.

    analyze_votes.py is a top-to-bottom script — importing it runs the whole
    pipeline — so point it at the fixture and a scratch output dir first.
    Otherwise the import rewrites the real docs/ and drops a history snapshot
    into the repo.
    """
    os.environ.update(VOTES_OFFLINE="1", VOTES_CONGRESS="119",
                      VOTES_DATA_DIR=str(data_dir), VOTES_OUT_DIR=str(out_dir),
                      VOTES_SCHEMA_REPORT=str(out_dir / "schema-drift.txt"))
    sys.dont_write_bytecode = True   # don't leave a __pycache__ entry behind
    sys.path.insert(0, str(ROOT))
    from importlib import import_module
    congress_on = import_module("analyze_votes").congress_on

    cases = [
        (date(2025, 1, 2), 118),   # 119th has not convened yet
        (date(2025, 1, 3), 119),   # convenes January 3
        (date(2026, 12, 31), 119),
        (date(2027, 1, 2), 119),   # still the outgoing Congress
        (date(2027, 1, 3), 120),   # the 120th
        (date(2028, 12, 31), 120),
        (date(2029, 1, 3), 121),
    ]
    for day, want in cases:
        assert congress_on(day) == want, f"{day}: got {congress_on(day)}, want {want}"


def check_tier_boundaries():
    """Tier boundaries are exclusive-below: a score landing exactly on a threshold
    takes the higher tier. Checked on the function rather than through a fixture
    tuned to hit each cut point — the boundary is a property of the function.
    Call after check_congress_rollover, which is what imports the module."""
    from importlib import import_module
    tier = import_module("analyze_votes").independence_tier
    # The page prints one decimal, so 1.46 reads "1.5%" and must not carry the "< 1.5" label.
    for score, want in ((0.0, 0), (0.5, 0), (1.44, 0), (1.46, 1), (1.5, 1), (4.0, 2),
                        (8.0, 3), (19.94, 3), (20.0, 4), (100.0, 4)):
        assert tier(score) == want, f"{score}: got {tier(score)}, want {want}"


def check_reconsider_rule():
    """Only the majority leader's Nay on a failed cloture the party backed is left out.
    Call after check_congress_rollover, which is what imports the module."""
    from importlib import import_module
    rule = import_module("analyze_votes").is_reconsider_switch
    failed = {"vote_question": "On Cloture on the Motion to Proceed",
              "vote_result": "Cloture on the Motion to Proceed Rejected"}
    passed = {**failed, "vote_result": "Cloture on the Motion to Proceed Agreed to"}
    amendment = {"vote_question": "On the Amendment", "vote_result": "Amendment Rejected"}
    assert rule("Majority Leader", failed, 6, 1)
    for args in ((None, failed, 6, 1), ("Majority Whip", failed, 6, 1),
                 ("Minority Leader", failed, 6, 1), ("Majority Leader", passed, 6, 1),
                 ("Majority Leader", amendment, 6, 1), ("Majority Leader", failed, 1, 6),
                 ("Majority Leader", failed, 6, 6), ("Majority Leader", {}, 6, 1)):
        assert not rule(*args), args


def check_leader_switch(tmp):
    """The rule reaches the score, the dissent list and the trend."""
    d = tmp / "leader"
    build_senate_fixture(d)
    LEADER = "29754"   # the 119th's Senate majority leader, standing in for member 701
    for name in ("S119_members.csv", "S119_votes.csv"):
        path = d / name
        path.write_text(path.read_text().replace(",701,", f",{LEADER},"))
    path = d / "S119_rollcalls.csv"
    lines = path.read_text().splitlines()
    for n in range(1, 11):   # ten of the March breaks become failed cloture votes
        lines[n] = lines[n].replace(",Passed,", ",Cloture Motion Rejected,").replace(
            "On Passage", "On the Cloture Motion")
    path.write_text("\n".join(lines) + "\n")
    code, report = run_script(d, tmp / "olead", tmp / "rlead.txt")
    assert code == 0, report
    data = json.loads((tmp / "olead" / "data.json").read_text())
    leader = {m["icpsr"]: m for m in data["members"]}[int(LEADER)]
    assert leader["leadership"] == "Majority Leader" and leader["partisan_votes"] == 50, leader
    dissents = json.loads((tmp / "olead" / "members" / f"{LEADER}.json").read_text())["dissents"]
    assert sorted(x["rollnumber"] for x in dissents if x["kind"] == "partisan") == list(range(11, 31))
    # March without the leader's ten: 20 broken of 80 weighted, not 30 of 90.
    vals = [p["senate_dem"] for p in data["trend"]["points"]]
    assert 25.0 in vals and 33.33 not in vals, vals


def run_script(data_dir, out_dir, report):
    """Run analyze_votes.py offline; return (exit code, report text)."""
    env = {**os.environ, "VOTES_DATA_DIR": str(data_dir), "VOTES_OUT_DIR": str(out_dir),
           "VOTES_OFFLINE": "1", "VOTES_CONGRESS": "119",
           "VOTES_SCHEMA_REPORT": str(report)}
    p = subprocess.run([sys.executable, "analyze_votes.py"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    return p.returncode, (report.read_text() if report.exists() else "")


def check_schema_drift(tmp):
    """Voteview can change its files. Neither failure mode may be silent."""
    def fixture(mutate):
        d = tmp / f"drift{next(check_schema_drift.n)}"
        d.mkdir()
        build_fixture(d)
        mutate(d)
        return d

    def rewrite(path, fn):
        lines = path.read_text().splitlines()
        path.write_text("\n".join(fn(lines)) + "\n")

    # A renamed or dropped column is unrecoverable — stop, don't publish garbage.
    def rename_column(d):
        rewrite(d / "H119_votes.csv",
                lambda ls: [ls[0].replace("cast_code", "vote_cast")] + ls[1:])
    code, report = run_script(fixture(rename_column), tmp / "o1", tmp / "r1.txt")
    assert code != 0, "a renamed column must fail the build"
    assert "cast_code" in report and "renamed" in report, report

    # An unknown cast_code still publishes — normalize() drops it into "missed",
    # which is wrong but not catastrophic. It must not be silent.
    def odd_cast_code(d):
        rewrite(d / "H119_votes.csv",
                lambda ls: ls[:1] + [ls[1].rsplit(",", 1)[0] + ",11"] + ls[2:])
    code, report = run_script(fixture(odd_cast_code), tmp / "o2", tmp / "r2.txt")
    assert code == 0, "an unknown cast_code should still publish"
    assert "cast_code 11" in report, report

    # Same for a chamber or party_code Voteview has not used before.
    def odd_member(d):
        def fn(ls):
            f = ls[1].split(",")
            f[1], f[5] = "Territory", "999"     # chamber, party_code
            return ls[:1] + [",".join(f)] + ls[2:]
        rewrite(d / "H119_members.csv", fn)
    code, report = run_script(fixture(odd_member), tmp / "o3", tmp / "r3.txt")
    assert code == 0, "an unknown chamber should still publish"
    assert "chamber 'Territory'" in report and "party_code '999'" in report, report

    # A chamber Voteview renames on the votes side keeps rolls_seen and span
    # mutually consistent, so attendance survives — but it stops matching the
    # rollcalls file and every dissent silently loses its bill context.
    def odd_vote_chamber(d):
        rewrite(d / "H119_votes.csv",
                lambda ls: [ls[0]] + [l.replace(",House,", ",US House,") for l in ls[1:]])
    code, report = run_script(fixture(odd_vote_chamber), tmp / "o4", tmp / "r4.txt")
    assert code == 0, "an unknown chamber in votes.csv should still publish"
    assert "chamber 'US House'" in report, report

    # A numeric column that stops being numeric must file a report and keep
    # publishing. An uncaught ValueError writes no schema-drift.txt at all, so CI
    # files no issue and skips the publish — the site freezes with no signal.
    def non_numeric(csv_name, col, value):
        def fn(ls):
            f = ls[1].split(",")
            f[col] = value
            return ls[:1] + [",".join(f)] + ls[2:]
        return lambda d: rewrite(d / csv_name, fn)

    for csv_name, col, value, want in (
            ("H119_votes.csv",   2, "N/A",      "votes.rollnumber"),
            ("H119_votes.csv",   3, "?",        "votes.icpsr"),
            ("H119_votes.csv",   4, "yes",      "votes.cast_code"),
            ("H119_members.csv", 2, "x",        "members.icpsr")):
        n = next(check_schema_drift.n)
        code, report = run_script(fixture(non_numeric(csv_name, col, value)),
                                  tmp / f"on{n}", tmp / f"rn{n}.txt")
        assert code == 0, f"{want}: a non-numeric value should still publish"
        assert want in report and repr(value) in report, report

    # A Speaker we can't match to exactly one member must be reported, not
    # guessed at and not fatal — the rest of the index is still correct.
    def unmatchable_speaker(d):
        rewrite(d / "H119_rollcalls.csv",
                lambda ls: [ls[0]] + [l.replace("MEMBER7 (CA)", "NOBODY (ZZ)") for l in ls[1:]])
    code, report = run_script(fixture(unmatchable_speaker), tmp / "o5", tmp / "r5.txt")
    assert code == 0, "an unmatchable Speaker should still publish"
    assert "Speaker" in report and "NOBODY (ZZ)" in report, report

    # A snapshot whose name isn't a date, or whose "date" disagrees with its
    # name, is the shape a malicious pull request would take — docs/history/ is
    # committed to main and the date is the one snapshot field the site renders.
    d = tmp / "misnamed"; d.mkdir(); build_fixture(d)
    out = tmp / "o7"; (out / "history").mkdir(parents=True)
    (out / "history" / "notadate.json").write_text('{"date": "notadate", "congress": 119}')
    (out / "history" / "2020-01-03.json").write_text(
        '{"date": "Jan 1 2026 (<img src=x onerror=alert(1)>)", "congress": 119}')
    code, report = run_script(d, out, tmp / "r7.txt")
    assert code == 0, "a misnamed snapshot must not stop the build"
    index = json.loads((out / "history" / "index.json").read_text())
    dates = [e["date"] for e in index]
    assert "notadate" not in dates and "2020-01-03" not in dates, index
    assert "notadate.json" in report and "2020-01-03.json" in report, report
    assert "onerror" in report, "the mismatched date belongs in the report"

    # One unreadable snapshot must not brick every future build. index.json is
    # rebuilt from the whole archive on each run, before the workflow commits, so
    # an unguarded raise here would fail identically every week.
    d = tmp / "corrupt"; d.mkdir(); build_fixture(d)
    out = tmp / "o6"; (out / "history").mkdir(parents=True)
    (out / "history" / "2020-01-01.json").write_text("{ not json")
    (out / "history" / "2020-01-02.json").write_text('{"date": "2020-01-02"}')   # no congress
    code, report = run_script(d, out, tmp / "r6.txt")
    assert code == 0, "a corrupt snapshot must not stop the build"
    index = json.loads((out / "history" / "index.json").read_text())
    assert all(e["congress"] == 119 for e in index), index
    assert len(index) == 1, f"only today's good snapshot belongs in the index: {index}"
    assert "2020-01-01.json" in report and "2020-01-02.json" in report, report

    # Drift is one line per distinct value, not per row: a whole cast_code family
    # changing would otherwise emit hundreds of thousands of lines.
    def many_bad_codes(d):
        def fn(ls):
            out = [ls[0]]
            for l in ls[1:]:
                f = l.split(",")
                f[4] = "11"          # same unknown code on every single row
                out.append(",".join(f))
            return out
        rewrite(d / "H119_votes.csv", fn)
    code, report = run_script(fixture(many_bad_codes), tmp / "o7", tmp / "r7.txt")
    assert code == 0
    hits = [l for l in report.splitlines() if "cast_code 11" in l]
    assert len(hits) == 1, f"expected one line for the code, got {len(hits)}"

    # A clean run must clear a stale report, or CI reopens an issue forever.
    d = tmp / "clean"; d.mkdir(); build_fixture(d)
    stale = tmp / "r4.txt"
    stale.write_text("left over from last week\n")
    code, report = run_script(d, tmp / "o4", stale)
    assert code == 0 and report == "", f"stale report not cleared: {report!r}"


check_schema_drift.n = iter(range(100))


SWITCHER = 60


def check_chamber_switcher(tmp):
    """A member serving in both chambers in one Congress.

    Rollnumbers restart per chamber, so a single span per member would mix the
    two numbering schemes while cast_count summed across both — driving
    missed = eligible - cast_count negative. Unreachable in the 119th (no icpsr
    votes in both chambers), so this fixture is the only thing that proves the
    per-(member, chamber) spans work at all.
    """
    d = tmp / "switch"; d.mkdir()
    build_fixture(d)                      # House: members 1-13, 40 rollcalls

    # Put the switcher in both chambers' member files, voting every rollcall.
    with open(d / "H119_members.csv", "a", newline="") as f:
        csv.writer(f).writerow([119, "House", SWITCHER, 1, "CA", 100, "SWITCHER, Pat", f"B{SWITCHER}"])
    with open(d / "H119_votes.csv", "a", newline="") as f:
        w = csv.writer(f)
        for n in range(1, 41):
            w.writerow([119, "House", n, SWITCHER, 1])

    # A real Senate: 2 D, 2 R over 40 partisan rollcalls, plus the switcher.
    with open(d / "S119_members.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "icpsr", "district_code", "state_abbrev",
                    "party_code", "bioname", "bioguide_id"])
        for i, party in ((51, 100), (52, 100), (53, 200), (54, 200)):
            w.writerow([119, "Senate", i, 0, "NY", party, f"SENATOR{i}, No{i}", f"B{i}"])
        w.writerow([119, "Senate", SWITCHER, 0, "CA", 100, "SWITCHER, Pat", f"B{SWITCHER}"])
    with open(d / "S119_rollcalls.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "date", "bill_number",
                    "vote_result", "vote_desc", "vote_question"])
        for n in range(1, 41):
            w.writerow([119, "Senate", n, f"2025-02-{n % 28 + 1:02d}", f"S{n}",
                        "Passed", "x" * 50, "On Passage"])
    with open(d / "S119_votes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "icpsr", "cast_code"])
        for n in range(1, 41):
            for i in (51, 52, SWITCHER):
                w.writerow([119, "Senate", n, i, 1])
            for i in (53, 54):
                w.writerow([119, "Senate", n, i, 6])

    code, _ = run_script(d, tmp / "osw", tmp / "rsw.txt")
    assert code == 0
    members = {m["icpsr"]: m for m in
               json.loads((tmp / "osw" / "data.json").read_text())["members"]}

    # The invariant that used to break: you cannot miss votes you never cast.
    for m in members.values():
        assert m["missed_votes"] >= 0, f"{m['name']}: missed {m['missed_votes']}"
        assert m["missed_votes"] <= m["eligible_votes"], m["name"]

    # 40 House + 40 Senate rollcalls, present for all of them. Keyed by icpsr
    # alone this read 40 eligible against 80 cast — missed of -40.
    sw = members[SWITCHER]
    assert sw["eligible_votes"] == 80, sw["eligible_votes"]
    assert sw["missed_votes"] == 0, sw["missed_votes"]
    assert sw["missed_pct"] == 0.0


def check_tied_caucus_consensus(tmp):
    """A caucus split exactly 50/50 has no majority — it must never make a roll
    "consensus" just because the tie-break happens to land on the same side as
    the other caucus's real majority. Otherwise every dissenter from the tied
    side is charged a full-weight consensus deviation against a majority that
    doesn't exist (Senate rollcall 498 of the 119th, real data).

    Isolated Senate-only fixture, empty House: 2 Democrats tied every roll (one
    Yea, one Nay -> tie-break picks Yea, weight 0.0), 2 Republicans unanimous
    Yea (weight 1.0). Old code: D_pos == R_pos == Yea -> "consensus", so the
    dissenting Democrat's Nay is a consensus deviation and neither Republican
    ever accrues a partisan vote, so senate_rep's group score is unscored (the
    C8 case). Fixed code: the tie keeps the roll "partisan" at D's own zero
    weight, so the dissenter's vote is a zero-weight partisan defection instead,
    and the Republicans — genuinely unanimous — now get a real 0% score.
    """
    d = tmp / "tied"; d.mkdir()
    with open(d / "H119_members.csv", "w") as f:
        f.write("congress,chamber,icpsr,district_code,state_abbrev,party_code,bioname,bioguide_id\n")
    with open(d / "H119_rollcalls.csv", "w") as f:
        f.write("congress,chamber,rollnumber,date,bill_number,vote_result,vote_desc,vote_question\n")
    with open(d / "H119_votes.csv", "w") as f:
        f.write("congress,chamber,rollnumber,icpsr,cast_code\n")

    D1, D2, R1, R2 = 501, 502, 503, 504
    with open(d / "S119_members.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "icpsr", "district_code", "state_abbrev",
                    "party_code", "bioname", "bioguide_id"])
        for i, party in ((D1, 100), (D2, 100), (R1, 200), (R2, 200)):
            w.writerow([119, "Senate", i, 0, "NY", party, f"SENATOR{i}, No{i}", f"B{i}"])
    with open(d / "S119_rollcalls.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "date", "bill_number",
                    "vote_result", "vote_desc", "vote_question"])
        for n in range(1, 31):
            w.writerow([119, "Senate", n, f"2025-03-{n % 28 + 1:02d}", f"S{n}",
                        "Passed", "x" * 50, "On Passage"])
    with open(d / "S119_votes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "icpsr", "cast_code"])
        for n in range(1, 31):
            w.writerow([119, "Senate", n, D1, 1])   # Yea
            w.writerow([119, "Senate", n, D2, 6])   # Nay — the tied dissenter
            w.writerow([119, "Senate", n, R1, 1])   # unanimous R, Yea
            w.writerow([119, "Senate", n, R2, 1])

    code, _ = run_script(d, tmp / "otied", tmp / "rtied.txt")
    assert code == 0

    out = json.loads((tmp / "otied" / "data.json").read_text())
    members = {m["icpsr"]: m for m in out["members"]}

    # An evenly split party has no line, so neither half broke it.
    for i in (D1, D2):
        dissents = json.loads((tmp / "otied" / "members" / f"{i}.json").read_text())["dissents"]
        assert dissents == [], dissents
        assert members[i]["consensus_votes"] == 0, "a tied roll was classified as consensus"

    # Republicans are genuinely unanimous every roll: with the tie correctly
    # kept partisan, they accrue real partisan votes and score 0% deviation —
    # not None, which is what they'd get if the roll had been misclassified
    # consensus (no partisan votes at all -> unscored -> {} group_stats).
    assert members[R1]["independence_score"] == 0.0, members[R1]["independence_score"]
    rep = out["summary"]["senate_rep"]
    assert rep["count"] == 2, rep
    assert rep["avg_independence"] == 0.0, rep

    # Both Democrats are permanently tied, so neither ever accrues a nonzero
    # partisan weight and both go out unscored — a populated group with no
    # score at all. group_stats used to return {} for that, dropping the member
    # count and attendance into a weekly history snapshot that keeps summaries
    # only, so they could never be recovered. Count and attendance survive; only
    # the score statistics are null.
    dem = out["summary"]["senate_dem"]
    assert dem["count"] == 2, dem
    assert dem["avg_independence"] is None, dem
    assert dem["avg_missed_pct"] == 0.0, dem


EN_BLOC = ("An executive resolution authorizing the en bloc consideration in Executive "
           "Session of certain nominations on the Executive Calendar")


def build_senate_fixture(data_dir, nom_prefix="PN"):
    """Five Democrats (701-705), five Republicans (706-710), D=Yea R=Nay throughout.
      rolls  1-30  March legislation: 701 breaks ranks.
      rolls 31-60  October legislation: everyone loyal.
      rolls 61-90  November nominations (the last one an en bloc resolution): 702 breaks ranks.
      roll  91     a nomination both parties back: 701 and 706 dissent.
    A sixth Republican, 711, arrives at roll 41: 20 votes on legislation, 31 on nominations.
    """
    data_dir.mkdir()
    for kind, header in (("members", "congress,chamber,icpsr,district_code,state_abbrev,party_code,bioname,bioguide_id"),
                         ("rollcalls", "congress,chamber,rollnumber,date,bill_number,vote_result,vote_desc,vote_question"),
                         ("votes", "congress,chamber,rollnumber,icpsr,cast_code")):
        (data_dir / f"H119_{kind}.csv").write_text(header + "\n")
    with open(data_dir / "S119_members.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "icpsr", "district_code", "state_abbrev",
                    "party_code", "bioname", "bioguide_id"])
        for i in range(701, 712):
            w.writerow([119, "Senate", i, 0, "NY", 100 if i <= 705 else 200, f"SENATOR{i}, No{i}", f"B{i}"])
    with open(data_dir / "S119_rollcalls.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "date", "bill_number",
                    "vote_result", "vote_desc", "vote_question"])
        for n in range(1, 92):
            month, day = (("03", n) if n <= 30 else ("10", n - 30) if n <= 60
                          else ("11", n - 60) if n <= 90 else ("12", 1))
            bill, desc, question = f"S{n}", "A bill", "On Passage"
            if 61 <= n < 90 or n == 91:
                bill, desc, question = f"{nom_prefix}{n}", "A nominee", "On the Nomination"
            elif n == 90:
                bill, desc, question = "SRES377", EN_BLOC, "On the Cloture Motion"
            w.writerow([119, "Senate", n, f"2025-{month}-{day:02d}", bill, "Passed", desc, question])
    with open(data_dir / "S119_votes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["congress", "chamber", "rollnumber", "icpsr", "cast_code"])
        for n in range(1, 92):
            for i in range(701, 712):
                if i == 711 and n <= 40:
                    continue
                yea = i <= 705 and not (i == 701 and n <= 30) and not (i == 702 and n > 60)
                if n == 91:
                    yea = i not in (701, 706)
                w.writerow([119, "Senate", n, i, 1 if yea else 6])


def check_nominations_and_trend(tmp):
    d = tmp / "senate"
    build_senate_fixture(d)
    code, report = run_script(d, tmp / "osen", tmp / "rsen.txt")
    assert code == 0 and "nomination" not in report, report
    data = json.loads((tmp / "osen" / "data.json").read_text())
    by = {m["icpsr"]: m for m in data["members"]}

    # Confirmation votes track who holds the White House, so they stay out of the score.
    assert by[702]["independence_score"] == 0.0, by[702]
    assert by[702]["partisan_votes"] == 60 and by[702]["nomination_votes"] == 31, by[702]
    # 30 breaks at full weight; siding with a 3-1 rest of the caucus on roll 91 adds 0.5.
    assert by[702]["nomination_deviation_pct"] == 98.36
    assert by[702]["party_unity_pct"] == 100.0
    kinds = [x["kind"] for x in json.loads((tmp / "osen" / "members" / "702.json").read_text())["dissents"]]
    assert kinds == ["nomination"] * 30, kinds
    # A nomination both parties back is still a nomination: 701's break on roll 91, against
    # four united colleagues, lands in the nomination figure and leaves the score at 50.
    assert by[701]["independence_score"] == 50.0 and by[701]["nomination_deviation_pct"] == 6.25
    crossed = [x for x in json.loads((tmp / "osen" / "members" / "701.json").read_text())["dissents"]
               if x["rollnumber"] == 91]
    assert [(x["kind"], x["weight"]) for x in crossed] == [("nomination", 1.0)], crossed
    assert by[702]["consensus_votes"] == 0, by[702]
    # Nomination votes don't count toward the 30 a score needs.
    assert (by[711]["partisan_votes"], by[711]["nomination_votes"], by[711]["independence_score"]) == (20, 31, None), by[711]

    # The drift series: each point is the caucus's weighted rate over the previous 180
    # days, and a window holding fewer than 30 rollcalls on legislation is a gap.
    assert data["trend"]["window_days"] == 180
    points = data["trend"]["points"]
    vals = [p["senate_dem"] for p in points]
    assert vals[0] is None
    # March: 701 weighs 1.0 (four colleagues united), the other four 0.5 each.
    assert 33.33 in vals and vals[-1] == 0.0, vals
    assert None in vals[vals.index(33.33):-1], "an empty window must be a gap"
    assert points[-1]["date"] == "2025-10-30", "nominations don't extend the legislative series"
    assert all(p["house_dem"] is None for p in points)

    # A changed bill_number format would silently put nominations back in the score.
    d = tmp / "senate_drift"
    build_senate_fixture(d, nom_prefix="NOM")
    code, report = run_script(d, tmp / "osend", tmp / "rsend.txt")
    assert code == 0 and "nomination" in report, report


def check_damaged_rollcalls(tmp):
    """A half-published rollcalls file must be reported, and never score a vote it can't identify."""
    d = tmp / "damaged"
    build_senate_fixture(d)
    path = d / "S119_rollcalls.csv"
    lines = path.read_text().splitlines()
    lines[1] = lines[1].replace("2025-03-01", "0202-03-01")   # roll 1: mistyped year
    lines[3] = "119,Senate,3"                                 # roll 3: truncated row
    del lines[2]                                              # roll 2: no row at all
    path.write_text("\n".join(lines) + "\n")
    code, report = run_script(d, tmp / "odam", tmp / "rdam.txt")
    assert code == 0, report
    for said in ("truncated row", "no bill number or question", "outside this Congress"):
        assert said in report, report
    data = json.loads((tmp / "odam" / "data.json").read_text())
    by = {m["icpsr"]: m for m in data["members"]}
    assert by[701]["partisan_votes"] == 58, by[701]
    # The bad date stays out of the trend, which leaves March with 27 rollcalls, under 30.
    points = data["trend"]["points"]
    assert points[0]["date"] >= "2025" and 33.33 not in [p["senate_dem"] for p in points], points[:3]


def write_senate(data_dir, members, rollcalls, votes):
    """A Senate-only Congress. members: (icpsr, party_code, bioguide_id);
    rollcalls: (rollnumber, date); votes: (rollnumber, icpsr, cast_code)."""
    data_dir.mkdir()
    columns = {
        "members": "congress,chamber,icpsr,district_code,state_abbrev,party_code,bioname,bioguide_id",
        "rollcalls": "congress,chamber,rollnumber,date,bill_number,vote_result,vote_desc,vote_question",
        "votes": "congress,chamber,rollnumber,icpsr,cast_code",
    }
    rows = {
        "members": [(119, "Senate", i, 0, "NY", p, f'"SENATOR{i}, No{i}"', b) for i, p, b in members],
        "rollcalls": [(119, "Senate", n, day, f"S{n}", "Passed", "A bill", "On Passage")
                      for n, day in rollcalls],
        "votes": [(119, "Senate", *v) for v in votes],
    }
    for kind, header in columns.items():
        (data_dir / f"H119_{kind}.csv").write_text(header + "\n")
        (data_dir / f"S119_{kind}.csv").write_text(
            "\n".join([header] + [",".join(map(str, r)) for r in rows[kind]]) + "\n")


def check_label_gate(tmp):
    """A score shows from 30 votes on legislation; a label needs 67 of cohesion weight."""
    d = tmp / "gate"
    dems, reps = range(701, 706), range(706, 711)
    served = {703: range(5, 72), 704: range(5, 71)}   # 67 and 66 votes, all unanimous
    votes = [(n, i, 6 if i in reps or (i == 701 and n <= 4) else 1)
             for n in range(1, 81) for i in (*dems, *reps) if n in served.get(i, range(1, 81))]
    write_senate(d, [(i, 100 if i in dems else 200, f"B{i}") for i in (*dems, *reps)],
                 [(n, "2025-03-01") for n in range(1, 81)], votes)
    code, report = run_script(d, tmp / "ogate", tmp / "rgate.txt")
    assert code == 0, report
    data = json.loads((tmp / "ogate" / "data.json").read_text())
    by = {m["icpsr"]: m for m in data["members"]}
    assert (by[701]["independence_score"], by[701]["independence_tier"]) == (5.0, 2), by[701]
    assert by[703]["independence_tier"] == 0, "exactly 67 is enough"
    assert (by[704]["independence_score"], by[704]["independence_tier"]) == (0.0, None), by[704]
    group = data["summary"]["senate_dem"]
    assert group["count"] == 5 and group["label_dist"] == [3, 0, 1, 0, 0], group


def check_switchers(tmp):
    """Voteview gives a switcher a second ICPSR. Same caucus: one record. Changed: two."""
    d = tmp / "switchers"
    # 92336 is in INDEPENDENT_CAUCUS as "R"; 90061 deliberately is not listed.
    stay, cross, unmapped = (22336, 92336), (21980, 91980), (61, 90061)
    members = [(i, 100, f"B{i}") for i in range(701, 706)] + [(i, 200, f"B{i}") for i in range(706, 711)]
    members += [(stay[0], 200, "STAY"), (stay[1], 328, "STAY"),
                (cross[0], 100, "CROSS"), (cross[1], 200, "CROSS"),
                (unmapped[0], 100, "GONE"), (unmapped[1], 328, "GONE")]
    rolls = [(n, "2025-03-01" if n <= 40 else "2025-06-01") for n in range(1, 81)]
    votes = [(n, i, 1 if i <= 705 else 6) for n in range(1, 81) for i in range(701, 711)]
    for n in range(1, 81):
        late = n > 40
        votes.append((n, stay[late], 1 if n in (1, 41) else 6))   # one dissent in each stint
        votes.append((n, cross[late], 6 if late else 1))          # loyal to both caucuses
        votes.append((n, unmapped[late], 1))
    write_senate(d, members, rolls, votes)
    code, report = run_script(d, tmp / "osw2", tmp / "rsw2.txt")
    assert code == 0, report
    data = json.loads((tmp / "osw2" / "data.json").read_text())
    by = {m["icpsr"]: m for m in data["members"]}

    one = by[stay[0]]
    assert stay[1] not in by and one["party"] == "I" and one["caucus"] == "R", one
    assert (one["partisan_votes"], one["dissent_count"], one["eligible_votes"],
            one["missed_votes"]) == (80, 2, 80, 0), one
    assert one["party_note"] == "Was R until Mar 2025", one
    assert one["last_vote"] == "2025-06-01", one["last_vote"]   # from the second ICPSR's votes
    # The member page reads the note from the per-member file, not from the list.
    page = json.loads((tmp / "osw2" / "members" / f"{stay[0]}.json").read_text())
    assert page["party_note"] == one["party_note"], page.keys()

    before, after = by[cross[0]], by[cross[1]]
    assert (before["caucus"], before["partisan_votes"], before["independence_score"]) == ("D", 40, 0.0)
    assert (after["caucus"], after["partisan_votes"], after["independence_score"]) == ("R", 40, 0.0)
    assert before["party_note"] == "Until Mar 2025 · then R", before
    assert after["party_note"] == "Was D until Mar 2025", after

    assert by[unmapped[0]]["party_note"] == "Until Mar 2025 · then I" and unmapped[1] not in by
    assert "ICPSR 90061" in report and "92336" not in report, report
    assert by[701]["party_note"] is None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data_dir, out_dir = tmp / "data", tmp / "out"
        data_dir.mkdir()
        build_fixture(data_dir)
        check_congress_rollover(data_dir, tmp / "import_out")
        check_tier_boundaries()
        check_reconsider_rule()
        check_schema_drift(tmp)
        check_chamber_switcher(tmp)
        check_tied_caucus_consensus(tmp)
        check_nominations_and_trend(tmp)
        check_damaged_rollcalls(tmp)
        check_label_gate(tmp)
        check_switchers(tmp)
        check_leader_switch(tmp)

        # VOTES_CONGRESS pins the fixture's Congress. Without it the script
        # derives one from today's date and this test would start looking for
        # H120_*.csv on 2027-01-03.
        env = {**os.environ, "VOTES_DATA_DIR": str(data_dir),
               "VOTES_OUT_DIR": str(out_dir), "VOTES_OFFLINE": "1",
               "VOTES_CONGRESS": "119",
               "VOTES_SCHEMA_REPORT": str(out_dir / "schema-drift.txt")}
        subprocess.run([sys.executable, "analyze_votes.py"], cwd=ROOT, env=env, check=True)

        data = json.loads((out_dir / "data.json").read_text())
        by_icpsr = {m["icpsr"]: m for m in data["members"]}

        assert len(by_icpsr) == 13, by_icpsr.keys()

        # ── the president is not a member of Congress ─────────────────────────
        assert PRESIDENT not in by_icpsr
        assert not (out_dir / "members" / f"{PRESIDENT}.json").exists()
        # ── nor is a non-voting delegate, despite a full 40-vote record ───────
        # The weight assertions below are the real check that he never reached
        # the R tally: roll 1 would read 6/7 and roll 21 would be 4-3, not 3-3.
        assert DELEGATE not in by_icpsr
        assert not (out_dir / "members" / f"{DELEGATE}.json").exists()
        # group_stats returns {} for an empty group — the fixture has no Senate
        assert data["summary"]["all"]["count"] == sum(
            data["summary"][g].get("count", 0) for g in ("house", "senate"))

        # ── cast-code normalization ───────────────────────────────────────────
        # Rolls 21-30 are only classifiable if cast_code 4 counts as Nay, and
        # rolls 3/4 only stay unanimous if 2 counts as Yea and 5 as Nay.
        assert by_icpsr[1]["partisan_votes"] == 30, by_icpsr[1]["partisan_votes"]
        assert by_icpsr[1]["consensus_votes"] == 10
        assert by_icpsr[1]["party_unity_pct"] == 100.0
        assert by_icpsr[6]["party_unity_pct"] == 100.0   # the cast_code 5 voter

        # ── weight formula ────────────────────────────────────────────────────
        # A member's party line is what everyone ELSE in the party did.
        d9 = json.loads((out_dir / "members" / "9.json").read_text())["dissents"]
        weights = {(d["rollnumber"], d["kind"]): d["weight"] for d in d9}
        # Roll 1: 9's five colleagues are unanimous. Counting 9's own vote gave 0.6667.
        assert weights == {(1, "partisan"): 1.0}, weights
        assert by_icpsr[9]["party_unity_pct"] == 96.67, by_icpsr[9]["party_unity_pct"]
        # Party-split denominator = roll 1 and the 19 unanimous rolls; rolls 21-30 weigh
        # nothing. The score's adds the ten bipartisan rolls: 1 of 30.
        assert by_icpsr[9]["partisan_deviation_pct"] == 5.0
        assert by_icpsr[9]["independence_score"] == 3.33
        # A 3-3 party has no line: nobody on either side broke it. Also the check that
        # the delegate stayed out, since their vote would make rolls 21-30 a 4-3.
        assert by_icpsr[10]["party_unity_pct"] == 100.0
        assert by_icpsr[10]["independence_score"] == 0.0
        # A bipartisan dissent weighs what the member's own colleagues held, like any
        # other: on roll 31, 4's five Democratic colleagues split 4-1 (0.6).
        d4 = json.loads((out_dir / "members" / "4.json").read_text())["dissents"]
        assert [d["kind"] for d in d4] == ["consensus"] and d4[0]["weight"] == 0.6, d4
        # The House confirms nobody.
        assert by_icpsr[1]["nomination_votes"] == 0
        assert by_icpsr[1]["nomination_deviation_pct"] is None

        # ── missed_pct ────────────────────────────────────────────────────────
        # Denominator is every rollcall the chamber held between a member's
        # first and last appearance, not the rows they happen to have.
        assert by_icpsr[11]["eligible_votes"] == 40
        assert by_icpsr[11]["missed_votes"] == 6      # one 7, two 9s, three no-rows
        assert by_icpsr[11]["missed_pct"] == 15.0
        assert by_icpsr[1]["missed_pct"] == 0.0
        assert json.loads((out_dir / "members" / "11.json").read_text())["missed"] == {
            "eligible": 40, "missed": 6, "pct": 15.0}
        # Arriving late / leaving early is not absenteeism.
        assert by_icpsr[12]["eligible_votes"] == 30 and by_icpsr[12]["missed_pct"] == 0.0
        assert by_icpsr[13]["eligible_votes"] == 30 and by_icpsr[13]["missed_pct"] == 0.0
        # 13 left before any bipartisan vote: the score is the party-split rate alone
        assert by_icpsr[13]["consensus_votes"] == 0
        assert by_icpsr[13]["consensus_deviation_pct"] is None
        assert by_icpsr[13]["independence_score"] == 0.0
        assert data["summary"]["all"]["avg_missed_pct"] == round(15.0 / 13, 2)

        # ── leadership flag ───────────────────────────────────────────────────
        # The Speaker is read off the floor vote, not a hand-kept table, so a
        # mid-Congress replacement needs no edit: roll 20 beats roll 1.
        assert by_icpsr[7]["leadership"] == "Speaker", by_icpsr[7]["leadership"]
        assert by_icpsr[6]["leadership"] is None, "the ousted Speaker must not keep the badge"
        assert json.loads(
            (out_dir / "members" / "7.json").read_text())["leadership"] == "Speaker"
        # No fixture icpsr is in LEADERSHIP_BY_CONGRESS, so the conference-elected
        # posts are all None — the flag never filters anyone out of the index.
        assert all("leadership" in m for m in data["members"])
        assert sum(m["leadership"] is not None for m in data["members"]) == 1

        # ── the score pools party-split and bipartisan votes ──────────────────
        # icpsr 4 and 5 never break on a party-split vote and dissent only when both
        # parties agree (4 on one roll, 5 on two). That is in the score, each vote once.
        assert by_icpsr[1]["independence_score"] == 0.0
        # 40 rollcalls is short of the label gate: every score stands, none is named.
        assert all(m["independence_tier"] is None for m in data["members"])
        # Bipartisan weight: 4 has 0.6 on rolls 31/32 and 1.0 on eight others (9.2);
        # 5 has 0.6, then 1.0 (9.6). Party-split weight is 30 for both.
        for i, cons_dev, score in ((4, 6.52, 1.53), (5, 16.67, 4.04)):   # 0.6/39.2, 1.6/39.6
            assert by_icpsr[i]["partisan_deviation_pct"] == 0.0
            assert by_icpsr[i]["consensus_deviation_pct"] == cons_dev
            assert by_icpsr[i]["independence_score"] == score, by_icpsr[i]
        # The drift chart pools the same votes: those 2.2 broken, of the caucus's 254.
        assert data["trend"]["points"][-1]["house_dem"] == 0.87, data["trend"]["points"][-1]

        # ── the tier table ships with the data ───────────────────────────────
        # The site builds its legend, filter, axis and colours from this; if it
        # stops being published every one of those silently empties.
        tiers = data["tiers"]
        assert [t["id"] for t in tiers] == list(range(len(tiers)))
        assert tiers[-1]["max"] is None, "the top band must be open-ended"
        assert all(t["max"] is not None for t in tiers[:-1])
        assert [t["max"] for t in tiers[:-1]] == sorted(t["max"] for t in tiers[:-1])
        # label_dist is a list indexed by tier id, so an archived snapshot keeps
        # its meaning through a rename of the bands
        dist = data["summary"]["all"]["label_dist"]
        assert isinstance(dist, list) and len(dist) == len(tiers)
        assert by_icpsr[12]["independence_score"] == 0.0  # 20 party-split + 10 bipartisan: exactly the 30 a score needs
        assert sum(dist) == 0   # check_label_gate covers the counting

        # ── bill context joined onto dissents ─────────────────────────────────
        assert d4[0]["bill_number"] == "HR31" and d4[0]["vote_result"] == "Passed"
        assert d4[0]["vote_question"] == "On Passage"
        assert len(d4[0]["vote_desc"]) == 240                # truncated
        assert d4[0]["member_vote"] == "Nay" and d4[0]["party_position"] == "Yea"
        # dissents sorted by date descending
        dates = [d["date"] for d in d9]
        assert dates == sorted(dates, reverse=True)

        # ── history snapshot ──────────────────────────────────────────────────
        index = json.loads((out_dir / "history" / "index.json").read_text())
        assert len(index) == 1
        assert index[0]["congress"] == 119   # lets a trend view pick one congress
        snap = json.loads((out_dir / "history" / f"{index[0]['date']}.json").read_text())
        assert snap["date"] == index[0]["date"] and snap["congress"] == 119
        # no build timestamp, so an unchanged re-run produces an identical file
        assert "updated_at" not in snap
        # summary only — the per-member series was dropped as noise
        assert set(snap) == {"date", "congress", "summary"}
        assert snap["summary"]["house_dem"]["count"] == 7

    print("all good")


if __name__ == "__main__":
    main()
