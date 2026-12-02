"""Print a live front card for one competition: the facts every session must refresh.

Usage:
  bash scripts/kpy scripts/front_card.py <slug> [--private] [--keep-lb DIR]

Pulls, fresh from Kaggle: medal eligibility, metric and its direction (inferred from the
leaderboard ordering, not from memory), deadlines, entry status, submission limits and
what is left today, medal cutoff ranks AND the scores at those ranks, plateau size at
each cutoff (many teams tied = shared public solution), your rank/score/gap, and your
submission history summary. Nothing here is remembered; every value is read now.
"""
from __future__ import annotations

import argparse
import csv
import io
import os

import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_common import (  # noqa: E402
    api,
    aware,
    days_between,
    die,
    find_competition,
    medal_ranks,
    now,
    username,
)


def read_leaderboard(client, slug: str, keep_dir: str | None):
    target = keep_dir or tempfile.mkdtemp(prefix="lb-")
    os.makedirs(target, exist_ok=True)
    client.competition_leaderboard_download(slug, target)
    rows = []
    for name in os.listdir(target):
        path = os.path.join(target, name)
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    if member.endswith(".csv"):
                        rows.extend(parse_csv(archive.read(member).decode("utf-8-sig")))
        elif name.endswith(".csv"):
            with open(path, encoding="utf-8-sig") as handle:
                rows.extend(parse_csv(handle.read()))
    return rows


def parse_csv(text: str):
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            score = float(row["Score"])
            rank = int(row["Rank"])
        except (KeyError, TypeError, ValueError):
            continue
        if rank < 1:  # rank 0 = unranked/removed teams; they sit unsorted in the file
            continue
        out.append(
            {
                "rank": rank,
                "team": row.get("TeamName", ""),
                "score": score,
                "raw": row["Score"],
                "members": [m.strip().lower() for m in (row.get("TeamMemberUserNames") or "").split(",") if m.strip()],
                "subs": int(row.get("SubmissionCount") or 0),
                "last": row.get("LastSubmissionDate", ""),
            }
        )
    out.sort(key=lambda r: r["rank"])
    return out


def decimals(rows) -> int:
    best = 0
    for row in rows[:200]:
        raw = row["raw"]
        if "." in raw and "e" not in raw.lower():
            best = max(best, len(raw.split(".", 1)[1]))
    return best


def plateau(rows, score: float, tol: float):
    tied = [r["rank"] for r in rows if abs(r["score"] - score) <= tol / 2]
    band = [r["rank"] for r in rows if abs(r["score"] - score) <= tol]
    return (len(tied), (min(tied), max(tied)) if tied else None, len(band))


def fmt(value):
    return "unknown" if value is None else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slug")
    parser.add_argument("--keep-lb", help="directory to keep the downloaded leaderboard CSV")
    args = parser.parse_args()

    client = api()
    t = now()
    comp = find_competition(client, args.slug)
    if comp is None:
        die(f"competition not found: {args.slug}")

    print(f"competition: {args.slug}")
    print(f"title: {comp.title}")
    print(f"category: {comp.category}")
    print(f"awards_points: {bool(comp.awards_points)}" + ("" if comp.awards_points else "   # NO MEDALS: practice/calibration only"))
    print(f"metric_name: {comp.evaluation_metric or 'unknown'}")
    print(f"deadline_utc: {aware(comp.deadline)}   # {days_between(comp.deadline, t)} days left")
    print(f"age_days: {days_between(t, comp.enabled_date)}")
    entry = aware(comp.new_entrant_deadline)
    entry_open = entry is None or entry > t
    print(f"entry_closes_utc: {fmt(entry)}" + ("" if entry_open else "   # CLOSED to new teams"))
    print(f"merger_deadline_utc: {fmt(aware(comp.merger_deadline))}")
    print(f"submissions_disabled: {bool(comp.submissions_disabled)}")
    print(f"notebook_only: {bool(comp.is_kernels_submissions_only)}")
    print(f"daily_limit: {comp.max_daily_submissions}")
    print(f"max_team_size: {comp.max_team_size}")
    try:
        limits = client.competition_get_submission_limits(args.slug)
        print(f"remaining_now: {limits.num_allowed_now}   # used today: {limits.num_today}, total so far: {limits.num_total}")
    except Exception as error:
        print(f"remaining_now: unknown   # {type(error).__name__}: not entered or limits unavailable")

    closed = aware(comp.deadline) is not None and aware(comp.deadline) < t
    if comp.user_rank:
        label = "FINAL private rank" if closed else "current rank"
        print(f"official_rank_api: {comp.user_rank} / {comp.team_count}   # {label}; the CSV below is the PUBLIC board")

    rows = read_leaderboard(client, args.slug, args.keep_lb)
    if not rows:
        print("leaderboard: empty or unavailable")
        return
    teams = len(rows)
    # Direction = sign of the majority of rank-adjacent score steps (robust to a few odd rows).
    steps = [b["score"] - a["score"] for a, b in zip(rows, rows[1:]) if b["score"] != a["score"]]
    down = sum(1 for s in steps if s < 0)
    higher_better = None if not steps or down * 2 == len(steps) else down * 2 > len(steps)
    direction = {True: "higher is better", False: "lower is better", None: "unknown"}[higher_better]
    tol = 10 ** (-decimals(rows)) if decimals(rows) else 1.0
    print(f"metric_direction: {direction}   # inferred from leaderboard order; confirm on the evaluation page")
    print(f"teams_on_lb: {teams}   # team_count field: {comp.team_count}")
    print(f"leader: {rows[0]['raw']} ({rows[0]['team']})")

    cut = medal_ranks(teams)
    print("medal_cutoffs_public:   # worst rank that still earns the medal TODAY; the field grows until the deadline")
    for medal in ("gold", "silver", "bronze"):
        rank = cut[medal]
        if not rank or rank > teams:
            continue
        row = rows[rank - 1]
        n_tied, span, n_band = plateau(rows, row["score"], tol)
        note = ""
        if n_tied >= 10:
            note = f"   # PLATEAU: {n_tied} teams tied at this score (ranks {span[0]}-{span[1]}) = shared public solution"
        print(f"  {medal}: rank {rank}, score {row['raw']}, tied {n_tied}, within ±{tol:g}: {n_band}{note}")

    me = (username() or "").lower()
    if not me:
        try:
            subs = client.competition_submissions(args.slug) or []
            me = next((s.submitted_by_ref or s.submitted_by or "" for s in subs if s), "").lower()
        except Exception:
            me = ""
    mine = next((r for r in rows if me and me in r["members"]), None)
    if mine:
        print(f"your_public_rank: {mine['rank']} / {teams}  (top {100 * mine['rank'] / teams:.2f}%), score {mine['raw']}, submissions {mine['subs']}")
        if higher_better is not None:
            for medal in ("gold", "silver", "bronze"):
                rank = cut[medal]
                if rank and rank <= teams:
                    need = rows[rank - 1]["score"] - mine["score"]
                    need = need if higher_better else -need
                    status = "IN" if mine["rank"] <= rank else f"need {need:+.6g} (beyond a tie)"
                    print(f"  gap_to_{medal}: {status}")
    else:
        print("your_public_rank: not on the leaderboard" + (f" (looked for user '{me}')" if me else " (set KAGGLE_USERNAME)"))

    try:
        subs = [s for s in (client.competition_submissions(args.slug) or []) if s]
    except Exception:
        subs = []
    if subs:
        def num(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        scored = [s for s in subs if num(s.public_score) is not None]
        pending = [s for s in subs if str(s.status).upper().endswith(("PENDING", "RUNNING"))]
        errors = [s for s in subs if str(s.status).upper().endswith("ERROR")]
        print(f"your_submissions: {len(subs)} listed (latest page), {len(pending)} pending, {len(errors)} errors")
        if scored and higher_better is not None:
            best = (max if higher_better else min)(scored, key=lambda s: num(s.public_score))
            print(f"  best_public: {best.public_score} (private {best.private_score}) ref {best.ref} at {best.date}")
        latest = subs[0]
        print(f"  latest: ref {latest.ref} {latest.status} public {latest.public_score} at {latest.date}")
    print(f"fetched_at_utc: {t.isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
