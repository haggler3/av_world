"""Leftover branches of the daily job: which are already in main, and which still hold work?

    python scripts/daily_sweep.py             # read-only report
    python scripts/daily_sweep.py --delete    # delete only the branches marked IN_MAIN

Looks only at origin branches that match JOB. A branch is IN_MAIN when merging it into main would change no file, or when its
pull request was merged at exactly the branch's present commit. Everything else is HAS_WORK and is never deleted here. A
delete carries the commit that was checked, so a branch that moved in the meantime is left alone. Branches whose last
commit is younger than MIN_AGE_H are skipped (another run may be using them), except those named with --mine.
"""
import argparse
import json
import re
import subprocess
import time

JOB = re.compile(r"(claude/exciting-bohr-[a-z0-9]+|daily/\d{4}-\d{2}-\d{2}[a-z]?)")
MIN_AGE_H = 24.0


def git(*a, cwd=None, check=True):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r


def in_main(ref, main="origin/main", cwd=None):
    """True when merging ref into main leaves main's files as they are."""
    r = git("merge-tree", "--write-tree", main, ref, cwd=cwd, check=False)
    return r.returncode == 0 and r.stdout.split()[0] == git("rev-parse", main + "^{tree}", cwd=cwd).stdout.strip()


def classify(prs=(), mine=(), cwd=None, now=None):
    """[{branch, sha, verdict, why, pr}] for the job's branches. prs: pull requests as the GitHub API returns them."""
    now, out = now or time.time(), []
    fmt = "%(refname:lstrip=3)%09%(objectname)%09%(committerdate:unix)"
    for line in git("for-each-ref", "--format=" + fmt, "refs/remotes/origin", cwd=cwd).stdout.splitlines():
        name, sha, t = line.split("\t")
        if not JOB.fullmatch(name):
            continue
        own = [p for p in prs if p["head"]["ref"] == name]
        pr = next((p["number"] for p in own if p["state"] == "open"), None)
        if any(p.get("merged_at") and p["head"]["sha"] == sha for p in own):
            v, why = "IN_MAIN", "its pull request was merged at this commit"
        elif in_main(sha, cwd=cwd):
            v, why = "IN_MAIN", "merging it changes no file"
        else:
            v, why = "HAS_WORK", git("log", "-1", "--format=%s", sha, cwd=cwd).stdout.strip()[:90]
        if v == "IN_MAIN" and pr:
            v, why = "HAS_WORK", f"in main, but pull request #{pr} is open: close it first"
        elif v == "IN_MAIN" and name not in mine and now - int(t) < MIN_AGE_H * 3600:
            v, why = "RECENT", "in main, but younger than a day"
        out.append({"branch": name, "sha": sha, "verdict": v, "why": why, "pr": pr})
    return out


def delete(row, cwd=None):
    """Delete the branch on origin if it still points at the commit that was checked."""
    b = "refs/heads/" + row["branch"]
    return git("push", f"--force-with-lease={b}:{row['sha']}", "origin", ":" + b, cwd=cwd, check=False).returncode == 0


def pulls(repo):
    out, page = [], 1
    while True:
        r = subprocess.run(["gh", "api", f"repos/{repo}/pulls?state=all&per_page=100&page={page}"], capture_output=True, text=True, check=True)
        got = json.loads(r.stdout)
        out += got
        if len(got) < 100:
            return out
        page += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--mine", nargs="*", default=[], help="branches of this run: no age limit")
    ap.add_argument("--repo", default="haggler3/av_world")
    a = ap.parse_args()
    git("fetch", "-q", "--prune", "origin", "+refs/heads/*:refs/remotes/origin/*")
    rows = classify(pulls(a.repo), a.mine)
    for r in sorted(rows, key=lambda r: (r["verdict"], r["branch"])):
        done = ("  deleted" if delete(r) else "  DELETE FAILED") if a.delete and r["verdict"] == "IN_MAIN" else ""
        print(f"{r['verdict']:9}{r['branch']:36}{r['sha'][:8]}  {'#%d ' % r['pr'] if r['pr'] else ''}{r['why']}{done}")
    print({v: sum(r["verdict"] == v for r in rows) for v in ("IN_MAIN", "RECENT", "HAS_WORK")})


if __name__ == "__main__":
    main()
