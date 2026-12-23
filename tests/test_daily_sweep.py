"""scripts/daily_sweep.py on a throwaway repository: only branches with nothing left to merge are deleted."""
import importlib.util
import os
import subprocess

spec = importlib.util.spec_from_file_location("daily_sweep", os.path.join(os.path.dirname(__file__), "..", "scripts", "daily_sweep.py"))
SW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SW)


def test_sweep(tmp_path):
    up, wd = tmp_path / "up.git", tmp_path / "wd"
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    subprocess.run(["git", "init", "-q", "--bare", str(up)], check=True, env=env)
    subprocess.run(["git", "init", "-q", "-b", "main", str(wd)], check=True, env=env)

    def g(*a):
        return subprocess.run(["git", *a], cwd=wd, check=True, env=env, capture_output=True, text=True).stdout.strip()

    def commit(name, text):
        (wd / name).write_text(text)
        g("add", "-A")
        g("commit", "-q", "-m", name)
    g("remote", "add", "origin", str(up))
    commit("a", "1")
    for b in ("claude/exciting-bohr-old", "claude/other-old", "gh-pages"):
        g("push", "-q", "origin", f"main:refs/heads/{b}")
    g("checkout", "-q", "-b", "work")
    commit("b", "2")
    g("push", "-q", "origin", "work:refs/heads/claude/exciting-bohr-squashed", "work:refs/heads/daily/2026-01-01")
    commit("c", "3")
    g("push", "-q", "origin", "work:refs/heads/claude/exciting-bohr-work", "work:refs/heads/daily/2026-01-02", "work:refs/heads/daily/2026-01-03")
    tip = g("rev-parse", "HEAD")
    g("checkout", "-q", "main")
    commit("b", "2")  # the squash of the first commit of `work`
    g("push", "-q", "origin", "main")
    g("fetch", "-q", "origin")
    prs = [{"number": 7, "state": "open", "head": {"ref": "daily/2026-01-01", "sha": "x"}},
           {"number": 8, "state": "closed", "merged_at": "t", "head": {"ref": "daily/2026-01-02", "sha": tip}},
           {"number": 9, "state": "closed", "merged_at": "t", "head": {"ref": "daily/2026-01-03", "sha": "an older commit"}}]
    late = 4e9
    v = {r["branch"]: r for r in SW.classify(prs, cwd=wd, now=late)}
    assert {k: r["verdict"] for k, r in v.items()} == {
        "claude/exciting-bohr-old": "IN_MAIN", "claude/exciting-bohr-squashed": "IN_MAIN", "claude/exciting-bohr-work": "HAS_WORK",
        "daily/2026-01-01": "HAS_WORK", "daily/2026-01-02": "IN_MAIN", "daily/2026-01-03": "HAS_WORK"}  # other names are not looked at
    young = {r["branch"]: r["verdict"] for r in SW.classify(prs, mine=["claude/exciting-bohr-old"], cwd=wd)}
    assert young["claude/exciting-bohr-squashed"] == "RECENT" and young["claude/exciting-bohr-old"] == "IN_MAIN"
    assert SW.delete(v["claude/exciting-bohr-old"], cwd=wd)
    g("push", "-q", "-f", "origin", f"{tip}:refs/heads/claude/exciting-bohr-squashed")  # moved after the check
    assert not SW.delete(v["claude/exciting-bohr-squashed"], cwd=wd)
    left = g("ls-remote", "--heads", "origin")
    assert "bohr-old" not in left and "bohr-squashed" in left and "gh-pages" in left
