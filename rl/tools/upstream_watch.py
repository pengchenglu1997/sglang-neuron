#!/usr/bin/env python3
"""Upstream watch: what is new in the upstream repository, mainly pull requests (standard library only).

    python rl/tools/upstream_watch.py --print     fetch and print the report; writes nothing (people, agents)
    python rl/tools/upstream_watch.py --update    CI mode: find or create the issue "Upstream watch" of the fork and update it

Reads the GitHub REST API (token from the environment variable GITHUB_TOKEN when present; public reads work without
one at a low rate). Per upstream pull request: state, draft, author, title, update date, head commit; for an open one
also the changed paths, compared with "our files": the paths that the fork's branches main and integration change
against upstream-main, minus the team paths (common.is_team). Also: how far the mirror upstream-main is behind
upstream's default branch.

--update keeps its state in the issue itself: the body is generated, and ends with a hidden comment that holds the
machine state (numbers, states, booleans and hex ids only, validated on read). When the fresh snapshot differs from the
stored state in a way listed in detect_changes, one comment lists the changes and the body is rewritten; otherwise
nothing is written. The first run creates the issue and adds no comment. Every API call that fails, and every list
that cannot be read to its end, stops the run before anything is written.

Every text that comes from upstream (title, login, path, branch name) is untrusted: it never reaches a shell, and
in markdown it is neutralised by esc() (pipe, backtick, brackets, angle brackets, emphasis marks, new lines, "@" and
"#123" cross references, a length cap). Pure functions (esc, render_body, parse_state, detect_changes, overlap) are
separate from the network code; rl/tools/tests/test_upstream_watch.py runs them without a network.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

UPSTREAM = "sgl-project/sglang-neuron"
FORK = "pengchenglu1997/sglang-neuron"
ISSUE_TITLE = "Upstream watch"
API = "https://api.github.com"
STATE_MARK = "upstream-watch-state"
MIRROR_BRANCH, MAIN_BRANCH, INTEGRATION_BRANCH = "upstream-main", "main", "integration"
PER_PAGE = 100
MAX_PAGES = 100
TITLE_CAP = 80
PATH_CAP = 100
PATHS_SHOWN = 5
MAX_BODY = 60000
MAX_LISTED_CHANGES = 50
ZWSP = "&#8203;"

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
LOGIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}(\[bot\])?$")
DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T")
BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,100}$")
STATE_RE = re.compile(r"<!-- " + STATE_MARK + r": (\{[^<>]*\}) -->\s*$")
PR_STATES = ("open", "merged", "closed")


class WatchError(Exception):
    pass


class NotFound(WatchError):
    pass


# ---------------------------------------------------------------- neutralising text from upstream

def esc(text, cap=TITLE_CAP):
    """Make an untrusted one-line text safe inside a markdown table cell or list item."""
    s = text if isinstance(text, str) else ""
    s = "".join(" " if c in "\r\n\t\v\f" or ord(c) < 32 or 0x7F <= ord(c) < 0xA0 or c in "  " else c for c in s)
    s = re.sub(r" {2,}", " ", s).strip()
    if len(s) > cap:
        s = s[:cap - 3].rstrip() + "..."
    out = []
    for i, c in enumerate(s):
        if c == "#" and s[i + 1:i + 2].isdigit():
            # "#123": break the autolink to the fork's own issue or pull request with the same number
            out.append("#" + ZWSP)
        elif c == "&":
            out.append("&amp;")
        elif c == "<":
            out.append("&lt;")
        elif c == ">":
            out.append("&gt;")
        elif c == "@":
            out.append("@" + ZWSP)
        elif c in "\\|`[]*_~":
            out.append("\\" + c)
        else:
            out.append(c)
    return "".join(out)


def login_text(login):
    return esc(login, 40) if isinstance(login, str) and LOGIN_RE.match(login) else "unknown"


def date_text(stamp):
    m = DATE_RE.match(stamp) if isinstance(stamp, str) else None
    return m.group(1) if m else "unknown"


def pr_link(number, upstream=UPSTREAM):
    return "[%d](https://github.com/%s/pull/%d)" % (number, upstream, number)


def paths_text(paths):
    shown = ", ".join(esc(p, PATH_CAP) for p in paths[:PATHS_SHOWN])
    if len(paths) > PATHS_SHOWN:
        shown += " (+%d more)" % (len(paths) - PATHS_SHOWN)
    return shown


# ---------------------------------------------------------------- state in the issue body

def state_of(snap):
    prs = {}
    for p in snap["prs"]:
        prs[str(p["number"])] = {"s": p["state"], "d": bool(p["draft"]), "h": p["head_sha"]}
    return {"v": 1, "head": snap["upstream_head"], "prs": prs}


def state_comment(state):
    return "<!-- %s: %s -->" % (STATE_MARK, json.dumps(state, sort_keys=True, separators=(",", ":")))


def valid_state(obj):
    if not isinstance(obj, dict) or set(obj) != {"v", "head", "prs"} or obj["v"] != 1 or type(obj["v"]) is not int:
        return False
    if not isinstance(obj["head"], str) or not SHA_RE.match(obj["head"]) or not isinstance(obj["prs"], dict):
        return False
    for key, val in obj["prs"].items():
        if not isinstance(key, str) or not re.match(r"^[1-9][0-9]{0,8}$", key):
            return False
        if not isinstance(val, dict) or set(val) != {"s", "d", "h"}:
            return False
        if val["s"] not in PR_STATES or not isinstance(val["d"], bool):
            return False
        if not isinstance(val["h"], str) or not SHA_RE.match(val["h"]):
            return False
    return True


def parse_state(body):
    """The stored state of an issue body, or None when it is missing or fails validation."""
    if not isinstance(body, str):
        return None
    m = STATE_RE.search(body)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except ValueError:
        return None
    return obj if valid_state(obj) else None


# ---------------------------------------------------------------- the report

def mirror_text(mirror):
    st = mirror.get("state")
    if st == "level":
        return "level with upstream"
    if st == "behind":
        return "%d commit(s) behind upstream" % mirror["behind"]
    if st == "diverged":
        return "diverged: %d commit(s) behind and %d commit(s) not in upstream" % (mirror["behind"], mirror["ahead"])
    if st == "ahead":
        return "%d commit(s) ahead of upstream" % mirror["ahead"]
    return "not computed (%s)" % esc(mirror.get("reason", "no reason given"), 120)


def render_body(snap, upstream=UPSTREAM, fork_name=FORK):
    """The issue body: generated text, the table of open pull requests, the hidden state."""
    branch = snap["default_branch"] if BRANCH_RE.match(snap["default_branch"]) else "unknown"
    opened = sorted((p for p in snap["prs"] if p["state"] == "open"), key=lambda p: -p["number"])
    drafts = sum(1 for p in opened if p["draft"])
    lines = [
        "Generated by `rl/tools/upstream_watch.py --update` (workflow `upstream-watch.yml`). Do not edit: the next run that finds a "
        "change rewrites this text and adds a comment that lists the change.",
        "",
        "- Upstream: [%s](https://github.com/%s), default branch `%s` at `%s`." % (upstream, upstream, branch, snap["upstream_head"][:12]),
        "- Mirror `%s` of this fork: %s." % (MIRROR_BRANCH, mirror_text(snap["mirror"])),
        "- Open upstream pull requests: %d (%d draft). Overlap with our files: %s." % (
            len(opened), drafts, "computed against `%s` and `%s`" % (MAIN_BRANCH, INTEGRATION_BRANCH) if snap["overlap_computed"]
            else "not computed (%s)" % esc(snap.get("overlap_note", "no reason given"), 160)),
        "",
        "| Pull request | Title | Author | Draft | Updated | Ours | Touches our files |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in opened:
        if p["touches"] is None:
            touch = "not computed"
        elif p["touches"]:
            touch = paths_text(p["touches"])
        else:
            touch = "no"
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            pr_link(p["number"], upstream), esc(p["title"]), login_text(p["author"]), "yes" if p["draft"] else "no",
            date_text(p["updated_at"]), "yes" if p["ours"] else "no", touch))
    if not opened:
        lines.append("| none | | | | | | |")
    lines += ["", "Pull requests of this fork into upstream are marked in the column Ours.", "", state_comment(state_of(snap)), ""]
    body = "\n".join(lines)
    if len(body) > MAX_BODY:
        raise WatchError("the generated body has %d characters, more than the %d that are allowed" % (len(body), MAX_BODY))
    return body


def strip_state(body):
    return STATE_RE.sub("", body).rstrip() + "\n"


def detect_changes(old, snap, moved_by=None, upstream=UPSTREAM):
    """Plain-word changes between the stored state (None: no state) and the fresh snapshot. Empty list: nothing to report.
    moved_by: commits between the stored head and the fresh head (None when unknown)."""
    if old is None:
        return []
    out = []
    if snap["upstream_head"] != old["head"]:
        if moved_by is None:
            out.append("Upstream default branch moved (the number of commits could not be counted).")
        else:
            out.append("Upstream default branch moved by %d commit(s)." % moved_by)
    for p in sorted(snap["prs"], key=lambda q: q["number"]):
        n = p["number"]
        who = "%s (%s, by %s)" % (pr_link(n, upstream), esc(p["title"]), login_text(p["author"]))
        was = old["prs"].get(str(n))
        if was is None:
            extra = ", draft" if p["draft"] and p["state"] == "open" else ""
            out.append("New upstream pull request %s, %s%s." % (who, p["state"], extra))
            continue
        if was["s"] != p["state"]:
            if p["state"] == "open":
                out.append("Pull request %s was reopened." % who)
            elif p["state"] == "merged":
                out.append("Pull request %s was merged." % who)
            else:
                out.append("Pull request %s was closed without a merge." % who)
            continue
        if p["state"] != "open":
            continue
        if was["d"] and not p["draft"]:
            out.append("Pull request %s was marked ready for review." % who)
        if was["h"] != p["head_sha"] and p["touches"]:
            out.append("Pull request %s has new commits and touches our files: %s." % (who, paths_text(p["touches"])))
    return out


def comment_body(changes):
    shown = changes[:MAX_LISTED_CHANGES]
    lines = ["Changes since the last run:", ""] + ["- " + c for c in shown]
    if len(changes) > len(shown):
        lines.append("- and %d more." % (len(changes) - len(shown)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- our files, from git

def run_git(repo, *args):
    r = subprocess.run(["git"] + list(args), cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise WatchError("git %s failed: %s" % (" ".join(args[:2]), r.stderr.decode("utf-8", "replace").strip()[:200]))
    return r.stdout


def remote_matches(url, repo_name):
    u = url.strip().lower()
    if u.endswith(".git"):
        u = u[:-4]
    return u.endswith("github.com/" + repo_name.lower()) or u.endswith("github.com:" + repo_name.lower())


def pick_remote(urls, repo_name):
    """The remote whose URL is the fork (urls: {remote: url}); a remote named fork or origin first. None when there is none."""
    hits = [r for r, u in urls.items() if remote_matches(u, repo_name)]
    for pref in ("fork", "origin"):
        if pref in hits:
            return pref
    return sorted(hits)[0] if hits else None


def find_remote(repo, repo_name):
    names = run_git(repo, "remote").decode("utf-8", "replace").split()
    urls = {}
    for n in names:
        try:
            urls[n] = run_git(repo, "remote", "get-url", n).decode("utf-8", "replace")
        except WatchError:
            pass
    return pick_remote(urls, repo_name)


def resolve_ref(repo, ref):
    r = subprocess.run(["git", "rev-parse", "--verify", "--quiet", ref + "^{commit}"], cwd=repo,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = r.stdout.decode().strip()
    return out if r.returncode == 0 and SHA_RE.match(out) else None


def our_files(repo, remote_name):
    """(set of paths, note). The set is None when it cannot be computed; the note says why (or what was used)."""
    if remote_name is None:
        return None, "no git remote of this checkout is the fork"
    refs = {}
    missing = []
    for b in (MIRROR_BRANCH, MAIN_BRANCH, INTEGRATION_BRANCH):
        full = "refs/remotes/%s/%s" % (remote_name, b)
        sha = resolve_ref(repo, full)
        if sha is None:
            missing.append(b)
        refs[b] = sha
    if missing:
        return None, "missing branch(es) %s of remote %s; fetch them" % (", ".join(missing), remote_name)
    paths = set()
    for b in (MAIN_BRANCH, INTEGRATION_BRANCH):
        raw = run_git(repo, "diff", "--name-only", "-z", "--no-renames", refs[MIRROR_BRANCH] + "..." + refs[b])
        paths.update(p.decode("utf-8", "surrogateescape") for p in raw.split(b"\0") if p)
    return {p for p in paths if not common.is_team(p)}, "ok"


def overlap(changed, ours):
    """Sorted paths of a pull request that are in our files; None when ours is not computed."""
    if ours is None:
        return None
    return sorted(p for p in changed if p in ours)


# ---------------------------------------------------------------- the network

class GitHubAPI(object):
    def __init__(self, token=None, base=API, timeout=30):
        self.token, self.base, self.timeout = token, base, timeout

    def request(self, method, path, params=None, payload=None):
        url = self.base + "/" + path.lstrip("/")
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "upstream-watch"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        last = None
        for attempt in range(3):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                try:
                    return json.loads(raw.decode("utf-8"))
                except ValueError:
                    raise WatchError("%s %s: the answer is not JSON" % (method, path))
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", "replace")[:200]
                if e.code in (502, 503, 504) and attempt < 2:
                    last = e
                    time.sleep(2 * (attempt + 1))
                    continue
                if e.code == 404:
                    raise NotFound("%s %s: HTTP 404" % (method, path))
                if e.code in (403, 429) and e.headers.get("x-ratelimit-remaining") == "0":
                    raise WatchError("%s %s: rate limit reached; set GITHUB_TOKEN" % (method, path))
                raise WatchError("%s %s: HTTP %d %s" % (method, path, e.code, text))
            except (urllib.error.URLError, OSError) as e:
                last = e
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise WatchError("%s %s: %s" % (method, path, e))
        raise WatchError("%s %s: %s" % (method, path, last))

    def get(self, path, params=None):
        return self.request("GET", path, params)

    def post(self, path, payload):
        return self.request("POST", path, payload=payload)

    def patch(self, path, payload):
        return self.request("PATCH", path, payload=payload)


def paginate(api, path, params=None):
    """Every item of a list endpoint. Anything but a list, or more pages than MAX_PAGES, is an error: no partial result."""
    out = []
    for page in range(1, MAX_PAGES + 1):
        q = dict(params or {})
        q.update({"per_page": PER_PAGE, "page": page})
        data = api.get(path, q)
        if not isinstance(data, list):
            raise WatchError("GET %s page %d: a list was expected" % (path, page))
        out.extend(data)
        if len(data) < PER_PAGE:
            return out
    raise WatchError("GET %s: more than %d pages" % (path, MAX_PAGES))


def pr_state(raw):
    if raw.get("state") == "open":
        return "open"
    return "merged" if raw.get("merged_at") else "closed"


def parse_pr(raw, fork_name):
    try:
        number = raw["number"]
        head = raw["head"]
        sha = head["sha"]
        if type(number) is not int or number < 1 or not isinstance(sha, str) or not SHA_RE.match(sha):
            raise ValueError("bad number or head sha")
        if raw["state"] not in ("open", "closed"):
            raise ValueError("bad state")
        repo = head.get("repo") or {}
        full = repo.get("full_name") if isinstance(repo, dict) else None
        user = raw.get("user") or {}
        return {
            "number": number, "state": pr_state(raw), "draft": bool(raw.get("draft")),
            "author": user.get("login") if isinstance(user, dict) else None,
            "title": raw.get("title") if isinstance(raw.get("title"), str) else "",
            "updated_at": raw.get("updated_at"), "head_sha": sha,
            "ours": isinstance(full, str) and full.lower() == fork_name.lower(),
            "touches": None,
        }
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise WatchError("an upstream pull request has an unexpected shape (%s)" % e)


def mirror_status(api, upstream, mirror_sha, head_sha):
    if mirror_sha is None:
        return {"state": "not computed", "reason": "the ref %s of the fork is missing" % MIRROR_BRANCH}
    if mirror_sha == head_sha:
        return {"state": "level"}
    try:
        cmp_ = api.get("repos/%s/compare/%s...%s" % (upstream, mirror_sha, head_sha))
    except NotFound:
        return {"state": "not computed", "reason": "the mirror commit is not known upstream"}
    try:
        ahead, behind, status = cmp_["ahead_by"], cmp_["behind_by"], cmp_["status"]
        if type(ahead) is not int or type(behind) is not int:
            raise TypeError("counts")
    except (KeyError, TypeError):
        raise WatchError("the compare answer has an unexpected shape")
    if status == "identical":
        return {"state": "level"}
    if status == "ahead":
        return {"state": "behind", "behind": ahead}
    if status == "behind":
        return {"state": "ahead", "ahead": behind}
    return {"state": "diverged", "behind": ahead, "ahead": behind}


def fetch_snapshot(api, repo, upstream=UPSTREAM, fork_name=FORK, remote_name=None):
    """Everything is read before anything is written; any failure raises WatchError."""
    info = api.get("repos/" + upstream)
    branch = info.get("default_branch") if isinstance(info, dict) else None
    if not isinstance(branch, str) or not BRANCH_RE.match(branch):
        raise WatchError("the default branch of %s could not be read" % upstream)
    head = api.get("repos/%s/commits/%s" % (upstream, urllib.parse.quote(branch, safe="/")))
    head_sha = head.get("sha") if isinstance(head, dict) else None
    if not isinstance(head_sha, str) or not SHA_RE.match(head_sha):
        raise WatchError("the head commit of %s could not be read" % branch)
    raw_prs = paginate(api, "repos/%s/pulls" % upstream, {"state": "all", "sort": "created", "direction": "asc"})
    prs = [parse_pr(r, fork_name) for r in raw_prs]
    if len({p["number"] for p in prs}) != len(prs):
        raise WatchError("the pull request list holds a number twice (it changed while it was read); run again")
    if remote_name is None:
        remote_name = find_remote(repo, fork_name)
    ours, note = our_files(repo, remote_name)
    for p in prs:
        if p["state"] != "open":
            continue
        files = paginate(api, "repos/%s/pulls/%d/files" % (upstream, p["number"]))
        names = []
        for f in files:
            if not isinstance(f, dict) or not isinstance(f.get("filename"), str):
                raise WatchError("a changed-file entry of pull request %d has an unexpected shape" % p["number"])
            names.append(f["filename"])
            if isinstance(f.get("previous_filename"), str):
                names.append(f["previous_filename"])
        p["touches"] = overlap(names, ours)
    mirror_sha = resolve_ref(repo, "refs/remotes/%s/%s" % (remote_name, MIRROR_BRANCH)) if remote_name else None
    return {
        "default_branch": branch, "upstream_head": head_sha, "prs": sorted(prs, key=lambda p: p["number"]),
        "mirror": mirror_status(api, upstream, mirror_sha, head_sha),
        "overlap_computed": ours is not None, "overlap_note": note,
    }


# ---------------------------------------------------------------- the issue

def issue_owner(fork_name):
    return fork_name.split("/")[0].lower()


def find_issue(api, fork_name):
    """The issue titled ISSUE_TITLE that the owner or the Actions bot created (lowest number), or None."""
    trusted = {issue_owner(fork_name), "github-actions[bot]"}
    found = []
    for it in paginate(api, "repos/%s/issues" % fork_name, {"state": "all", "sort": "created", "direction": "asc"}):
        if not isinstance(it, dict) or "pull_request" in it or it.get("title") != ISSUE_TITLE:
            continue
        user = it.get("user") or {}
        if isinstance(user, dict) and isinstance(user.get("login"), str) and user["login"].lower() in trusted:
            found.append(it)
    return min(found, key=lambda i: i["number"]) if found else None


def update_issue(api, snap, fork_name=FORK, upstream=UPSTREAM, say=print):
    """Create or update the issue from a complete snapshot. Returns the list of reported changes."""
    body = render_body(snap, upstream, fork_name)
    issue = find_issue(api, fork_name)
    if issue is None:
        made = api.post("repos/%s/issues" % fork_name, {"title": ISSUE_TITLE, "body": body})
        say("created the issue %s; no comment on a first run" % (made.get("html_url") if isinstance(made, dict) else "?"))
        return []
    number = issue["number"]
    old = parse_state(issue.get("body"))
    if old is None:
        api.patch("repos/%s/issues/%d" % (fork_name, number), {"body": body})
        say("the issue had no valid state: body written, no comment")
        return []
    moved = None
    if snap["upstream_head"] != old["head"]:
        try:
            c = api.get("repos/%s/compare/%s...%s" % (upstream, old["head"], snap["upstream_head"]))
            moved = c["ahead_by"] if isinstance(c, dict) and type(c.get("ahead_by")) is int else None
        except (NotFound, KeyError):
            moved = None
    changes = detect_changes(old, snap, moved, upstream)
    if not changes:
        say("no change: nothing written")
        return []
    # The comment first: when the body write fails afterwards, the next run reports the same changes again (a repeat)
    # instead of losing them.
    api.post("repos/%s/issues/%d/comments" % (fork_name, number), {"body": comment_body(changes)})
    api.patch("repos/%s/issues/%d" % (fork_name, number), {"body": body})
    say("%d change(s) reported; body rewritten" % len(changes))
    return changes


def main(argv=None):
    ap = argparse.ArgumentParser(description="Watch the upstream repository for new pull requests.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print", action="store_true", dest="do_print", help="print the report, write nothing")
    mode.add_argument("--update", action="store_true", help="find or create the issue 'Upstream watch' of the fork and update it")
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    help="the checkout that holds the fork's branches (default: this one)")
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--fork", default=FORK)
    ap.add_argument("--remote", default=None, help="the git remote that is the fork (default: found by its URL)")
    a = ap.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or None
    if a.update and not token:
        print("error: --update needs GITHUB_TOKEN", file=sys.stderr)
        return 1
    api = GitHubAPI(token)
    try:
        snap = fetch_snapshot(api, a.repo, a.upstream, a.fork, a.remote)
        if a.do_print:
            sys.stdout.write(strip_state(render_body(snap, a.upstream, a.fork)))
            return 0
        update_issue(api, snap, a.fork, a.upstream)
    except WatchError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
