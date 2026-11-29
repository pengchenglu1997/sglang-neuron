"""upstream_watch.py without a network: escaping, state round trip, change detection, overlap, partial fetch, the update flow."""
import email.message
import http.client
import io
import os
import re
import unittest
import urllib.error
import urllib.request
from unittest import mock

import helpers  # noqa: F401  (puts rl/tools on sys.path)
import upstream_watch as uw

A = "a" * 40
B = "b" * 40
C = "c" * 40
AT = chr(64)
HOSTILE = [
    "a | b", "back`tick`", "end --> <!-- x -->", "hi " + AT + "someone and " + AT + "org/team", "fixes #12 and org/repo#7",
    "<script>alert(1)</script>", "x" * 500, "line1\nline2\r\n| row |", "[link](http://example.invalid) ![img](x)", "*bold* _it_ ~~s~~",
    chr(92), "",
]


def pr(n, state="open", draft=False, head=A, author="dev", title="t", touches=None, ours=False, updated="2026-11-20T10:00:00Z"):
    return {"number": n, "state": state, "draft": draft, "author": author, "title": title, "updated_at": updated,
            "head_sha": head, "ours": ours, "touches": touches}


def snap(prs, head=A, mirror=None, computed=True):
    return {"default_branch": "main", "upstream_head": head, "prs": prs, "mirror": mirror or {"state": "level"},
            "overlap_computed": computed, "overlap_note": "ok" if computed else "refs missing"}


class Escaping(unittest.TestCase):
    def test_hostile_text_is_neutral(self):
        for t in HOSTILE:
            s = uw.esc(t)
            self.assertNotIn("\n", s)
            self.assertNotIn("\r", s)
            self.assertNotRegex(s, r"(?<!\\)[|`\[\]<>]")
            self.assertNotIn("-->", s)
            self.assertNotRegex(s, r"@[A-Za-z0-9]")
            self.assertNotRegex(s, r"(?<!&)#\d")

    def test_cap(self):
        self.assertTrue(uw.esc("x" * 500).endswith("..."))
        self.assertLessEqual(len(uw.esc("x" * 500)), uw.TITLE_CAP)

    def test_cap_counts_the_escaped_text(self):
        for ch in ("|", AT, "#1", "<", "\\", "&"):
            s = uw.esc(ch * 500)
            self.assertLessEqual(len(s), uw.TITLE_CAP, ch)
            self.assertTrue(s.endswith("..."), ch)
            body = s[:-3]
            self.assertNotRegex(body, r"(?<!\\)\\$")  # never after a lone backslash
            self.assertNotRegex(body, r"&[#a-z0-9]*$")  # never inside an entity
            self.assertNotRegex(body, r"&#8$|&#82$|&#820$|&#8203$")

    def test_no_autolinks(self):
        s = uw.esc("see https://evil.example/x and GH-1 and gh-22 and www.evil.example and WWW.x.io http://a")
        self.assertNotIn("://", s)
        self.assertNotRegex(s, r"(?i)www\.")
        self.assertNotRegex(s, r"(?i)gh-[0-9]")
        self.assertIn("evil.example", s)

    def test_invisible_and_bidi_characters_are_removed(self):
        self.assertEqual(uw.esc("a" + chr(0x202E) + "b" + chr(0x200B) + "c"), "abc")
        self.assertEqual(uw.esc("a" + chr(0x2028) + "b"), "a b")

    def test_hostile_titles_cannot_exhaust_the_body(self):
        worst = [pr(i, title=AT * 80) for i in range(1, 81)]
        body = uw.render_body(snap(worst))
        self.assertLessEqual(len(body), uw.MAX_BODY)
        self.assertEqual(uw.parse_state(body), uw.state_of(snap(worst)))

    def test_login_must_look_like_a_login(self):
        self.assertEqual(uw.login_text("some-dev"), "some-dev")
        self.assertEqual(uw.login_text("bad login|x"), "unknown")
        self.assertEqual(uw.login_text(None), "unknown")

    def test_body_with_hostile_titles_keeps_one_state_comment_and_row_shape(self):
        prs = [pr(i + 1, title=t, author="dev") for i, t in enumerate(HOSTILE)]
        body = uw.render_body(snap(prs))
        self.assertEqual(body.count("<!--"), 1)
        self.assertEqual(body.count("-->"), 1)
        self.assertEqual(uw.parse_state(body), uw.state_of(snap(prs)))
        rows = [ln for ln in body.splitlines() if ln[:2] == "| " and ln[2:3].isdigit()]
        self.assertEqual(len(rows), len(HOSTILE))
        for line in rows:
            self.assertEqual(len(re.findall(r"(?<!\\)\|", line)), 4)
        self.assertNotRegex(body, r"@[A-Za-z0-9]")

    def test_comment_with_hostile_title(self):
        old = uw.state_of(snap([]))
        ch = uw.detect_changes(old, snap([pr(5, title=HOSTILE[3] + HOSTILE[4] + "-->")]))
        text = uw.comment_body(ch)
        self.assertNotRegex(text, r"@[A-Za-z0-9]")
        self.assertNotRegex(text, r"(?<!&)#\d")
        self.assertNotIn("-->", text)


class State(unittest.TestCase):
    def test_round_trip(self):
        s = snap([pr(1, head=B), pr(2, "merged", head=C), pr(3, draft=True)], head=C)
        self.assertEqual(uw.parse_state(uw.render_body(s)), uw.state_of(s))

    def test_corrupt_state_is_absent(self):
        good = uw.render_body(snap([pr(1)]))
        cases = [
            "", "no marker", good.replace("{", "{{", 1), good.replace('"v":1', '"v":2'), good.replace(A, "zz"),
            good.replace('"s":"open"', '"s":"weird"'), good.replace('"d":false', '"d":"no"'), good.replace('"1":', '"x":'),
            good.replace('"prs"', '"extra":1,"prs"'), good + "trailing text",
        ]
        for c in cases:
            self.assertIsNone(uw.parse_state(c), c[-120:])
        self.assertIsNone(uw.parse_state(None))

    def test_title_cannot_forge_state(self):
        forged = '<!-- %s: {"v":1,"head":"%s","prs":{}} -->' % (uw.STATE_MARK, B)
        body = uw.render_body(snap([pr(1, title=forged)]))
        self.assertEqual(uw.parse_state(body)["head"], A)


class Growth(unittest.TestCase):
    def test_many_closed_pull_requests_keep_the_state_small(self):
        s = snap([pr(i, "closed", head=B) for i in range(1, 2001)] + [pr(2001, title="x")])
        body = uw.render_body(s)
        self.assertLessEqual(len(body), uw.MAX_BODY)
        st = uw.parse_state(body)
        self.assertEqual(len(st["prs"]), uw.STATE_CAP)
        self.assertEqual(st["top"], 2001)
        self.assertIn("2001", st["prs"])  # the open one is always stored

    def test_many_open_pull_requests_are_cut_and_counted(self):
        s = snap([pr(i, title=AT * 80, touches=["a/b.py"] * 1) for i in range(1, 3001)])
        body = uw.render_body(s)
        self.assertLessEqual(len(body), uw.MAX_BODY)
        m = re.search(r"and ([0-9]+) more open PRs \(not listed\)", body)
        self.assertTrue(m)
        rows = [ln for ln in body.splitlines() if ln[:2] == "| " and ln[2:3].isdigit()]
        self.assertEqual(len(rows) + int(m.group(1)), 3000)
        self.assertIsNotNone(uw.parse_state(body))

    def test_comment_is_posted_when_the_body_is_cut(self):
        old = uw.state_of(snap([pr(1)]))
        new = snap([pr(1, "merged")] + [pr(i, title=AT * 80) for i in range(2, 3000)])
        body = uw.render_body(new)
        api = FakeAPI([], issues=[{"number": 9, "title": uw.ISSUE_TITLE, "body": uw.render_body(snap([pr(1)])),
                                   "user": {"login": "github-actions[bot]"}}])
        ch = uw.update_issue(api, new, say=lambda m: None)
        self.assertGreaterEqual(len(ch), 1)
        self.assertEqual([w[0] for w in api.writes], ["POST", "PATCH"])
        self.assertEqual(api.writes[1][2]["body"], body)
        self.assertIsNotNone(old)


class Layout(unittest.TestCase):
    def test_groups_and_cells(self):
        s = snap([pr(1, touches=[]), pr(2, touches=["a.py", "b.py", "c.py"], draft=True), pr(3, ours=True, touches=["a.py"]),
                  pr(4, touches=None)])
        body = uw.render_body(s)
        self.assertIn("Generated by the upstream-watch workflow; do not edit.", body)
        self.assertIn("Our files = engine paths that `main` changes against `upstream-main` (team paths and documents excluded)", body)
        hot, ours, others = body.index("### Touch our files"), body.index("### Ours"), body.index("### Others")
        self.assertLess(hot, ours)
        self.assertLess(ours, others)
        self.assertRegex(body[hot:ours], r"\| 2 \| t \(draft\) \| dev \| a\.py, b\.py \(\+1 more\) \|")
        self.assertRegex(body[ours:others], r"- 3 ")
        self.assertNotIn("/pull/", body)   # a link to an upstream pull request would show on its timeline
        self.assertNotIn("[3](", body[others:])
        self.assertIn("| 1 | t | dev |", body[others:])
        self.assertIn("| 4 | t | dev |", body[others:])
        self.assertNotIn("Updated", body)

    def test_touch_not_computed_for_one_pull_request_is_in_the_first_group(self):
        p = pr(1, touches=None)
        p["touch_note"] = "more than 3000 files"
        body = uw.render_body(snap([p]))
        self.assertRegex(body.split("### Others")[0], r"not computed \(more than 3000 files\)")


class Changes(unittest.TestCase):
    def setUp(self):
        self.prs = [pr(1), pr(2, draft=True), pr(3), pr(4), pr(5, "closed"), pr(6, head=B)]
        self.old = uw.state_of(snap(self.prs))

    def test_no_change(self):
        self.assertEqual(uw.detect_changes(self.old, snap(list(self.prs))), [])

    def test_no_old_state(self):
        self.assertEqual(uw.detect_changes(None, snap([pr(1)])), [])

    def test_every_kind(self):
        s = snap([pr(1, "merged"), pr(2, draft=False), pr(3, "closed"), pr(4, head=C, touches=["x.py"]),
                  pr(5, "open"), pr(6, head=C, touches=[]), pr(7, draft=True)], head=B)
        ch = uw.detect_changes(self.old, s, moved_by=3)
        link = "%d (t, by dev)"
        want = [
            "Upstream default branch moved by 3 commit(s).",
            "Pull request %s was merged." % (link % 1),
            "Pull request %s was marked ready for review." % (link % 2),
            "Pull request %s was closed without a merge." % (link % 3),
            "Pull request %s has new commits and touches our files: x.py." % (link % 4),
            "Pull request %s was reopened." % (link % 5),
            "New upstream pull request %s, open, draft." % (link % 7),
        ]
        self.assertEqual(ch, want)  # PR 6 has new commits without overlap: not reported

    def test_converted_to_draft_and_back(self):
        old = uw.state_of(snap([pr(1)]))
        ch = uw.detect_changes(old, snap([pr(1, draft=True)]))
        self.assertEqual(len(ch), 1)
        self.assertIn("was converted to draft", ch[0])
        old = uw.state_of(snap([pr(1, draft=True)]))
        self.assertIn("marked ready", uw.detect_changes(old, snap([pr(1)]))[0])

    def test_own_pull_request_pushes_are_not_reported(self):
        old = uw.state_of(snap([pr(1, ours=True, touches=["a.py"])]))
        self.assertEqual(uw.detect_changes(old, snap([pr(1, head=B, ours=True, touches=["a.py"])])), [])

    def test_new_commits_with_touch_not_computed_are_reported(self):
        old = uw.state_of(snap([pr(1)]))
        p = pr(1, head=B)
        p["touch_note"] = "more than 3000 files"
        ch = uw.detect_changes(old, snap([p]))
        self.assertEqual(len(ch), 1)
        self.assertIn("could not be computed (more than 3000 files)", ch[0])

    def test_old_untracked_pull_request_is_not_new(self):
        old = uw.state_of(snap([pr(10)]))
        self.assertEqual(uw.detect_changes(old, snap([pr(10), pr(3)])), [])
        self.assertEqual(len(uw.detect_changes(old, snap([pr(10), pr(11)]))), 1)

    def test_moved_unknown(self):
        ch = uw.detect_changes(self.old, snap(list(self.prs), head=B))
        self.assertEqual(len(ch), 1)
        self.assertIn("could not be counted", ch[0])


class Overlap(unittest.TestCase):
    def test_overlap(self):
        ours = {"a/b.py", "c.py"}
        self.assertEqual(uw.overlap(["c.py", "z.py", "a/b.py"], ours), ["a/b.py", "c.py"])
        self.assertEqual(uw.overlap(["z.py"], ours), [])
        self.assertIsNone(uw.overlap(["c.py"], None))

    def test_pick_remote(self):
        urls = {"origin": "https://github.com/sgl-project/sglang-neuron.git", "fork": "https://github.com/Owner/Repo.git"}
        self.assertEqual(uw.pick_remote(urls, "owner/repo"), "fork")
        self.assertEqual(uw.pick_remote({"origin": "https://github.com/owner/repo"}, "owner/repo"), "origin")
        self.assertEqual(uw.pick_remote({"x": "git" + AT + "github.com:owner/repo.git"}, "owner/repo"), "x")
        self.assertIsNone(uw.pick_remote({"origin": "https://github.com/other/repo"}, "owner/repo"))

    def test_our_files_from_git(self):
        r = helpers.Repo()
        try:
            r.write("sglang_neuron/a.py", "1\n")
            r.write("sglang_neuron/b.py", "1\n")
            base = r.commit("base")
            r.git("update-ref", "refs/remotes/fork/upstream-main", base)
            r.write("sglang_neuron/a.py", "2\n")
            r.write("rl/team.txt", "x\n")
            r.write("docs/guides/g.md", "x\n")
            r.write("sglang_neuron/NOTES.md", "x\n")
            main = r.commit("main")
            r.git("update-ref", "refs/remotes/fork/main", main)
            r.write("tests/t.py", "x\n")
            integ = r.commit("integration")
            r.git("update-ref", "refs/remotes/fork/integration", integ)
            files, _ = uw.our_files(r.dir, "fork")
            self.assertEqual(files, {"sglang_neuron/a.py"})   # not team paths, not documents, not what only integration changes
            none, note = uw.our_files(r.dir, "nowhere")
            self.assertIsNone(none)
            self.assertIn("missing", note)
            self.assertIsNone(uw.our_files(r.dir, None)[0])
        finally:
            r.close()


class FakeAPI(object):
    def __init__(self, prs, files=None, issues=None, fail_on=None, head=A, compare=None, totals=None):
        self.totals = totals or {}
        self.prs, self.files, self.issues = prs, files or {}, issues if issues is not None else []
        self.fail_on, self.head = fail_on, head
        self.compare = compare or {"status": "ahead", "ahead_by": 2, "behind_by": 0}
        self.writes = []

    def _page(self, items, params):
        p = params["page"]
        return items[(p - 1) * params["per_page"]:p * params["per_page"]]

    def get(self, path, params=None):
        if self.fail_on and self.fail_on in path:
            raise uw.WatchError("boom " + path)
        if path == "repos/%s" % uw.UPSTREAM:
            return {"default_branch": "main"}
        if path.startswith("repos/%s/commits/" % uw.UPSTREAM):
            return {"sha": self.head}
        if path == "repos/%s/pulls" % uw.UPSTREAM:
            return self._page(self.prs, params)
        if path.endswith("/files"):
            return self._page(self.files.get(int(path.split("/")[-2]), []), params)
        m = re.match(r"^repos/[^/]+/[^/]+/pulls/([0-9]+)$", path)
        if m:
            n = int(m.group(1))
            return {"changed_files": self.totals.get(n, len(self.files.get(n, [])))}
        if "/compare/" in path:
            return self.compare
        if path == "repos/%s/issues" % uw.FORK:
            return self._page(self.issues, params)
        raise AssertionError(path)

    def post(self, path, payload):
        self.writes.append(("POST", path, payload))
        return {"html_url": "https://example.invalid/1", "number": 1}

    def patch(self, path, payload):
        self.writes.append(("PATCH", path, payload))
        return {}


def raw_pr(n, state="open", draft=False, sha=A, merged=None, repo="sgl-project/sglang-neuron"):
    return {"number": n, "state": state, "draft": draft, "user": {"login": "dev"}, "title": "t%d" % n,
            "updated_at": "2026-11-20T10:00:00Z", "merged_at": merged, "head": {"sha": sha, "repo": {"full_name": repo}}}


class Fetch(unittest.TestCase):
    def test_snapshot_paginates_and_marks(self):
        prs = [raw_pr(i) for i in range(1, 251)]
        prs[4] = raw_pr(5, "closed", merged="2026-11-01T00:00:00Z")
        prs[5] = raw_pr(6, repo=uw.FORK)
        files = {1: [{"filename": "x.py"}] * 150}
        s = uw.fetch_snapshot(FakeAPI(prs, files), ".", remote_name="nowhere")
        self.assertEqual(len(s["prs"]), 250)
        self.assertEqual(s["prs"][4]["state"], "merged")
        self.assertTrue(s["prs"][5]["ours"])
        self.assertFalse(s["overlap_computed"])
        self.assertIsNone(s["prs"][0]["touches"])
        self.assertEqual(s["mirror"]["state"], "not computed")

    def test_partial_fetch_raises(self):
        for where in ("/pulls", "/files", "/commits/"):
            with self.assertRaises(uw.WatchError):
                uw.fetch_snapshot(FakeAPI([raw_pr(1)], {1: [{"filename": "a"}]}, fail_on=where), ".", remote_name="nowhere")

    def test_not_a_list_and_page_cap(self):
        class Bad(FakeAPI):
            def get(self, path, params=None):
                if path.endswith("/pulls"):
                    return {"message": "x"}
                return FakeAPI.get(self, path, params)
        with self.assertRaises(uw.WatchError):
            uw.fetch_snapshot(Bad([]), ".", remote_name="nowhere")
        old = uw.MAX_PAGES
        uw.MAX_PAGES = 2
        try:
            with self.assertRaises(uw.WatchError):
                uw.fetch_snapshot(FakeAPI([raw_pr(i) for i in range(1, 301)]), ".", remote_name="nowhere")
        finally:
            uw.MAX_PAGES = old

    def test_duplicate_number_raises(self):
        with self.assertRaises(uw.WatchError):
            uw.fetch_snapshot(FakeAPI([raw_pr(1), raw_pr(1)]), ".", remote_name="nowhere")

    def test_bad_shape_raises(self):
        with self.assertRaises(uw.WatchError):
            uw.fetch_snapshot(FakeAPI([{"number": 1}]), ".", remote_name="nowhere")


class Update(unittest.TestCase):
    def issue(self, body, login="github-actions[bot]", title=uw.ISSUE_TITLE, extra=None):
        d = {"number": 9, "title": title, "body": body, "user": {"login": login}}
        d.update(extra or {})
        return d

    def test_first_run_creates_without_comment(self):
        api = FakeAPI([])
        self.assertEqual(uw.update_issue(api, snap([pr(1)]), say=lambda m: None), [])
        self.assertEqual([w[:2] for w in api.writes], [("POST", "repos/%s/issues" % uw.FORK)])
        self.assertEqual(api.writes[0][2]["title"], "Upstream watch")

    def test_no_change_writes_nothing(self):
        api = FakeAPI([], issues=[self.issue(uw.render_body(snap([pr(1)])))])
        self.assertEqual(uw.update_issue(api, snap([pr(1)]), say=lambda m: None), [])
        self.assertEqual(api.writes, [])

    def test_silent_refresh_without_comment(self):
        for new in (snap([pr(1, title="renamed")]), snap([pr(1)], mirror={"state": "behind", "behind": 3}),
                    snap([pr(1, touches=["a.py"])])):
            api = FakeAPI([], issues=[self.issue(uw.render_body(snap([pr(1)])))])
            self.assertEqual(uw.update_issue(api, new, say=lambda m: None), [])
            self.assertEqual([w[0] for w in api.writes], ["PATCH"])
            self.assertEqual(api.writes[0][2]["body"], uw.render_body(new))

    def test_stored_state_is_refreshed_so_later_changes_compare_correctly(self):
        api = FakeAPI([], issues=[self.issue(uw.render_body(snap([pr(1)])))])
        uw.update_issue(api, snap([pr(1, draft=True)]), say=lambda m: None)  # reported as converted to draft
        stored = uw.parse_state(api.writes[-1][2]["body"])
        self.assertTrue(stored["prs"]["1"]["d"])
        api = FakeAPI([], issues=[self.issue(uw.render_body(snap([pr(1)])))])
        uw.update_issue(api, snap([pr(1, head=B, touches=[])]), say=lambda m: None)  # new commits, no overlap: silent write
        self.assertEqual(uw.parse_state(api.writes[-1][2]["body"])["prs"]["1"]["h"], B)

    def test_closed_issue_is_reopened_with_the_body_write(self):
        body = uw.render_body(snap([pr(1)]))
        api = FakeAPI([], issues=[self.issue(body, extra={"state": "closed"})])
        self.assertEqual(uw.update_issue(api, snap([pr(1)]), say=lambda m: None), [])
        self.assertEqual([w[0] for w in api.writes], ["PATCH"])
        self.assertEqual(api.writes[0][2]["state"], "open")
        api = FakeAPI([], issues=[self.issue(body, extra={"state": "closed"})])
        uw.update_issue(api, snap([pr(1, "merged")]), say=lambda m: None)
        self.assertEqual([w[0] for w in api.writes], ["POST", "PATCH"])
        self.assertEqual(api.writes[1][2]["state"], "open")
        api = FakeAPI([], issues=[self.issue(body)])
        uw.update_issue(api, snap([pr(1, "merged")]), say=lambda m: None)
        self.assertNotIn("state", api.writes[1][2])

    def test_two_issues_with_the_title_lowest_number_wins(self):
        body = uw.render_body(snap([pr(1)]))
        a = self.issue(body)
        a["number"] = 5
        b = self.issue(body)
        b["number"] = 3
        api = FakeAPI([], issues=[a, b])
        uw.update_issue(api, snap([pr(1, "merged")]), say=lambda m: None)
        self.assertTrue(all(w[1].startswith("repos/%s/issues/3" % uw.FORK) for w in api.writes))

    def test_compare_not_found_is_reported_as_not_counted(self):
        class NoCompare(FakeAPI):
            def get(self, path, params=None):
                if "/compare/" in path:
                    raise uw.NotFound("404")
                return FakeAPI.get(self, path, params)
        api = NoCompare([], issues=[self.issue(uw.render_body(snap([pr(1)])))])
        uw.update_issue(api, snap([pr(1)], head=B), say=lambda m: None)
        self.assertIn("could not be counted", api.writes[0][2]["body"])

    def test_compare_error_writes_nothing(self):
        api = FakeAPI([], issues=[self.issue(uw.render_body(snap([pr(1)])))], fail_on="/compare/")
        with self.assertRaises(uw.WatchError):
            uw.update_issue(api, snap([pr(1)], head=B), say=lambda m: None)
        self.assertEqual(api.writes, [])

    def test_change_comments_then_rewrites(self):
        api = FakeAPI([], issues=[self.issue(uw.render_body(snap([pr(1)])))])
        new = snap([pr(1, "merged"), pr(2)], head=B)
        ch = uw.update_issue(api, new, say=lambda m: None)
        self.assertEqual(len(ch), 3)
        self.assertEqual([w[0] for w in api.writes], ["POST", "PATCH"])
        self.assertIn("moved by 2 commit", api.writes[0][2]["body"])
        self.assertEqual(uw.parse_state(api.writes[1][2]["body"]), uw.state_of(new))

    def test_invalid_state_rewrites_without_comment(self):
        api = FakeAPI([], issues=[self.issue("hand written")])
        uw.update_issue(api, snap([pr(1)]), say=lambda m: None)
        self.assertEqual([w[0] for w in api.writes], ["PATCH"])

    def test_foreign_issue_and_pull_requests_are_ignored(self):
        api = FakeAPI([], issues=[self.issue("x", login="stranger"), self.issue("x", extra={"pull_request": {}}),
                                  self.issue("x", title="other")])
        uw.update_issue(api, snap([]), say=lambda m: None)
        self.assertEqual(api.writes[0][0], "POST")

    def test_failed_fetch_writes_nothing(self):
        api = FakeAPI([raw_pr(1)], {1: []}, fail_on="/files")
        with self.assertRaises(uw.WatchError):
            uw.update_issue(api, uw.fetch_snapshot(api, ".", remote_name="nowhere"), say=lambda m: None)
        self.assertEqual(api.writes, [])


class Mirror(unittest.TestCase):
    def status(self, cmp_=None, mirror=A, head=B, exc=None):
        class Api(object):
            def get(self, path, params=None):
                if exc:
                    raise exc
                return cmp_
        return uw.mirror_status(Api(), uw.UPSTREAM, mirror, head)

    def test_cases(self):
        self.assertEqual(self.status(mirror=A, head=A), {"state": "level"})
        self.assertEqual(self.status({"status": "identical", "ahead_by": 0, "behind_by": 0}), {"state": "level"})
        self.assertEqual(self.status({"status": "ahead", "ahead_by": 4, "behind_by": 0}), {"state": "behind", "behind": 4})
        self.assertEqual(self.status({"status": "behind", "ahead_by": 0, "behind_by": 2}), {"state": "ahead", "ahead": 2})
        self.assertEqual(self.status({"status": "diverged", "ahead_by": 3, "behind_by": 2}),
                         {"state": "diverged", "behind": 3, "ahead": 2})
        self.assertEqual(self.status(exc=uw.NotFound("x"))["state"], "not computed")
        self.assertEqual(self.status(mirror=None)["state"], "not computed")
        with self.assertRaises(uw.WatchError):
            self.status({"status": "ahead"})
        with self.assertRaises(uw.WatchError):
            self.status(exc=uw.WatchError("boom"))

    def test_text(self):
        self.assertIn("4 commit(s) behind", uw.mirror_text({"state": "behind", "behind": 4}))
        self.assertIn("2 commit(s) ahead", uw.mirror_text({"state": "ahead", "ahead": 2}))


class FetchDetails(unittest.TestCase):
    def test_pr_state(self):
        self.assertEqual(uw.pr_state({"state": "open"}), "open")
        self.assertEqual(uw.pr_state({"state": "closed", "merged_at": "2026-01-01T00:00:00Z"}), "merged")
        self.assertEqual(uw.pr_state({"state": "closed", "merged_at": None}), "closed")
        s = uw.fetch_snapshot(FakeAPI([raw_pr(1, "closed")]), ".", remote_name="nowhere")
        self.assertEqual(s["prs"][0]["state"], "closed")

    def test_head_repo_null_is_not_ours(self):
        raw = raw_pr(1)
        raw["head"]["repo"] = None
        self.assertFalse(uw.fetch_snapshot(FakeAPI([raw]), ".", remote_name="nowhere")["prs"][0]["ours"])

    def test_file_list_of_3000_is_not_taken_as_complete(self):
        with mock.patch.object(uw, "our_files", return_value=({"x.py"}, "ok")):
            files = {1: [{"filename": "junk%d" % i} for i in range(3000)]}
            s = uw.fetch_snapshot(FakeAPI([raw_pr(1)], files, totals={1: 3001}), ".", remote_name="nowhere")
            p = s["prs"][0]
            self.assertIsNone(p["touches"])
            self.assertIn("more than 3000", p["touch_note"])
            self.assertIn("not computed (more than 3000 files)", uw.render_body(s))
            s = uw.fetch_snapshot(FakeAPI([raw_pr(1)], {1: [{"filename": "x.py"}]}, totals={1: 2}), ".", remote_name="nowhere")
            self.assertIsNone(s["prs"][0]["touches"])
            s = uw.fetch_snapshot(FakeAPI([raw_pr(1)], {1: [{"filename": "x.py"}]}), ".", remote_name="nowhere")
            self.assertEqual(s["prs"][0]["touches"], ["x.py"])
            self.assertNotIn("touch_note", s["prs"][0])


class FakeResp(object):
    def __init__(self, raw):
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.raw


class FakeOpener(object):
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def open(self, req, timeout=None):
        self.calls.append(req)
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return FakeResp(out)


def http_error(code, headers=None):
    h = email.message.Message()
    for k, v in (headers or {}).items():
        h[k] = v
    return urllib.error.HTTPError("https://api.github.com/x", code, "m", h, io.BytesIO(b"{}"))


class Request(unittest.TestCase):
    def api(self, outcomes, token="tok"):
        api = uw.GitHubAPI(token)
        api.opener = FakeOpener(outcomes)
        return api

    def test_get_retries_then_succeeds_and_sends_the_token(self):
        api = self.api([http_error(502), OSError("reset"), b'{"a": 1}'])
        with mock.patch.object(uw.time, "sleep"):
            self.assertEqual(api.get("x"), {"a": 1})
        self.assertEqual(len(api.opener.calls), 3)
        self.assertEqual(api.opener.calls[0].get_header("Authorization"), "Bearer tok")

    def test_get_gives_up(self):
        api = self.api([http_error(503)] * 3)
        with mock.patch.object(uw.time, "sleep"), self.assertRaises(uw.WatchError):
            api.get("x")
        self.assertEqual(len(api.opener.calls), 3)

    def test_post_is_never_retried(self):
        for first in (http_error(502), OSError("reset"), http.client.IncompleteRead(b"x")):
            api = self.api([first, b"{}"])
            with mock.patch.object(uw.time, "sleep"), self.assertRaises(uw.WatchError):
                api.post("x", {"a": 1})
            self.assertEqual(len(api.opener.calls), 1)

    def test_get_http_exception_is_a_watch_error(self):
        api = self.api([http.client.IncompleteRead(b"x")] * 3)
        with mock.patch.object(uw.time, "sleep"), self.assertRaises(uw.WatchError):
            api.get("x")

    def test_404_and_rate_limit_and_not_json(self):
        with self.assertRaises(uw.NotFound):
            self.api([http_error(404)]).get("x")
        with self.assertRaisesRegex(uw.WatchError, "rate limit"):
            self.api([http_error(403, {"x-ratelimit-remaining": "0"})]).get("x")
        with self.assertRaisesRegex(uw.WatchError, "HTTP 403"):
            self.api([http_error(403)]).get("x")
        with self.assertRaisesRegex(uw.WatchError, "not JSON"):
            self.api([b"<html>"]).get("x")

    def test_no_token_no_header(self):
        api = self.api([b"{}"], token=None)
        api.get("x")
        self.assertIsNone(api.opener.calls[0].get_header("Authorization"))

    def test_only_the_github_api_base(self):
        with self.assertRaises(uw.WatchError):
            uw.GitHubAPI("tok", base="http://127.0.0.1:8000")

    def test_redirects_away_from_api_github_com_are_refused(self):
        h = uw.SafeRedirect()
        req = urllib.request.Request("https://api.github.com/x", headers={"Authorization": "Bearer tok"})
        for bad in ("http://127.0.0.1:8001/", "https://evil.example/x", "http://api.github.com/x",
                    "https://api.github.com.evil.example/x", "https://api.github.com:8443/x"):
            with self.assertRaises(uw.WatchError, msg=bad):
                h.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, bad)
        ok = h.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, "https://api.github.com/y")
        self.assertEqual(ok.full_url, "https://api.github.com/y")


class Main(unittest.TestCase):
    def test_failure_exits_1_and_writes_nothing(self):
        made = []

        class Api(FakeAPI):
            def __init__(self, token=None):
                FakeAPI.__init__(self, [raw_pr(1)], {1: []}, fail_on="/pulls/1/files")
                made.append(self)
        with mock.patch.object(uw, "GitHubAPI", Api), mock.patch.dict(os.environ, {"GITHUB_TOKEN": "tok"}), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(uw.main(["--update", "--remote", "nowhere"]), 1)
        self.assertEqual(made[0].writes, [])
        self.assertIn("error:", err.getvalue())

    def test_update_needs_a_token(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(uw.main(["--update"]), 1)

    def test_print_writes_nothing(self):
        made = []

        class Api(FakeAPI):
            def __init__(self, token=None):
                FakeAPI.__init__(self, [raw_pr(1)])
                made.append(self)
        with mock.patch.object(uw, "GitHubAPI", Api), mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(uw.main(["--print", "--remote", "nowhere"]), 0)
        self.assertEqual(made[0].writes, [])
        self.assertIn("Open upstream pull requests: 1", out.getvalue())
        self.assertNotIn("upstream-watch-state", out.getvalue())


if __name__ == "__main__":
    unittest.main()
