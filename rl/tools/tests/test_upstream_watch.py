"""upstream_watch.py without a network: escaping, state round trip, change detection, overlap, partial fetch, the update flow."""
import re
import unittest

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
        rows = [ln for ln in body.splitlines() if ln.startswith("| [")]
        self.assertEqual(len(rows), len(HOSTILE))
        for line in rows:
            self.assertEqual(len(re.findall(r"(?<!\\)\|", line)), 8)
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
        ch = "\n".join(uw.detect_changes(self.old, s, moved_by=3))
        for want in ("moved by 3 commit", "[1](", "was merged", "marked ready", "closed without a merge",
                     "has new commits and touches our files: x.py", "was reopened", "New upstream pull request [7](", "draft"):
            self.assertIn(want, ch)
        self.assertNotIn("[6](", ch)  # new commits without overlap are not reported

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
            main = r.commit("main")
            r.git("update-ref", "refs/remotes/fork/main", main)
            r.write("tests/t.py", "x\n")
            integ = r.commit("integration")
            r.git("update-ref", "refs/remotes/fork/integration", integ)
            files, _ = uw.our_files(r.dir, "fork")
            self.assertEqual(files, {"sglang_neuron/a.py", "tests/t.py"})
            none, note = uw.our_files(r.dir, "nowhere")
            self.assertIsNone(none)
            self.assertIn("missing", note)
            self.assertIsNone(uw.our_files(r.dir, None)[0])
        finally:
            r.close()


class FakeAPI(object):
    def __init__(self, prs, files=None, issues=None, fail_on=None, head=A, compare=None):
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
        self.assertEqual(uw.update_issue(api, snap([pr(1, title="renamed")]), say=lambda m: None), [])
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

    def test_body_too_large_raises(self):
        with self.assertRaises(uw.WatchError):
            uw.render_body(snap([pr(i, title="t" * 70) for i in range(1, 2000)]))


if __name__ == "__main__":
    unittest.main()
