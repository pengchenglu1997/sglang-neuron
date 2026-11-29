"""Tests of the Claude Code seat belt (.claude/hooks/seatbelt.py, seatbelt.sh, .claude/settings.json).

The hook files are the same bytes as in the team hub; these tests are the hub's seat belt tests, ported to this layout.
They build their own throw-away git repositories (a clone whose origin is upstream, one whose origin is a team
repository) and never touch the checkout. Standard library only; the wrapper tests need bash.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import helpers

ROOT = Path(helpers.TOOLS).resolve().parent.parent


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("%s: %s" % (cmd, p.stderr.decode("utf-8", "replace")))
    return p.stdout.decode("utf-8", "replace")


def load_seatbelt():
    import importlib.util
    spec = importlib.util.spec_from_file_location("seatbelt", str(ROOT / ".claude" / "hooks" / "seatbelt.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


UP = "sgl-project/sglang-neuron"
SEATBELT_ASK = [
    "gh pr comment 22 -R %s --body x" % UP,
    "gh pr comment 22 --body x -R %s" % UP,                                # -R after other flags
    "gh pr create --repo=%s --title t --body-file b.md" % UP,              # --repo=
    "gh pr ready 25 -R%s" % UP,                                            # -R glued to its value
    "gh pr comment https://github.com/%s/pull/22 --body x" % UP,           # a URL instead of -R
    "gh issue create -R %s --title x --body-file i.md" % UP,
    "gh issue comment 9 --repo %s --body x" % UP,
    "gh pr edit 22 -R '%s' --body-file b.md" % UP,                         # quoted
    "gh pr review 22 -R %s --approve" % UP,
    "gh.exe pr merge 22 -R %s" % UP,
    "/usr/bin/gh pr comment 22 -R %s --body x" % UP,
    "cd /tmp && gh pr comment 22 -R %s --body x" % UP,                     # compound
    "git status; gh pr comment 22 -R %s --body x" % UP,
    "echo ok\ngh pr comment 22 -R %s --body x" % UP,                       # newline
    "bash -c \"gh pr comment 22 -R %s --body x\"" % UP,                    # nested shell
    "echo $(gh pr comment 22 -R %s --body x)" % UP,                        # command substitution
    "GH_REPO=%s gh pr comment 22 --body x" % UP,                           # environment
    "R=%s; gh pr comment 22 -R \"$R\" --body x" % UP,                      # a variable set on the same line
    "gh pr create --title t --body-file b.md",                             # no repository named
    "gh pr comment 22 -R \"$UNSET_REPO\" --body x",                        # not known before expansion
    "gh api -X POST repos/%s/issues/22/comments -f body=x" % UP,
    "gh api repos/%s/issues/22/comments -f body=x" % UP,                   # fields: gh sends POST
    "gh api --method=PATCH repos/%s/pulls/22 -f body=x" % UP,
    "gh api -XDELETE repos/%s/issues/comments/1" % UP,
    "gh api graphql -f query='mutation { addComment(input: {}) { clientMutationId } }'",
    "git push https://github.com/%s HEAD:refs/heads/x" % UP,
    "git push --repo=https://github.com/%s HEAD" % UP,
    "git push origin feat/x",                                              # origin's URL is upstream
    "git -c push.default=current push origin",
    "git push",                                                            # default remote: origin
    "git push nosuchremote x",                                             # URL cannot be read
    "aws ec2 run-instances --image-id ami-1 --instance-type trn2.48xlarge",
    "aws --profile p --region us-east-2 ec2 request-spot-instances --spot-price 1",
    "AWS_PROFILE=x aws ec2 start-instances --instance-ids i-1",
    "echo hi; aws ec2 run-instances --count 1",
    "timeout 60 aws ec2 run-instances --count 1",
    "aws ec2 run-instances --cli-input-json \"file://a'b.json",            # unbalanced quote: the text net
    # owner names have no case on GitHub
    "gh pr create -R SGL-Project/sglang --title x",
    "gh pr comment 22 --repo=Sgl-Project/sglang -b hi",
    "gh api -X POST repos/SGL-PROJECT/sglang/issues/22/comments -f body=x",
    "git push https://github.com/SGL-Project/sglang.git HEAD:main",
    "git push git@github.com:SGL-PROJECT/sglang.git HEAD",
    # the text net also runs when a harmless gh/git command comes first
    "gh auth status && python -c \"import os; os.system('gh pr comment 1 -R %s -b x')\"" % UP,
    "git status; echo 1 | xargs -I{} gh pr comment {} -R %s -b x" % UP,
    # aliases: gh alias set pc 'pr comment'; git -c alias.p=push; git config alias.p push (set in this clone)
    "gh pc 22 -R sgl-project/sglang -b x",
    "git -c alias.p=push p origin HEAD",
    "git p origin HEAD",
    "git -c alias.sh='!git push origin HEAD' sh",
    # other gh writes to sgl-project, and gh's older :owner placeholder
    "gh release create v1 -R sgl-project/sglang",
    "gh label create x -R sgl-project/sglang",
    "gh repo edit sgl-project/sglang --description x",
    "gh api repos/:owner/:repo/issues -f title=x",
    # a cd to a folder that is not known before the shell expands it
    "cd \"$SOMEWHERE\" && git push fork HEAD",
    "pushd $D; git push fork HEAD",
    # union with the fork's hook (probes of its tests): gh writes of every kind without a team repository
    "gh pr comment 12 --body hi", "gh issue create -t x -b y", "gh pr edit 3 --title t", "gh pr ready 3",
    "gh pr merge 3", "gh pr new --fill", "gh issue new -t x", "gh label create x", "gh issue lock 3",
    "gh pr update-branch 3", "gh release create v1", "gh repo edit --description x", "gh workflow run x.yml",
    "gh run rerun 1", "gh secret set X", "gh variable set X", "gh cache delete 1",
    "gh pr comment 3 -R someone/else --body x", "gh pr comment https://github.com/someone/else/pull/3 --body x",
    "gh -R sgl-project/sglang-neuron pr ready 25",
    "gh api repos/{owner}/{repo}/issues/1/comments -f body=hi",
    "gh api repos/%s/issues/1/comments --raw-field=body=hi" % UP,
    "gh api repos/%s/issues/1/comments -fbody=hi" % UP,
    "gh api repos/x/y/issues --input b.json", "gh api -XPOST repos/x/y/issues",
    "gh api -X POST repos/someone/else/issues",
    "echo a\ngh api -X POST repos/%s/issues/1/comments" % UP,
    "R=sgl; gh pr comment 1 -R ${R}-project/sglang-neuron --body x",
    "gh pr comment 1 -R pengchenglu1997/sglang-neuron --body x; gh pr comment 2 --body y",
    "if true; then gh pr comment 1 -R %s -b y; fi" % UP,                   # a shell keyword before gh
    "echo hi | xargs -I{} gh pr comment {} -b x",                          # text net: no team repository
    "git -C . push;echo", "git -C /x push&&echo ok", "git -C . push)", "git -C .\tpush\torigin",
    'git -C "/tmp/my dir" push mine x', "git --git-dir .git push mine x",
    "git --work-tree=/w --git-dir=/w/.git push mine x",                    # remotes not read from the folder
    "git --git-dir=/w/.git push origin x", "GIT_DIR=/w/.git git push origin x",
    "git -c remote.fork.pushurl=https://github.com/%s push fork" % UP,
    # cloud launches and capacity changes
    "aws ec2 request-spot-fleet --spot-fleet-request-config file://c.json", "aws ec2 create-fleet --cli-input-json x",
    "aws autoscaling set-desired-capacity --auto-scaling-group-name g --desired-capacity 1",
    "aws --region us-east-2 autoscaling update-auto-scaling-group --auto-scaling-group-name g --min-size 1",
    "echo x | xargs aws autoscaling set-desired-capacity --auto-scaling-group-name g",
    # review of PR 59: a git push inside a wrapper the parser did not unwrap (the clone's origin is upstream)
    "sh -e -c 'git push origin main'", "bash -o pipefail -c 'git push origin main'",
    'powershell -NoProfile -Command "git push origin main"', "cmd /c git push origin main",
    "echo x | xargs git push origin", "sudo -u me git push origin main",
    "Start-Process git -ArgumentList 'push','origin','main'", "powershell -EncodedCommand AAAA",
    # a gh api endpoint is the positional argument, not the value of an option ({owner} is sgl-project in a fork clone)
    "gh api -q repos/pengchenglu1997/x -X POST repos/{owner}/{repo}/issues/1/comments -f body=x",
    "gh api --jq .id -X POST repos/{owner}/{repo}/issues/1/comments -f body=x",
    "gh agent-task create 'fix it'",
    # more launches and capacity changes, and the AWS PowerShell cmdlets
    "aws autoscaling create-auto-scaling-group --auto-scaling-group-name g --desired-capacity 2",
    "aws autoscaling execute-policy --policy-name p", "aws ec2 modify-spot-fleet-request --target-capacity 4",
    "aws ec2 modify-fleet --fleet-id f", "aws ec2 run-scheduled-instances --launch-specification x",
    "New-EC2Instance -ImageId ami-1", "Start-EC2Instance -InstanceId i-1", "Set-ASDesiredCapacity -AutoScalingGroupName g",
    "Update-ASAutoScalingGroup -AutoScalingGroupName g -MinSize 1",
    "python -c \"import boto3; boto3.client('ec2').run_instances(MinCount=1)\"",
]
SEATBELT_PASS = [
    "gh pr view 22 -R %s --json state,mergedAt" % UP,
    "gh pr list -R %s --state all --json number,headRefName" % UP,
    "gh api repos/%s/pulls/22 --jq .state" % UP,
    "gh api -X GET repos/%s/pulls -f state=open" % UP,
    "gh pr create -R pengchenglu1997/sglang-neuron --base main --head me:x --title t --body-file b.md",
    "gh issue comment 14 -R $H --body x",                                  # $H of AGENTS.md section 0
    "gh pr list -R $F",
    "git push mine feat/x",
    "git push fork HEAD:refs/heads/feat/x",
    "git fetch --multiple origin upstream",
    "git remote add upstream https://github.com/%s" % UP,
    "aws ec2 describe-instances --filters Name=instance-state-name,Values=running",
    "python tools/hub.py status",
    "",
    "gh release view v1 -R sgl-project/sglang",
    "gh label list -R SGL-Project/sglang",
    "gh auth status && python -c \"print(1)\"",
    "git -c alias.st=status st",
    "git st",                                                              # no such alias in the clone
    "cd \"$SOMEWHERE\" && git status",
    "D=sub; cd $D && git log -1",
    # union with the fork's hook: reads and team-repository writes pass
    "gh pr comment 12 -R pengchenglu1997/sglang-neuron --body hi",
    "gh issue create --repo=pengchenglu1997/trainium-rl-hub -t x -b y",
    "gh api repos/pengchenglu1997/sglang-neuron/issues/1/comments -f body=hi",
    "gh pr list", "gh pr checks 3", "gh issue view 4", "git pushd", "echo a\ngit status", "git log --grep push",
    "aws autoscaling describe-auto-scaling-groups", "gh run list -R pengchenglu1997/trainium-rl-hub",
    # a lead write to a team repository with the method flag first is not a write to another owner
    "gh api -X POST repos/pengchenglu1997/trainium-rl-hub/issues/1/comments -f body=x",
    "gh api --method PATCH repos/pengchenglu1997/trainium-rl-hub/issues/1 -f state=closed",
    "gh api -q .id repos/pengchenglu1997/trainium-rl-hub/issues/1 -X PATCH -f state=closed",
    "sudo -u me git status", "bash -c 'git status'", "xargs -n1 echo",
]


class SeatbeltTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sb = load_seatbelt()
        cls.tmp = Path(tempfile.mkdtemp(prefix="seatbelt_"))
        cls.repo = cls.tmp / "clone"
        cls.repo.mkdir()
        run(["git", "init", "-q"], cls.repo)
        for name, url in (("origin", "https://github.com/%s" % UP),
                          ("fork", "https://github.com/pengchenglu1997/sglang-neuron"),
                          ("mine", "https://github.com/someone/sglang-neuron.git")):
            run(["git", "remote", "add", name, url], cls.repo)
        run(["git", "config", "alias.p", "push"], cls.repo)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_dangerous_commands_ask(self):
        for c in SEATBELT_ASK:
            with self.subTest(c):
                self.assertIsNotNone(self.sb.decide(c, str(self.repo)), c)

    def test_other_commands_pass(self):
        for c in SEATBELT_PASS:
            with self.subTest(c):
                self.assertIsNone(self.sb.decide(c, str(self.repo)), c)

    def test_git_dash_c_reads_the_named_checkout(self):
        other = self.tmp / "hubclone"
        other.mkdir()
        run(["git", "init", "-q"], other)
        run(["git", "remote", "add", "origin", "https://github.com/pengchenglu1997/trainium-rl-hub"], other)
        self.assertIsNone(self.sb.decide("git -C %s push origin main" % other.as_posix(), str(self.repo)))
        self.assertIsNotNone(self.sb.decide("git -C %s push origin main" % self.repo.as_posix(), str(other)))

    def test_cd_on_the_same_line_moves_the_checkout(self):
        # the hook's cwd is a hub clone; a cd inside the command line moves to a clone whose origin is upstream
        other = self.tmp / "hubclone2"
        other.mkdir()
        run(["git", "init", "-q"], other)
        run(["git", "remote", "add", "origin", "https://github.com/pengchenglu1997/trainium-rl-hub"], other)
        fork = self.repo.as_posix()
        rel = "../" + self.repo.name
        for c in ("cd '%s' && git push origin HEAD:refs/heads/x" % fork,
                  "pushd %s; git push origin HEAD" % fork,
                  "Set-Location %s; git push origin HEAD" % rel,
                  "Set-Location -Path '%s'; git push origin HEAD" % fork,
                  "sl %s; git push origin HEAD" % rel,
                  "chdir %s && git push origin HEAD" % rel,
                  "X=%s; cd $X && git push origin HEAD" % rel,
                  "cd %s && git p origin HEAD" % rel,
                  "cd %s && git -C . push" % rel):
            with self.subTest(c):
                self.assertIsNotNone(self.sb.decide(c, str(other)), c)
        # the reverse: from the upstream clone into the hub clone passes
        self.assertIsNone(self.sb.decide("cd ../%s && git push origin main" % other.name, str(self.repo)))
        self.assertIsNone(self.sb.decide("cd %s && git push origin main" % other.as_posix(), str(self.repo)))
        # without a cd the hub clone's origin passes
        self.assertIsNone(self.sb.decide("git push origin HEAD", str(other)))

    def test_a_push_after_a_remote_rewrite_on_the_same_line_asks(self):
        hub = self.tmp / "hubclone3"
        hub.mkdir()
        run(["git", "init", "-q"], hub)
        run(["git", "remote", "add", "origin", "https://github.com/pengchenglu1997/trainium-rl-hub"], hub)
        self.assertIsNone(self.sb.decide("git push origin main", str(hub)))
        for c in ("git remote set-url origin https://github.com/%s.git; git push origin main" % UP,
                  "git config remote.origin.pushurl https://github.com/%s.git && git push origin main" % UP,
                  "git remote add up https://github.com/%s && git push up main" % UP,
                  "git -C . config url.https://github.com/%s.insteadOf x; git push origin main" % UP,
                  "git remote set-url origin https://example.org/x; git p origin main"):
            with self.subTest(c):
                self.assertIsNotNone(self.sb.decide(c, str(hub)), c)
        self.assertIsNone(self.sb.decide("git remote add up https://example.org/x; git fetch up", str(hub)))

    def test_gh_aliases_are_read_and_checked(self):
        hub = "-R pengchenglu1997/trainium-rl-hub"
        real = self.sb.gh_aliases
        try:
            self.sb.gh_aliases = lambda: {"pc": "pr comment", "sh": "!echo hi"}
            self.assertIsNotNone(self.sb.decide("gh pc 1 -b x", str(self.repo)))          # no repository: upstream
            self.assertIsNone(self.sb.decide("gh pc 1 %s -b x" % hub, str(self.repo)))
            self.assertIsNotNone(self.sb.decide("gh pc 1 -R %s -b x" % UP, str(self.repo)))
            self.assertIsNotNone(self.sb.decide("gh sh", str(self.repo)))                # a shell alias asks
            self.assertIsNone(self.sb.decide("gh dash", str(self.repo)))                 # an extension, not an alias
            self.sb.gh_aliases = lambda: None
            self.assertIsNotNone(self.sb.decide("gh pc 1 -b x", str(self.repo)))         # the list cannot be read
        finally:
            self.sb.gh_aliases = real

    def hook(self, command, cwd):
        import json
        payload = json.dumps({"hook_event_name": "PreToolUse", "tool_name": "Bash", "cwd": str(cwd),
                              "tool_input": {"command": command}}).encode("utf-8")
        script = ROOT / ".claude" / "hooks" / "seatbelt.sh"
        p = subprocess.run(["bash", str(script)], input=payload, capture_output=True, timeout=60)
        return p.returncode, p.stdout.decode("utf-8", "replace")

    def test_the_hook_end_to_end_through_the_wrapper(self):
        import json
        rc, out = self.hook("gh pr comment 22 -R %s --body x" % UP, self.repo)
        self.assertEqual(rc, 0, out)
        d = json.loads(out)["hookSpecificOutput"]
        self.assertEqual(d["hookEventName"], "PreToolUse")
        self.assertEqual(d["permissionDecision"], "ask")
        self.assertIn("writes to sgl-project", d["permissionDecisionReason"])
        rc, out = self.hook("gh pr view 22 -R %s" % UP, self.repo)
        self.assertEqual((rc, out), (0, ""))   # silent: the normal permission flow decides

    def test_unreadable_input_asks(self):
        import io
        import json
        old_in, old_out = sys.stdin, sys.stdout
        try:
            sys.stdin = io.TextIOWrapper(io.BytesIO(b"{not json"))
            sys.stdout = io.StringIO()
            self.assertEqual(self.sb.main(["seatbelt.py"]), 0)
            out = sys.stdout.getvalue()
        finally:
            sys.stdin, sys.stdout = old_in, old_out
        self.assertEqual(json.loads(out)["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_settings_file_wires_the_hook(self):
        import json
        s = json.loads((ROOT / ".claude" / "settings.json").read_bytes().decode("utf-8"))
        matchers = {e["matcher"]: e["hooks"][0] for e in s["hooks"]["PreToolUse"]}
        self.assertEqual(sorted(matchers), ["Bash", "PowerShell"])
        for h in matchers.values():
            self.assertEqual(h["type"], "command")
            self.assertIn("${CLAUDE_PROJECT_DIR}/.claude/hooks/seatbelt.sh", h["command"])
            # a hook that cannot start (no bash, no python) or crashes blocks the command instead of letting it run
            self.assertEqual(h.get("onFailure"), "block")
            # up to five git calls of 4 s each can run on one push: the timeout must not block a legitimate push
            self.assertGreaterEqual(h.get("timeout", 0), 60)
        ask = s["permissions"]["ask"]
        for tool in ("Bash", "PowerShell"):
            for verb in ("run-instances", "request-spot-instances", "start-instances", "request-spot-fleet",
                         "create-fleet", "set-desired-capacity", "update-auto-scaling-group"):
                self.assertIn("%s(aws * %s *)" % (tool, verb), ask)

    def test_hook_files_are_lf_by_attribute(self):
        attrs = (ROOT / ".gitattributes").read_bytes().decode("utf-8").split("\n")
        self.assertIn(".claude/** text eol=lf", attrs)
        for name in ("seatbelt.sh", "seatbelt.py"):
            self.assertNotIn(b"\r", (ROOT / ".claude" / "hooks" / name).read_bytes())

    def test_without_python_the_wrapper_asks(self):
        import json
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash is needed")
        bindir = str(Path(bash).parent)
        probe = subprocess.run([bash, "-c", "command -v python3 python py"], env={"PATH": bindir},
                               capture_output=True)
        if probe.stdout.strip():
            self.skipTest("a python sits next to bash")
        script = ROOT / ".claude" / "hooks" / "seatbelt.sh"
        p = subprocess.run([bash, str(script)], input=b"{}", capture_output=True, timeout=60,
                           env={"PATH": bindir})
        self.assertEqual(p.returncode, 0)
        d = json.loads(p.stdout.decode("utf-8"))["hookSpecificOutput"]
        self.assertEqual(d["permissionDecision"], "ask")
        self.assertIn("no Python 3", d["permissionDecisionReason"])


if __name__ == "__main__":
    unittest.main()
