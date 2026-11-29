#!/usr/bin/env python3
"""Seat belt for coding agents (Claude Code PreToolUse hook on the Bash and PowerShell tools). Not the rule: the rules
are in AGENTS.md. It makes three kinds of command ask the human instead of running silently:

  1. gh commands that write: pr/issue create, new, edit, comment, ready, review, merge, close, reopen, lock, unlock,
     pin, unpin, develop, update-branch, revert, delete, transfer; release, label, repo, workflow, run, secret,
     variable and cache writes; gh api with a method other than GET (or with fields, which gh sends as POST).
     A gh write asks when it names sgl-project in any spelling, when it names no repository (in a fork checkout gh
     writes to its default repository, which is sgl-project), and when the repository (-R, --repo, GH_REPO, a URL, the
     path of gh api) is not owned by the team owner. Any other gh command that names sgl-project asks unless it is a
     known read-only one (an alias, release, label).
  2. git push to a remote whose URL is sgl-project (a URL given directly, or a remote name read with git), in the
     folder a cd/pushd/Set-Location earlier on the same line moved to; git aliases (-c alias.x, config) are expanded.
     A push whose repository the hook cannot read from the folder (--git-dir, --work-tree, GIT_DIR, GIT_WORK_TREE,
     -c remote.* or url.*, GIT_CONFIG_*) asks too.
  Owner names are compared without case. Commands that are not gh, git or aws (python -c, xargs) get a text net.
  3. cloud launches and capacity changes: aws ec2 run-instances, request-spot-instances, start-instances,
     request-spot-fleet, create-fleet, modify-spot-fleet-request, modify-fleet, run-scheduled-instances; aws
     autoscaling set-desired-capacity, update-auto-scaling-group, create-auto-scaling-group, execute-policy; and the
     AWS Tools for PowerShell cmdlets for the same (New-EC2Instance, Start-EC2Instance, Set-ASDesiredCapacity, ...).
  A gh alias is read with `gh alias list` and checked as its expansion; a list that cannot be read asks. A git push on
  a line that rewrote remotes or urls earlier (git remote add/set-url, git config remote.*) asks. Shell wrappers
  (bash/sh -e -c, powershell -Command, cmd /c, xargs, sudo -u) are unwrapped; an encoded PowerShell command asks.

Input: the hook JSON on stdin (tool_input.command, cwd). Output: nothing (the normal permission flow goes on), or a
PreToolUse "ask" decision with the reason. Any error inside this script also asks: a seat belt that cannot read the
command does not let it through silently. Standard library only; the same file is used in the hub and in the fork.

  python .claude/hooks/seatbelt.py --test "<command>"    print ask/pass and the reason (for tests and by hand)
"""
import json
import os
import re
import shlex
import subprocess
import sys

UPSTREAM = "sgl-project"
OWNER = "pengchenglu1997"      # the team owner: a gh write to a repository of another owner asks
GH_WRITE = {"pr": {"create", "new", "edit", "comment", "ready", "review", "merge", "close", "reopen", "lock", "unlock",
                   "develop", "update-branch", "revert", "pin", "unpin", "delete", "transfer"},
            "issue": {"create", "new", "comment", "edit", "close", "reopen", "delete", "transfer", "lock", "unlock",
                      "pin", "unpin", "develop", "update-branch", "revert", "ready", "review", "merge"},
            "release": {"create", "new", "edit", "delete", "delete-asset", "upload"},
            "label": {"create", "edit", "delete", "clone"},
            "repo": {"create", "new", "edit", "delete", "rename", "archive", "unarchive", "sync", "fork",
                     "deploy-key"},
            "workflow": {"run", "enable", "disable"},
            "run": {"rerun", "cancel", "delete"},
            "secret": {"set", "delete"}, "variable": {"set", "delete"}, "cache": {"delete"},
            "agent-task": {"create"}}
# gh subcommands that only read: any other gh command that names sgl-project asks (release, label, repo edit, ...).
GH_READ = {"pr": {"view", "list", "diff", "checks", "status", "checkout"}, "issue": {"view", "list", "status"},
           "release": {"view", "list", "download"}, "label": {"list"}, "repo": {"view", "list", "clone"},
           "run": {"view", "list", "watch", "download"}, "workflow": {"view", "list"}, "cache": {"list"},
           "secret": {"list"}, "variable": {"list", "get"}, "ruleset": {"list", "view", "check"},
           "search": {"*"}, "browse": {"*"}, "status": {"*"}, "help": {"*"}, "version": {"*"}, "auth": {"*"}}
# gh's own top-level commands; another first word is an alias or an extension.
GH_COMMANDS = set(GH_READ) | {"api", "alias", "attestation", "codespace", "completion", "config", "copilot",
                              "extension", "gist", "gpg-key", "org", "preview", "project", "ssh-key", "agent-task",
                              "accessibility"}
LAUNCH = {"run-instances", "request-spot-instances", "start-instances", "request-spot-fleet", "create-fleet",
          "set-desired-capacity", "update-auto-scaling-group", "create-auto-scaling-group", "execute-policy",
          "modify-spot-fleet-request", "modify-fleet", "run-scheduled-instances"}
# The same launches and capacity changes as AWS Tools for PowerShell cmdlets (they reach the hook as PowerShell text).
LAUNCH_CMDLET = re.compile(r"\b(new-ec2instance|start-ec2instance|request-ec2spotinstance|request-ec2spotfleet|"
                           r"new-ec2fleet|edit-ec2fleet|edit-ec2spotfleetrequest|new-ec2scheduledinstance|"
                           r"set-asdesiredcapacity|update-asautoscalinggroup|new-asautoscalinggroup|"
                           r"invoke-aspolicy)\b")
# git push in any wrapper the parser does not unwrap (python -c, a script string, Start-Process git -ArgumentList push)
GIT_PUSH_TEXT = re.compile(r"\bgit(\.exe)?\b[^;&|]*\bpush\b")
SHELL_WORDS = ("then", "do", "else", "elif", "if", "while", "until", "!")
GH_WRITE_TEXT = re.compile(r"\b(pr|issue)\s+(create|new|comment|edit|ready|review|merge|close|reopen|lock|unlock|pin|"
                           r"unpin|develop|update-branch|revert|delete|transfer)\b|"
                           r"\brelease\s+(create|new|edit|delete|delete-asset|upload)\b|"
                           r"\blabel\s+(create|edit|delete|clone)\b|"
                           r"\brepo\s+(create|new|edit|delete|rename|archive|unarchive|sync|fork|deploy-key)\b|"
                           r"\bworkflow\s+(run|enable|disable)\b|\brun\s+(rerun|cancel|delete)\b|"
                           r"\b(secret|variable)\s+(set|delete)\b|\bcache\s+delete\b")
SEPARATORS = {"&&", "||", ";", "|", "|&", "&", "\n", "(", ")", "{", "}", "$(", "`"}
WRITE_WORDS = re.compile(r"\b(push|create|edit|comment|ready|review|merge|close|reopen|delete|transfer)\b|"
                         r"(^|\s)(-X|--method|-f|-F|--field|--raw-field|--input)(\s|=|$)")


def base(tok):
    t = tok.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return t[:-4] if t.endswith(".exe") else t


SHELLS = ("bash", "sh", "zsh", "dash", "ksh", "pwsh", "powershell")
XARGS_VALUE_OPTS = {"-I", "-i", "-n", "-L", "-l", "-P", "-d", "-E", "-s", "-a", "-J"}
WRAPPER_VALUE_OPTS = {"sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-r", "-t"},
                      "env": {"-u", "-C", "-S"}, "nice": {"-n"}, "timeout": {"-s", "-k"}, "exec": {"-a"}}


def is_command_flag(word):
    """-c, -Command, and bundled forms such as -lc, -ec (but not PowerShell's -EncodedCommand, which asks elsewhere)."""
    w = word.lower()
    if w in ("-enc", "-ec", "-encodedcommand"):
        return False
    return w in ("-c", "-command", "-commandwithargs", "-cwa") or bool(re.match(r"^-[a-z]+c$", w))


def segments(command):
    """Simple commands of a command line: shell-split with quotes respected, cut at the shell operators. The text of
    bash -c / sh -c / pwsh -Command arguments and of $( ) is split again, so a nested command is seen too."""
    text = command.replace("\r\n", "\n").replace("\n", " ; ").replace("$(", " ( ").replace("`", " ` ")
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()")
    lex.whitespace_split = True
    lex.commenters = ""
    toks = list(lex)
    out, cur = [], []
    for t in toks:
        if t in SEPARATORS or set(t) <= set(";&|()") and t:
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(cur)
    more = []
    for seg in out:
        for i, t in enumerate(seg[:-1]):
            b = base(t)
            if b in SHELLS:
                # the command text follows the first -c / -Command flag, wherever the other options (-e, -o pipefail,
                # -NoProfile) put it; a PowerShell command may be given as several words
                for j in range(i + 1, len(seg)):
                    if is_command_flag(seg[j]):
                        if j + 1 < len(seg):
                            more.extend(segments(seg[j + 1]))
                            if b in ("pwsh", "powershell") and j + 2 < len(seg):
                                more.extend(segments(" ".join(seg[j + 1:])))
                        break
            elif b == "cmd" and seg[i + 1].lower() in ("/c", "/k", "/r", "//c", "//k"):
                more.extend(segments(" ".join(seg[i + 2:])))
            elif b == "xargs":
                k = i + 1
                while k < len(seg) and seg[k].startswith("-"):
                    k += 2 if seg[k] in XARGS_VALUE_OPTS else 1
                if k < len(seg):
                    more.extend(segments(" ".join(seg[k:])))
            elif b == "eval" and i + 1 < len(seg):
                more.extend(segments(" ".join(seg[i + 1:])))
    return out + more


def strip_env(seg):
    """Leading NAME=value assignments and the wrappers env/command/sudo/time/nohup removed; (assignments, rest)."""
    env, i = {}, 0
    while i < len(seg):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", seg[i])
        if m:
            env[m.group(1)] = m.group(2)
            i += 1
        elif base(seg[i]) in ("env", "command", "builtin", "sudo", "time", "nohup", "nice", "timeout", "exec") + \
                SHELL_WORDS:
            w = base(seg[i])
            i += 1
            while i < len(seg) and seg[i].startswith("-") and seg[i] != "-" and w not in SHELL_WORDS:
                i += 2 if seg[i] in WRAPPER_VALUE_OPTS.get(w, ()) else 1     # sudo -u me, env -u X, nice -n 5
            if w == "timeout" and i < len(seg) and re.match(r"^\d", seg[i]):
                i += 1
        else:
            break
    return env, seg[i:]


def gh_aliases():
    """{alias: expansion} from `gh alias list`; None when gh cannot be run or fails."""
    try:
        p = subprocess.run(["gh", "alias", "list"], capture_output=True, timeout=4, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    out = {}
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        m = re.match(r"^([^:\s]+):\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


# gh api options that take a value: the value is not the endpoint
GH_API_VALUE_OPTS = {"-X", "--method", "-H", "--header", "-q", "--jq", "-t", "--template", "--hostname", "-p",
                     "--preview", "--cache", "-f", "-F", "--field", "--raw-field", "--input"}


def gh_check(args, env, assigned, depth=0):
    """Reason to ask for a gh command (args after 'gh'), or None."""
    repo, rest, i = None, [], 0
    while i < len(args):
        a = args[i]
        if a in ("-R", "--repo") and i + 1 < len(args):
            repo = args[i + 1]
            i += 2
            continue
        m = re.match(r"^(?:--repo=|-R=?)(.+)$", a)
        if m:
            repo = m.group(1)
        else:
            rest.append(a)
        i += 1
    if repo is None:
        repo = env.get("GH_REPO") or os.environ.get("GH_REPO")
    repo = resolve_vars(repo, assigned)
    repo_low = repo.lower() if repo else None      # GitHub owner names have no case
    joined = " ".join(args).lower()
    names_up = UPSTREAM in joined or bool(repo_low and UPSTREAM in repo_low)
    if not rest:
        return None
    if rest[0] not in GH_COMMANDS:
        # an alias (gh alias set pc 'pr comment') or an extension: read the alias list (local, read-only) and check
        # the expansion like a gh command line; a list that cannot be read asks
        aliases = gh_aliases()
        if aliases is None:
            return "gh %s is not a gh command, and the alias list could not be read" % rest[0]
        if rest[0] in aliases:
            expansion = aliases[rest[0]]
            if depth > 3:
                return "gh alias %s expands too deep to check" % rest[0]
            if expansion.startswith("!"):
                return "gh alias %s runs a shell command (%s)" % (rest[0], expansion[1:60])
            try:
                words = shlex.split(expansion)
            except ValueError:
                return "gh alias %s could not be read (%r)" % (rest[0], expansion)
            k = args.index(rest[0])
            return gh_check(args[:k] + words + args[k + 1:], env, assigned, depth + 1)
        if names_up:
            return "gh %s is an alias or extension, and the command names %s" % (rest[0], UPSTREAM)
        return None
    if rest[0] == "api":
        method, fields = "GET", False
        j = 1
        while j < len(rest):
            a = rest[j]
            if a in ("-X", "--method") and j + 1 < len(rest):
                method = rest[j + 1].upper()
                j += 2
                continue
            m = re.match(r"^(?:-X|--method=)(.+)$", a)
            if m:
                method = m.group(1).upper()
            if re.match(r"^(-f|-F|--field|--raw-field|--input)(=|$)", a) or re.match(r"^-[fF].", a):
                fields = True
            j += 1
        if method == "GET" and fields and not re.search(r"(^|\s)(-X|--method)", " ".join(args)):
            method = "POST (fields given)"
        if method == "GET":
            return None
        paths, j = [], 1
        while j < len(rest):          # the endpoint is the positional argument, not the value of an option
            if rest[j] in GH_API_VALUE_OPTS:
                j += 2
                continue
            if not rest[j].startswith("-"):
                paths.append(rest[j])
            j += 1
        target = " ".join(paths)
        if names_up:
            return "gh api %s that may write to %s (%s)" % (method, UPSTREAM, target or "no path")
        own = bool(paths) and all(re.match(r"^(https://api\.github\.com)?/?repos/%s/" % OWNER, resolve_vars(p, assigned),
                                           re.I) for p in paths)
        if not own:
            return "gh api %s outside repos/%s/ (a {owner} placeholder or graphql may be %s): %s" % (
                method, OWNER, UPSTREAM, target or "no path")
        return None
    sub = rest[1] if len(rest) > 1 else ""
    if names_up and sub not in GH_READ.get(rest[0], ()) and "*" not in GH_READ.get(rest[0], ()):
        return "gh %s %s writes to %s (or is not a known read-only gh command)" % (rest[0], sub, UPSTREAM)
    if rest[0] in GH_WRITE and sub in GH_WRITE[rest[0]]:
        what = "gh %s %s" % (rest[0], sub)
        if repo is not None and ("$" in repo or "`" in repo):
            return "%s: the repository %r is not known before the shell expands it" % (what, repo)
        if repo is None:
            urls = [resolve_vars(a, assigned) for a in rest[2:] if re.match(r"^https?://", a)]
            if not urls:
                return "%s names no repository (-R OWNER/REPO): in a fork checkout gh may pick %s" % (what, UPSTREAM)
            if not all(re.match(r"^https?://[^/]*github\.com/%s/" % OWNER, u, re.I) for u in urls):
                return "%s names a repository of another owner than %s" % (what, OWNER)
        elif repo_low.split("/")[0] != OWNER:
            return "%s names %s, a repository of another owner than %s" % (what, repo, OWNER)
    return None


# The repository variables of the hub AGENTS.md setup block (H, F); a later shell call no longer has them, so the hook
# reads them from here unless the same command line assigns them (or the hook's environment sets them).
KNOWN_VARS = {"H": "pengchenglu1997/trainium-rl-hub", "F": "pengchenglu1997/sglang-neuron"}


def resolve_vars(value, assigned):
    if value is None:
        return None

    def sub(m):
        name = m.group(1) or m.group(2)
        return assigned.get(name, os.environ.get(name, KNOWN_VARS.get(name, m.group(0))))
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", sub, value)


GIT_BUILTINS = set(
    "add am annotate apply archive bisect blame branch bundle cat-file check-attr check-ignore checkout cherry "
    "cherry-pick citool clean clone commit commit-tree config count-objects describe diff diff-files diff-index "
    "diff-tree difftool fetch for-each-ref format-patch fsck gc grep gui hash-object help init instaweb log ls-files "
    "ls-remote ls-tree maintenance merge merge-base mergetool mv name-rev notes pull push range-diff rebase reflog "
    "remote repack replace request-pull reset restore rev-list rev-parse revert rm send-email shortlog show "
    "show-branch show-ref sparse-checkout stash status submodule switch symbolic-ref tag update-index update-ref "
    "var verify-commit verify-tag version whatchanged worktree write-tree lfs".split())


def join_dir(where, target):
    """The folder after cd/pushd/Set-Location/git -C to target from where; None when it is not known."""
    if target is None or "$" in target or "`" in target or target == "-" or "%" in target:
        return None
    m = re.match(r"^/([A-Za-z])(/|$)(.*)$", target)
    if os.name == "nt" and m:                       # Git Bash spelling of a drive path
        target = m.group(1) + ":" + "/" + m.group(3)
    target = os.path.expanduser(target)
    if os.path.isabs(target) or re.match(r"^[A-Za-z]:[/\\]", target):
        return os.path.normpath(target)
    if where is None:
        return None
    return os.path.normpath(os.path.join(where, target))


CD = {"cd", "pushd", "chdir", "set-location", "sl", "push-location"}


def cd_target(rest):
    """The folder argument of a cd/pushd/Set-Location segment (rest[0] is the command); "~" when none is given."""
    args = rest[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a.lower() in ("-path", "-literalpath") and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("-") and a not in ("-",):
            i += 1
            continue
        return a
    return "~"


def git_out(cwd, *args):
    try:
        p = subprocess.run(["git", "-C", cwd] + list(args), capture_output=True, timeout=4)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.decode("utf-8", "replace").strip() if p.returncode == 0 else ""


GIT_ENV_REDIRECT = re.compile(r"^(GIT_DIR|GIT_WORK_TREE|GIT_CONFIG\w*)$")


def git_sub(args):
    """The git subcommand of args (after 'git'), global options skipped; None when there is none."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") else 1
    return args[i] if i < len(args) else None


def rewrites_remote(args):
    """True for git remote add/set-url/rename/remove and git config of remote.*, url.*, push.*, branch.*."""
    sub = git_sub(args)
    rest = args[args.index(sub) + 1:] if sub in args else []
    if sub == "remote":
        return any(a in ("add", "set-url", "rename", "remove", "rm", "set-head") for a in rest[:3])
    if sub == "config":
        return any(re.match(r"^(remote|url|push|branch)\.", a, re.I) for a in rest)
    return False


def git_check(args, cwd, depth=0, env=None):
    """Reason to ask for a git command (args after 'git'), or None. cwd None: the folder is not known (a cd to a
    $variable earlier on the command line)."""
    i, where, aliases, redirect = 0, cwd, {}, None
    for name in (env or {}):
        if GIT_ENV_REDIRECT.match(name):
            redirect = "the environment variable %s" % name
    for name in os.environ:
        if GIT_ENV_REDIRECT.match(name):
            redirect = "the environment variable %s" % name
    while i < len(args) and args[i].startswith("-"):
        if args[i] == "-C" and i + 1 < len(args):
            where = join_dir(where, args[i + 1])
            i += 2
        elif args[i] in ("-c", "--git-dir", "--work-tree", "--namespace") and i + 1 < len(args):
            m = re.match(r"^alias\.([^=]+)=(.*)$", args[i + 1], re.S) if args[i] == "-c" else None
            if m:
                aliases[m.group(1).lower()] = m.group(2)
            if args[i] in ("--git-dir", "--work-tree"):
                redirect = args[i]
            if args[i] == "-c" and re.match(r"^(remote|url|push|branch)\.", args[i + 1], re.I):
                redirect = "-c " + args[i + 1].split("=")[0]
            i += 2
        else:
            if re.match(r"^--(git-dir|work-tree)=", args[i]):
                redirect = args[i].split("=")[0]
            i += 1
    if i >= len(args):
        return None
    sub = args[i]
    if sub not in GIT_BUILTINS:
        # git runs an alias only for a name that is not a git command: -c alias.x=..., then the checkout's config
        if sub.lower() in aliases:
            value = aliases[sub.lower()]
        elif where is None:
            return "git %s may be an alias, and the folder it runs in is not known before the shell expands it" % sub
        else:
            value = git_out(where, "config", "--get", "alias." + sub)
            if value is None:
                return "git %s may be an alias, and git could not be run to read it" % sub
        if not value:
            return None
        if depth > 5:
            return "git alias %s expands too deep to check" % sub
        if value.startswith("!"):
            return decide(value[1:], where) if where is not None else "git alias %s runs a shell command" % sub
        try:
            words = shlex.split(value)
        except ValueError:
            return "git alias %s could not be read (%r)" % (sub, value)
        pre = args[:i]
        return git_check(pre + words + args[i + 1:], cwd, depth + 1, env)
    if sub != "push":
        return None
    if redirect:
        return "git push with %s: the remotes are not read from the folder, so the URL is not known" % redirect
    if where is None:
        return "git push in a folder that is not known before the shell expands it (a cd to a variable)"
    rest = args[i + 1:]
    joined = " ".join(rest).lower()
    if UPSTREAM in joined:
        return "git push names %s" % UPSTREAM
    remote = None
    j = 0
    while j < len(rest):
        a = rest[j]
        m = re.match(r"^--repo=(.+)$", a)
        if m:
            remote = m.group(1)
        elif a == "--repo" and j + 1 < len(rest):
            remote = rest[j + 1]
            j += 1
        elif a in ("-o", "--push-option", "--receive-pack", "--exec") and j + 1 < len(rest):
            j += 1
        elif not a.startswith("-") and remote is None:
            remote = a
        j += 1
    if remote is None:
        branch = git_out(where, "symbolic-ref", "-q", "--short", "HEAD")
        remote = (branch and (git_out(where, "config", "branch.%s.pushRemote" % branch) or
                              git_out(where, "config", "remote.pushDefault") or
                              git_out(where, "config", "branch.%s.remote" % branch))) or "origin"
    if "$" in remote or "`" in remote:
        return "git push to %r: the remote is not known before the shell expands it" % remote
    if re.match(r"^(https?|ssh|git)://|^[\w.-]+@[\w.-]+:", remote) or remote.startswith("/"):
        return "git push to the URL %s" % remote if UPSTREAM in remote.lower() else None
    urls = git_out(where, "remote", "get-url", "--push", "--all", remote)
    if urls is None or urls == "":
        return "git push to %r: its URL could not be read with git, so it may be %s" % (remote, UPSTREAM)
    if UPSTREAM in urls.lower():
        return "git push to remote %r, whose URL is %s" % (remote, urls.splitlines()[0])
    return None


def aws_check(args):
    words = [a for a in args if not a.startswith("-")]
    hit = [w for w in words if w in LAUNCH]
    if hit:
        return "aws %s launches cloud instances or changes capacity (a human's yes typed in this session first)" % hit[0]
    return None


def decide(command, cwd):
    """(reason to ask, or None)."""
    if not command.strip():
        return None
    try:
        segs = segments(command)
    except ValueError:
        segs = None
    assigned = {}
    other = []          # text of the simple commands that are not gh, git or aws (python -c, xargs, a script)
    where = cwd         # the folder a cd/pushd/Set-Location earlier on the line moved to (None: not known)
    rewrote = False     # a git remote add/set-url/rename or git config remote.*/url.*/push.* came earlier on the line
    if segs is not None:
        for seg in segs:
            env, rest = strip_env(seg)
            if not rest:
                assigned.update(env)
                continue
            prog = base(rest[0])
            reason = None
            if prog in CD:
                t = re.sub(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)",
                           lambda m: assigned.get(m.group(1) or m.group(2), m.group(0)), cd_target(rest))
                where = join_dir(where, t)    # a $variable not set on this line: None, so a later git push asks
            elif prog in ("popd", "pop-location"):
                where = None
            elif prog == "gh":
                reason = gh_check(rest[1:], env, assigned)
            elif prog == "git":
                sub = git_sub(rest[1:])
                if rewrote and (sub == "push" or sub not in GIT_BUILTINS):
                    # the remotes were rewritten earlier on this line: the URL read from the folder is stale
                    reason = "git %s after a remote or url rewrite on the same command line" % sub
                else:
                    reason = git_check(rest[1:], where, 0, dict(assigned, **env))
                if rewrites_remote(rest[1:]):
                    rewrote = True
            elif prog == "aws":
                reason = aws_check(rest[1:])
            else:
                if prog in ("pwsh", "powershell") and any(
                        w.lower() in ("-enc", "-ec", "-encodedcommand") for w in rest[1:]):
                    reason = "an encoded PowerShell command cannot be checked"
                other.append(" ".join(rest))
            if reason:
                return reason
    # Net under the parser: the whole line when the parser could not split it, else the simple commands that are not
    # gh, git or aws (an alias, xargs, a script string); it asks when the text names the upstream owner with gh or git
    # and a write word, or an EC2 launch.
    text = command if segs is None else " ; ".join(other)
    low = text.lower()
    lowu = low.replace("_", "-")        # boto3 spells the calls run_instances, set_desired_capacity
    if any(w in lowu for w in LAUNCH) and ("ec2" in lowu or "aws" in lowu or "autoscaling" in lowu or "boto" in lowu):
        return "the command line names an EC2 launch or capacity change (%s)" % ", ".join(
            sorted(w for w in LAUNCH if w in lowu))
    if LAUNCH_CMDLET.search(low):
        return "the command line holds an AWS PowerShell cmdlet that launches instances or changes capacity"
    if GIT_PUSH_TEXT.search(low):
        return "the command line holds a git push the parser did not unwrap (a script string, a wrapper)"
    if UPSTREAM in low and re.search(r"\b(gh|git)\b", low) and WRITE_WORDS.search(text):
        return "the command line names %s together with gh or git and a write word" % UPSTREAM
    if re.search(r"\bgh(\.exe)?\b", low) and OWNER not in low:
        if GH_WRITE_TEXT.search(low):
            return "the command line holds a gh write and no repository of %s" % OWNER
        if re.search(r"\bapi\b", low) and re.search(r"(^|\s)(-x|--method|-f|--field|--raw-field|--input)(\s|=|$)|"
                                                    r"(^|\s)-[fx]\S", low):
            return "the command line holds a gh api write and no repository of %s" % OWNER
    return None


def ask(reason):
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask",
                                   "permissionDecisionReason": "Seat belt (.claude/hooks/seatbelt.py): %s. Needs the "
                                                               "human's yes typed in this session (AGENTS.md)." % reason}}


def main(argv):
    if len(argv) >= 3 and argv[1] == "--test":
        reason = decide(argv[2], argv[3] if len(argv) > 3 else os.getcwd())
        print("ask: %s" % reason if reason else "pass")
        return 0
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
        command = (data.get("tool_input") or {}).get("command") or ""
        reason = decide(command, data.get("cwd") or os.getcwd())
    except Exception as e:  # a seat belt that cannot read the command asks
        reason = "the hook could not check this command (%s: %s)" % (type(e).__name__, e)
    if reason:
        sys.stdout.write(json.dumps(ask(reason)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
