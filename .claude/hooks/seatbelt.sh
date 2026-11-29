#!/usr/bin/env bash
# Runs seatbelt.py (next to this file) with the first Python 3 found; stdin, the hook JSON, passes through unread.
# Without a Python 3 it asks the human: a seat belt that cannot run does not let a command through silently.
here="$(cd "$(dirname "$0")" && pwd)"
for py in python3 python py; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 6) else 1)' </dev/null >/dev/null 2>&1; then
    exec "$py" "$here/seatbelt.py"
  fi
done
printf '%s' '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"Seat belt: no Python 3 found to check this command; the human decides."}}'
exit 0
