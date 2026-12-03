#!/usr/bin/env bash
# Local helper for the remote GPU server. Connection info comes from the git-ignored .env.
#
#   scripts/remote.sh push                 rsync code to the remote project dir
#   scripts/remote.sh pull-outputs         rsync remote outputs/ into local outputs/
#   scripts/remote.sh run <cmd...>         run a command in the remote project dir (env.sh sourced)
#   scripts/remote.sh run-bg <name> <cmd...>
#                                          run in a detached tmux session "shadowgen-<name>",
#                                          logging to outputs/logs/<name>.log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${SHADOWGEN_ENV_FILE:-$ROOT/.env}"
if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  set -a; source "$ENV_FILE"; set +a
fi
: "${SHADOWGEN_REMOTE:?set SHADOWGEN_REMOTE in .env (see .env.example)}"
: "${SHADOWGEN_REMOTE_DIR:?set SHADOWGEN_REMOTE_DIR in .env (see .env.example)}"

SSH=(ssh -o BatchMode=yes "$SHADOWGEN_REMOTE")
DIR_Q="$(printf '%q' "$SHADOWGEN_REMOTE_DIR")"
LOG_DIR="outputs/logs"
TMUX_PREFIX="shadowgen-"

quote_args() { printf '%q ' "$@"; }

remote_bash() { "${SSH[@]}" "bash -c $(printf '%q' "$1")"; }

cmd_push() {
  "${SSH[@]}" "mkdir -p $DIR_Q"
  rsync -az --no-owner --no-group --delete --exclude-from="$ROOT/scripts/remote-excludes.txt" \
    "$ROOT/" "$SHADOWGEN_REMOTE:$SHADOWGEN_REMOTE_DIR/"
}

cmd_pull_outputs() {
  mkdir -p "$ROOT/outputs"
  rsync -az "$SHADOWGEN_REMOTE:$SHADOWGEN_REMOTE_DIR/outputs/" "$ROOT/outputs/"
}

cmd_run() {
  [ $# -gt 0 ] || { echo "usage: remote.sh run <cmd...>" >&2; exit 2; }
  remote_bash "cd $DIR_Q && source scripts/env.sh && $(quote_args "$@")"
}

cmd_run_bg() {
  [ $# -gt 1 ] || { echo "usage: remote.sh run-bg <name> <cmd...>" >&2; exit 2; }
  local name="$1"; shift
  case "$name" in *[!A-Za-z0-9._-]*) echo "name must match [A-Za-z0-9._-]+" >&2; exit 2 ;; esac
  local log="$LOG_DIR/$name.log"
  local inner="cd $DIR_Q && source scripts/env.sh && mkdir -p $LOG_DIR && { $(quote_args "$@"); } > $log 2>&1; echo \"[exit \$?]\" >> $log"
  local session="$TMUX_PREFIX$name"
  remote_bash "tmux has-session -t $session 2>/dev/null && { echo 'session $session already exists' >&2; exit 1; }; tmux new-session -d -s $session $(printf '%q' "bash -c $(printf '%q' "$inner")")"
  echo "started tmux session $session; log: $SHADOWGEN_REMOTE_DIR/$log"
}

sub="${1:-}"; [ $# -gt 0 ] && shift
case "$sub" in
  push) cmd_push ;;
  pull-outputs) cmd_pull_outputs ;;
  run) cmd_run "$@" ;;
  run-bg) cmd_run_bg "$@" ;;
  *) sed -n '2,9p' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac
