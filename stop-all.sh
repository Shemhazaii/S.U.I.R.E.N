#!/usr/bin/env bash
# Stop the manga-translation stack (never kills llama-server unless --all given).
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGS="$ROOT/logs"

kill_tree() { # pid label
  local pid=$1 label=$2
  [ -z "$pid" ] && return
  if [ -d "/proc/$pid" ]; then
    local kids
    kids=$(pgrep -P "$pid" 2>/dev/null | tr '\n' ' ')
    echo "stopping $label (pid $pid ${kids:++ children $kids})"
    # shellcheck disable=SC2086
    kill "$pid" $kids 2>/dev/null
  fi
}

for entry in web service engine-supervisor engine-rust; do
  pidfile="$LOGS/$entry.pid"
  if [ -f "$pidfile" ]; then
    kill_tree "$(cat "$pidfile")" "$entry"
    rm -f "$pidfile"
  fi
done

# engine children that outlived the supervisor
for pid in $(pgrep -x python 2>/dev/null); do
  if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q 'engine\.py'; then
    echo "stopping engine.py (pid $pid)"
    kill "$pid" 2>/dev/null
  fi
done

# next-server children of npm (process name is truncated, match by cwd)
for pid in $(pgrep -a -f 'next-server' | awk '{print $1}'); do
  if readlink "/proc/$pid/cwd" 2>/dev/null | grep -q "$ROOT/web"; then
    echo "stopping next-server (pid $pid)"
    kill "$pid" 2>/dev/null
  fi
done

if [ "${1:-}" = "--all" ]; then
  for entry in llama; do
    pidfile="$LOGS/$entry.pid"
    [ -f "$pidfile" ] && { kill_tree "$(cat "$pidfile")" "$entry"; rm -f "$pidfile"; }
  done
fi

sleep 2
for port in 3005 8082 30767 30790; do
  if (echo >/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
    echo "WARNING: port $port still listening"
  fi
done
echo "done"
