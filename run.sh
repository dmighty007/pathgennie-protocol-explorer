#!/usr/bin/env bash
# PathGennie protocol explorer. Everything is computed in the browser; this only serves the static/ folder
# (module workers do not run from file://). Any static file server works as well.
#
#   ./run.sh                      serve the app on http://127.0.0.1:8765 (next free port if taken)
#   ./run.sh --open               ... and open it in the default browser
#   ./run.sh --port 8800          choose the first port to try
#   ./run.sh --batch cfg.json [--out run.json]
#                                 run a configuration exported from the app, no browser (Node or gjs)
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

port=8765 open=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --open) open=1; shift ;;
    --port)
      if [[ $# -lt 2 || ! "$2" =~ ^[0-9]{1,5}$ ]]; then
        echo 'run.sh: --port requires an integer from 1 to 65535' >&2; exit 2
      fi
      port=$((10#$2))
      if ((port < 1 || port > 65535)); then
        echo 'run.sh: --port requires an integer from 1 to 65535' >&2; exit 2
      fi
      shift 2 ;;
    --batch)
      shift
      if command -v node >/dev/null; then exec node "$here/cli.js" "$@"; fi
      if command -v gjs >/dev/null; then exec gjs -m "$here/cli.js" "$@"; fi
      echo "run.sh: --batch needs Node.js or gjs" >&2; exit 1 ;;
    *) echo "run.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done

found=0
for ((p = port; p < port + 10 && p <= 65535; p++)); do
  if ! (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then port=$p; found=1; break; fi
done
if [[ $found == 0 ]]; then
  echo 'run.sh: no free port in the requested range' >&2; exit 1
fi
url="http://127.0.0.1:$port"
if command -v python3 >/dev/null; then
  serve=(python3 -m http.server "$port" --bind 127.0.0.1 --directory "$here/static")
elif command -v npx >/dev/null; then
  serve=(npx --yes http-server "$here/static" -a 127.0.0.1 -p "$port" -s)
else
  echo "run.sh: needs python3 or Node.js (npx) to serve static/; any static file server will do" >&2; exit 1
fi
echo "PathGennie protocol explorer  →  $url   (Ctrl+C to stop)"
if [[ $open == 1 ]]; then (sleep .5; xdg-open "$url" 2>/dev/null || open "$url" 2>/dev/null || true) & fi
exec "${serve[@]}" >/dev/null 2>&1
