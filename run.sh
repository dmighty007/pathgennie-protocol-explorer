#!/usr/bin/env bash
# PathGennie protocol explorer.
#
#   ./run.sh                      start the app on http://127.0.0.1:8765 (next free port if taken)
#   ./run.sh --open               ... and open it in the default browser
#   ./run.sh --port 8800          choose the first port to try
#   ./run.sh --batch cfg.json [--out DIR]
#                                 run a configuration exported from the app, no browser;
#                                 results land in runs/<id>/ and appear in the app's run list
#
# PATHGENNIE_PYTHON selects the interpreter (needs OpenMM, NumPy, PyYAML, PyTorch).
# PATHGENNIE_SOURCE points to a PathGennie checkout when this folder is not inside one.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0; fi

candidates=("${PATHGENNIE_PYTHON:-}" "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}"
            "$HOME/Soft/miniconda3/envs/pathgennie/bin/python" "$(command -v python3 || true)")
python=""
for c in "${candidates[@]}"; do
  [[ -n "$c" && -x "$c" ]] || continue
  if "$c" -c 'import openmm, numpy, yaml, torch' 2>/dev/null; then python="$c"; break; fi
done
if [[ -z "$python" ]]; then
  echo "run.sh: no Python with OpenMM, NumPy, PyYAML and PyTorch found." >&2
  echo "        Set PATHGENNIE_PYTHON=/path/to/python and retry." >&2
  exit 1
fi
# The bundled packages must import from this checkout, not a stale installed copy.
if ! "$python" -c "import sys; sys.path.insert(0, '$here'); import protocol" 2>/dev/null; then
  echo "run.sh: $python cannot import pathgennie/pathrefinement (set PATHGENNIE_SOURCE to a PathGennie checkout):" >&2
  "$python" -c "import sys; sys.path.insert(0, '$here'); import protocol" >&2 || true
  exit 1
fi

# One thread per worker: sampling is serial, and BLAS/OpenMP oversubscription only slows it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Python: $python"
exec "$python" "$here/server.py" "$@"
