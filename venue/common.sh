# Sourced by every venue/*.sh script. Sets REPO, WORK, PY, N_THREADS, TMPDIR. Plain variables, no magic.
#   VENUE_WORK   work dir (default ~/venue_work): venv, logs, checkpoints, temp files. Never /tmp (noexec on some boxes).
#   VENUE_PY     use this python directly instead of the venv (Plan C: the VM python, or a ready venv).
#   (no VENUE_PY) /opt/techarena/venvs/torch/bin/python if it exists (the scoring image's venv), else the venv.
#   N_THREADS    CPU threads for LightGBM / BLAS (default: all cores).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${VENUE_WORK:-$HOME/venue_work}"
mkdir -p "$WORK/tmp" "$WORK/logs" "$WORK/ckpt"
export TMPDIR="$WORK/tmp"
VENV="${VENUE_VENV:-$WORK/venv}"
# The scoring box runs submissions in the image's torch venv: train in the SAME python / lightgbm / numpy, so the
# model files load there (organisers' README, 13 Nov). VENUE_TORCH_PY overrides the path (tests).
TORCH_PY="${VENUE_TORCH_PY:-/opt/techarena/venvs/torch/bin/python}"
if [ -f "$WORK/env.sh" ] && [ -z "${VENUE_PY:-}" ] && [ ! -x "$TORCH_PY" ]; then
  . "$WORK/env.sh"                      # written by bootstrap.sh: PY=...
fi
if [ -n "${VENUE_PY:-}" ]; then
  PY="$VENUE_PY"
elif [ -x "$TORCH_PY" ]; then
  PY="$TORCH_PY"                        # the VM's torch venv (= the scoring image): always preferred
elif [ -z "${PY:-}" ]; then
  if [ -x "$VENV/bin/python" ]; then PY="$VENV/bin/python"; else PY="$(command -v python3)"; fi
fi
VENUE_THREADS_SET="${VENUE_THREADS_SET:-${N_THREADS:+1}}"   # 1 = the user chose N_THREADS (run.sh then never changes it)
export VENUE_THREADS_SET
ncores() { env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 4; }   # nproc obeys OMP_* vars: ignore them
# One knob for every thread pool, exported before any python starts (polars reads POLARS_MAX_THREADS at import;
# N_THREADS / OMP_NUM_THREADS alone do not cap polars or rayon: a "1-thread" worker was seen running 134 threads).
THREAD_VARS="N_THREADS OMP_NUM_THREADS POLARS_MAX_THREADS RAYON_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS"
set_threads() { local v; for v in $THREAD_VARS; do export "$v=$1"; done; }
set_threads "${N_THREADS:-$(ncores)}"
# polars' jemalloc starts one background purge thread per CPU (idle, but 50+ on the VM): turn them off
export _RJEM_MALLOC_CONF="${_RJEM_MALLOC_CONF:-background_thread:false}"
unset PYTHONPATH                         # submissions must not see the repo through PYTHONPATH

now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}'; }
