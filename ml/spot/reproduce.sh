#!/bin/bash
# Run in a fresh directory. All fills are hypothetical. Never start the paper trader.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
mkdir -p work
if [[ ! -d work/spot-deps/sklearn ]]; then
  uv pip install --python .venv/bin/python --target work/spot-deps --no-deps -r ml/spot/requirements.txt
fi
export PYTHONPATH="$PWD/work/spot-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export YOTE_STUDY="${YOTE_STUDY:-$PWD/work/study}"
export YOTE_SPOT="${YOTE_SPOT:-$(mktemp -d "$PWD/work/replicate-spot.XXXXXX")}"
mkdir -p "$YOTE_SPOT"
if [[ -e "$YOTE_SPOT/lock.json" ]]; then
  echo "Choose a new YOTE_SPOT directory to preserve the frozen results." >&2
  exit 1
fi
echo "Study output in $YOTE_SPOT"
if [[ -d work/spot/usdc && ! -e "$YOTE_SPOT/usdc" ]]; then
  cp -R work/spot/usdc "$YOTE_SPOT/"
  cp work/spot/usdc-archives.json "$YOTE_SPOT/"
fi
cmake --build build --target sample
ml/study/compile.sh
ml/spot/compile.sh
python ml/study/prepare.py
function run_spot_stage() {
    local stage="$1"
    shift
    echo "Running $stage $*"
    python -W error::RuntimeWarning "ml/spot/$stage.py" "$@"
}
for stage in features labels; do run_spot_stage "$stage"; done
run_spot_stage learn early
run_spot_stage learn early --payoff
run_spot_stage screen
run_spot_stage choose
run_spot_stage learn late
run_spot_stage learn late --payoff
run_spot_stage finalists
run_spot_stage learn refit
run_spot_stage learn refit --payoff
for stage in explore market_check retrain diagnostics consensus extend stress; do run_spot_stage "$stage"; done
run_spot_stage walk
run_spot_stage test_spot -v
run_spot_stage publish
(cd dashboard && node spot-test.mjs)
echo "Validated local study in $YOTE_SPOT"
