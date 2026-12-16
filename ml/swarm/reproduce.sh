#!/bin/bash
# Offline reconstruction. Expects the checked data/1m snapshot and work/spot prediction files.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
if [[ ! -d work/spot-deps/sklearn ]]; then
    uv pip install --python .venv/bin/python --target work/spot-deps --no-deps -r ml/spot/requirements.txt
fi
export PYTHONPATH="$PWD/work/spot-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export YOTE_SWARM="${YOTE_SWARM:-$(mktemp -d "$PWD/work/replicate-swarm.XXXXXX")}"
export YOTE_STUDY="${YOTE_STUDY:-$PWD/work/study}"
export YOTE_SPOT="${YOTE_SPOT:-$PWD/work/spot}"
if [[ -f "$YOTE_SWARM/main-lock.json" ]];then
    echo 'Set YOTE_SWARM to a new directory for another replay.' >&2
    exit 1
fi
mkdir -p "$YOTE_SWARM"
echo "Output $YOTE_SWARM"
if [[ ! -e "$YOTE_STUDY/BTCUSDT.price.npy" || ! -e "$YOTE_STUDY/ETHUSDT.summary.npz" ]];then
    cmake --build build --target sample
    python ml/study/prepare.py
fi
if [[ ! -e "$YOTE_SPOT/panel.npz" ]];then python ml/spot/features.py; fi
if [[ ! -e "$YOTE_SPOT/BTCUSDC.npy" || ! -e "$YOTE_SPOT/ETHUSDC.npy" ]]; then
    python ml/spot/market_check.py
fi
ml/swarm/compile.sh
function run_research_module() {
    local script="$1"
    shift
    echo "Running $script $*"
    python -W error::RuntimeWarning "ml/swarm/$script.py" "$@"
}
run_research_module learning
run_research_module learning --protection
run_research_module learning --verify
run_research_module rotation
run_research_module rotation --rebound
run_research_module trend
run_research_module mixture
run_research_module committee
run_research_module judge lock
run_research_module judge evaluate
run_research_module regime
run_research_module judge guard
run_research_module scan guarded votes
run_research_module brake
run_research_module participation
run_research_module candidate
run_research_module verify
run_research_module walk
run_research_module tests
run_research_module exposure
run_research_module publish
echo "Reproduction finished in $YOTE_SWARM"
