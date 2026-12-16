#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${YOTE_SPOT:-work/spot}"
mkdir -p "$out"
ext=so
if [[ $(uname) = Darwin ]]; then ext=dylib; fi
c++ -std=c++20 -Wall -Wextra -Wpedantic -O3 -fPIC -shared engine/backtest/spot_labels.cpp -o "$out/labels.$ext"
