#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${YOTE_STUDY:-work/study}"
mkdir -p "$out"
ext=so
if [[ $(uname) = Darwin ]]; then ext=dylib; fi
c++ -std=c++20 -Wall -Wextra -Wpedantic -O3 -fPIC -shared -Iengine/include engine/backtest/portfolio.cpp -o "$out/portfolio.$ext"
