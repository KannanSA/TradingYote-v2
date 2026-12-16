#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${YOTE_SWARM:-work/swarm}"
mkdir -p "$out"
c++ -std=c++20 -Wall -Wextra -Wpedantic -O3 -fPIC -shared ml/swarm/portfolio.cpp ml/swarm/mark.cpp -o "$out/portfolio.so"
