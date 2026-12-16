#!/usr/bin/env bash
# Local Apple Silicon bootstrap. Linux users can also run the Compose stack.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]]; then
  echo "Use Docker Compose or set up the CMake dependencies manually on this architecture." >&2
  exit 1
fi
if [[ ! -d .venv ]]; then uv venv --python 3.12; fi
source .venv/bin/activate
uv pip install cmake ninja -r ml/requirements.txt
function fetch_archive() {
  if [[ ! -f "work/$1" ]]; then curl -fLSs --retry 3 "$2" -o "work/$1"; fi
  echo "$3  work/$1" | shasum -a 256 -c -
}
if [[ ! -d work/boost_1_88_0/boost ]]; then
  fetch_archive boost.tar.bz2 https://archives.boost.io/release/1.88.0/source/boost_1_88_0.tar.bz2 46d9d2c06637b219270877c9e16155cbd015b6dc84349af064c088e9b5b12f7b
  tar xjf work/boost.tar.bz2 -C work boost_1_88_0/boost
fi
if [[ ! -d work/onnxruntime-osx-arm64-1.22.0 ]]; then
  fetch_archive ort.tgz https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-osx-arm64-1.22.0.tgz cab6dcbd77e7ec775390e7b73a8939d45fec3379b017c7cb74f5b204c1a1cc07
  tar xzf work/ort.tgz -C work
fi
cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$PWD/work/onnxruntime-osx-arm64-1.22.0" -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
(cd dashboard && npm ci && NEXT_TELEMETRY_DISABLED=1 npm run build)
