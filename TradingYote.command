#!/bin/bash
set -eu
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")"
./yote start
open http://127.0.0.1:3210
exec ./yote terminal
