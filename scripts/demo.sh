#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$project_dir/scripts/deeptrace" demo --workspace "${1:-$project_dir/outputs/phase1-demo}"
