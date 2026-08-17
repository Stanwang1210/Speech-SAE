#!/usr/bin/env bash
set -euo pipefail

mode=${1:-all}
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${script_dir}/run_attr_classification.sh" accent ${mode}
