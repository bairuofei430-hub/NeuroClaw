#!/usr/bin/env bash
# Read-only UDP diagnostic. Do not run together with run_robot.sh on port 5005.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python "$project_root/scripts/10_imu_udp_receiver.py" --port 5005
