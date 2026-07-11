#!/usr/bin/env bash
# Competition entry point. This starts real robot teleoperation.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$project_root/scripts/run_live_imu_robot.sh"
