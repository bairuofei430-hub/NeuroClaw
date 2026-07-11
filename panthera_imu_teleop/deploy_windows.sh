#!/usr/bin/env bash
# Copy the Windows BLE collector and launchers to E:. Does not control the robot.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$project_root/scripts/deploy_imu_ble_to_windows.sh"
