#!/usr/bin/env bash
set -euo pipefail

python robot_vision_pickplace.py \
  --mapping pickplace_mapping.example.json \
  --pick-id 1 \
  --support-id 2 \
  --output live_pickplace_request.json \
  --execute
