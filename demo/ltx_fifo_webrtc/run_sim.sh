#!/usr/bin/env bash
set -euo pipefail

WIDTH=${WIDTH:-1280}
HEIGHT=${HEIGHT:-704}
FPS=${FPS:-15}
SIM_LATENCY_MS=${SIM_LATENCY_MS:-500}

python demo/ltx_fifo_webrtc/server.py \
  --simulate \
  --sim-latency-ms "$SIM_LATENCY_MS" \
  --width "$WIDTH" \
  --height "$HEIGHT" \
  --fps "$FPS"
