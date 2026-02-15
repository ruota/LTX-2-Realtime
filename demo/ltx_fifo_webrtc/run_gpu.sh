#!/usr/bin/env bash
set -euo pipefail

: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to ltx-2 .safetensors}"
: "${GEMMA_ROOT:?Set GEMMA_ROOT to the Gemma folder}"

WIDTH=${WIDTH:-1280}
HEIGHT=${HEIGHT:-704}
FPS=${FPS:-15}
WINDOW_FRAMES=${WINDOW_FRAMES:-33}
STEP_FRAMES=${STEP_FRAMES:-8}
FP8=${FP8:-1}
FIFO_INNER_STEPS=${FIFO_INNER_STEPS:-1}
FIFO_LAST_FRAME_CONDITIONING=${FIFO_LAST_FRAME_CONDITIONING:-1}
FIFO_IMAGE_STRENGTH_SCALE=${FIFO_IMAGE_STRENGTH_SCALE:-0.5}
FIFO_IMAGE_STRENGTH_CAP=${FIFO_IMAGE_STRENGTH_CAP:-0.6}
FIFO_STRENGTH_AUTO=${FIFO_STRENGTH_AUTO:-1}
FIFO_STRENGTH_SCALE_MIN=${FIFO_STRENGTH_SCALE_MIN:-0.2}
FIFO_STRENGTH_SCALE_MAX=${FIFO_STRENGTH_SCALE_MAX:-0.6}
FIFO_STRENGTH_SCALE_STEP=${FIFO_STRENGTH_SCALE_STEP:-0.02}
FIFO_STRENGTH_TARGET_DIFF=${FIFO_STRENGTH_TARGET_DIFF:-6.0}
FIFO_STRENGTH_DIFF_TOLERANCE=${FIFO_STRENGTH_DIFF_TOLERANCE:-2.0}
FIFO_STRENGTH_DOWNSAMPLE=${FIFO_STRENGTH_DOWNSAMPLE:-4}
FIFO_REFRESH_EVERY=${FIFO_REFRESH_EVERY:-0}
FIFO_REFRESH_NOISE_SCALE=${FIFO_REFRESH_NOISE_SCALE:-0.0}
FIFO_ANCHOR=${FIFO_ANCHOR:-0}
FIFO_ANCHOR_STRENGTH=${FIFO_ANCHOR_STRENGTH:-1.0}
FIFO_ANCHOR_LATENT_IDX=${FIFO_ANCHOR_LATENT_IDX:-0}
FIFO_CONDITIONING_CRF=${FIFO_CONDITIONING_CRF:-0}
FIFO_LAST_FRAMES=${FIFO_LAST_FRAMES:-2}
DEBUG_FIFO_COND_DUMP=${DEBUG_FIFO_COND_DUMP:-}
DEBUG_FIFO_COND_EVERY=${DEBUG_FIFO_COND_EVERY:-1}
FIFO_CONDITIONING_SOURCE=${FIFO_CONDITIONING_SOURCE:-latent}
FIFO_TAIL_NOISE_SCALE=${FIFO_TAIL_NOISE_SCALE:-1.0}
FIFO_TAIL_INIT_FROM_LAST=${FIFO_TAIL_INIT_FROM_LAST:-1}

ARGS=(
  --checkpoint-path "$CHECKPOINT_PATH"
  --gemma-root "$GEMMA_ROOT"
  --width "$WIDTH"
  --height "$HEIGHT"
  --fps "$FPS"
  --window-frames "$WINDOW_FRAMES"
  --step-frames "$STEP_FRAMES"
  --fifo-inner-steps "$FIFO_INNER_STEPS"
  --fifo-image-strength-scale "$FIFO_IMAGE_STRENGTH_SCALE"
  --fifo-image-strength-cap "$FIFO_IMAGE_STRENGTH_CAP"
  --fifo-strength-scale-min "$FIFO_STRENGTH_SCALE_MIN"
  --fifo-strength-scale-max "$FIFO_STRENGTH_SCALE_MAX"
  --fifo-strength-scale-step "$FIFO_STRENGTH_SCALE_STEP"
  --fifo-strength-target-diff "$FIFO_STRENGTH_TARGET_DIFF"
  --fifo-strength-diff-tolerance "$FIFO_STRENGTH_DIFF_TOLERANCE"
  --fifo-strength-downsample "$FIFO_STRENGTH_DOWNSAMPLE"
  --fifo-refresh-every "$FIFO_REFRESH_EVERY"
  --fifo-refresh-noise-scale "$FIFO_REFRESH_NOISE_SCALE"
  --fifo-anchor-strength "$FIFO_ANCHOR_STRENGTH"
  --fifo-anchor-latent-idx "$FIFO_ANCHOR_LATENT_IDX"
  --fifo-conditioning-crf "$FIFO_CONDITIONING_CRF"
  --fifo-last-frames "$FIFO_LAST_FRAMES"
  --fifo-conditioning-source "$FIFO_CONDITIONING_SOURCE"
  --fifo-tail-noise-scale "$FIFO_TAIL_NOISE_SCALE"
)

if [ "$FIFO_TAIL_INIT_FROM_LAST" = "1" ]; then
  ARGS+=(--fifo-tail-init-from-last)
else
  ARGS+=(--no-fifo-tail-init-from-last)
fi

if [ -n "$DEBUG_FIFO_COND_DUMP" ]; then
  ARGS+=(--debug-fifo-cond-dump "$DEBUG_FIFO_COND_DUMP" --debug-fifo-cond-every "$DEBUG_FIFO_COND_EVERY")
fi

if [ "$FIFO_LAST_FRAME_CONDITIONING" = "1" ]; then
  ARGS+=(--fifo-last-frame-conditioning)
else
  ARGS+=(--no-fifo-last-frame-conditioning)
fi

if [ "$FIFO_STRENGTH_AUTO" = "1" ]; then
  ARGS+=(--fifo-strength-auto)
else
  ARGS+=(--no-fifo-strength-auto)
fi

if [ "$FIFO_ANCHOR" = "1" ]; then
  ARGS+=(--fifo-anchor)
else
  ARGS+=(--no-fifo-anchor)
fi

if [ -n "${SPATIAL_UPSAMPLER_PATH:-}" ]; then
  ARGS+=(--spatial-upsampler-path "$SPATIAL_UPSAMPLER_PATH")
else
  ARGS+=(--one-stage)
fi

if [ "$FP8" = "1" ]; then
  ARGS+=(--fp8-transformer)
else
  ARGS+=(--no-fp8-transformer)
fi

python demo/ltx_fifo_webrtc/server.py "${ARGS[@]}" "$@"
