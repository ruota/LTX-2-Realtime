# TODO / Roadmap

## Short-Term (Stability)
- Add explicit attention-backend log at startup (pytorch/xformers/flash-attn3).
- Add UI toggle for FIFO conditioning (on/off) without restart.
- Add “Clean Now” action: disable conditioning for N chunks + prompt boost.
- Add health endpoint details: model name, backend, FPS, queue size.

## Medium-Term (Quality)
- Add periodic keyframe refresh every N chunks with re-encode.
- Support optional “full-window refresh” (micro-noise across entire latent window).
- Improve adaptive strength: clamp + auto-reset on prompt change thresholds.
- Add optional temporal consistency loss (lightweight) in inference loop.

## Performance
- Integrate torch.compile for transformer block (opt-in).
- Add chunk-level async decode/encode pipeline to overlap compute.
- Investigate FlashAttention3 support for Blackwell (SM120).
- Optional CPU/GPU denoiser benchmark mode with profiling logs.

## UX / Ops
- Add deploy script “--clean” to wipe remote before sync.
- Add “download models” helper script for Hugging Face.
- Add logs export + debug bundle (config, env, last 200 lines).

## Multi-GPU (Future)
- Multi-process streaming server (1 GPU per session).
- Model sharding/pipeline parallel research (transformer split).
