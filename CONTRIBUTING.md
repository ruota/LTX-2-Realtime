# Contributing

Thanks for your interest in contributing. This repo contains research code and
demo tooling, so small, focused changes are easiest to review and integrate.

## Ways to Contribute
- Bug fixes and performance improvements
- Documentation updates
- Reproducible configs for specific GPUs
- Small features for the FIFO demo (UI, logging, stability)

## Development Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r demo/ltx_fifo_webrtc/requirements.txt
```

Optional (LTX-2 dependencies):
```bash
cd LTX-2
uv sync --frozen
```

## How to Test
There are no formal unit tests yet. Please include a quick smoke test:
```bash
python demo/ltx_fifo_webrtc/server.py --simulate --sim-latency-ms 200
```

If your change impacts runtime behavior, include relevant logs and a short
description of the setup (GPU, model, resolution).

## PR Guidelines
- Keep PRs small and focused.
- Describe what changed and why.
- Avoid committing model weights or large artifacts.
- Make sure new flags are documented in `demo/ltx_fifo_webrtc/README.md`.

## License
By contributing, you agree that your contributions will be licensed under the
same license as this repository (AGPL-3.0).
