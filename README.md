# FIFO-Diffusion - LTX-2 FIFO Realtime Demo

This repository contains a **realtime demo** that combines FIFO scheduling with **LTX-2** and streams over WebRTC.
The focus is the demo in `demo/ltx_fifo_webrtc/`.

**Repository layout**
- `demo/ltx_fifo_webrtc/`: WebRTC server + UI (text-to-video, image-to-video, live prompt updates).
- `LTX-2/`: upstream LTX-2 code and documentation.
- `test_denoiser/`: optional CPU/CUDA denoiser.
- `utils/`: misc utilities.

## Quick Start (simulation, no GPU)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r demo/ltx_fifo_webrtc/requirements.txt

demo/ltx_fifo_webrtc/run_sim.sh
```
Open `http://localhost:8080`.

## Quick Start (GPU, LTX-2)
1. Install LTX-2 dependencies:
```bash
cd LTX-2
uv sync --frozen
source .venv/bin/activate
cd ..
```
2. Download model weights (see `LTX-2/README.md`).
3. Run the demo:
```bash
export CHECKPOINT_PATH=/path/to/ltx-2-19b-distilled.safetensors
export GEMMA_ROOT=/path/to/gemma-3-12b-it-qat-q4_0-unquantized
export SPATIAL_UPSAMPLER_PATH=/path/to/ltx-2-spatial-upscaler-x2-1.0.safetensors  # optional

demo/ltx_fifo_webrtc/run_gpu.sh --port 8080
```
If `SPATIAL_UPSAMPLER_PATH` is empty, the script automatically runs in one-stage mode.

## Optional CPU Denoiser
```bash
cd test_denoiser
make cpu
```
Then run the server with `--denoiser` and `--denoiser-bin` (see `demo/ltx_fifo_webrtc/README.md`).

## Documentation
- Demo flags and FIFO tuning: `demo/ltx_fifo_webrtc/README.md`
- Install and remote deploy notes (Italian): `demo/ltx_fifo_webrtc/INSTALL.md`
- LTX-2 models and pipelines: `LTX-2/README.md`

## Citation
If you use FIFO scheduling, see `CITATION.cff`.

## License
This repository is licensed under **AGPL-3.0** (see `LICENSE`).
`LTX-2/` has its own license (see `LTX-2/LICENSE`).
