# Installazione su un'altra macchina

Questa guida copre:
- **Simulazione** (senza GPU, senza modelli)
- **GPU reale** (con modelli LTX‑2)
- **Denoiser CPU opzionale**

---

## 1) Prerequisiti

### Minimi
- Linux consigliato
- Python 3.10+
- Git

### GPU (solo per modalità reale)
- GPU NVIDIA + driver aggiornati
- CUDA toolkit compatibile con la tua versione di `torch`

---

## 2) Clona il repo

```bash
git clone <URL_DEL_TUO_REPO>
cd FIFO-Diffusion_public
```

---

## 3) Ambiente Python

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r demo/ltx_fifo_webrtc/requirements.txt
```

---

## 4) Modalità simulata (no GPU, no torch)

```bash
demo/ltx_fifo_webrtc/run_sim.sh
```

Apri: `http://localhost:8080`

---

## 5) Modalità GPU reale (LTX‑2)

### 5.1 Installa dipendenze LTX‑2

```bash
cd LTX-2
uv sync --frozen
source .venv/bin/activate
```

Se non usi `uv`, installa manualmente con `pip` (torch, transformers, ecc.).

### 5.2 Scarica modelli

Da HuggingFace:
- `ltx-2-19b-distilled-fp8.safetensors`
- `ltx-2-spatial-upscaler-x2-1.0.safetensors` (opzionale)
- Gemma root (`gemma-3-12b-it-qat-q4_0-unquantized`)

### 5.3 Avvio

```bash
export CHECKPOINT_PATH=/path/to/ltx-2-19b-distilled-fp8.safetensors
export GEMMA_ROOT=/path/to/gemma-3-12b-it-qat-q4_0-unquantized
export SPATIAL_UPSAMPLER_PATH=/path/to/ltx-2-spatial-upscaler-x2-1.0.safetensors

demo/ltx_fifo_webrtc/run_gpu.sh
```

Apri: `http://localhost:8080`

---

## 6) Denoiser CPU opzionale (bloccante)

### 6.1 Compila

```bash
cd test_denoiser
make cpu
```

### 6.2 Avvio con denoiser

```bash
python demo/ltx_fifo_webrtc/server.py \
  --checkpoint-path /path/to/ltx-2-19b-distilled-fp8.safetensors \
  --gemma-root /path/to/gemma-3-12b-it-qat-q4_0-unquantized \
  --denoiser \
  --denoiser-bin ./test_denoiser/denoiser_fast
```

Il denoiser usa la configurazione **generica consigliata**:
`--amount 0.95 --fast 1 --radius 5`

---

## 7) Note utili

- Se vuoi più velocità, prova `--one-stage`.
- Per stabilità memoria GPU: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Per H100: installa Flash Attention 3 (consigliato).

---

Se vuoi, posso aggiungere uno script `install.sh` o un Dockerfile.

---

## Deploy remoto (script unico)

Se vuoi installare **da questa macchina** su un altro host GPU, usa:

```bash
./demo/ltx_fifo_webrtc/deploy_remote.sh \
  --host <IP> \
  --port 22 \
  --user <USER> \
  --key ~/.ssh/id_rsa \
  --dest /workspace/FIFO-Diffusion_public \
  --with-ltx \
  --with-denoiser
```

Note:
- Copia il repo via `rsync` (esclude modelli e file pesanti).
- Crea `.venv` e installa i requirements del demo.
- `--with-ltx` lancia `uv sync` se `uv` è presente sull’host remoto.
- `--with-denoiser` compila `denoiser_fast`.
- Se vuoi forzare pulizia remoto: aggiungi `--delete` (attenzione: rimuove file non presenti localmente).
