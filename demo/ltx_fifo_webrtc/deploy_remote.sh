#!/usr/bin/env bash
set -euo pipefail

HOST=""
PORT="22"
USER_NAME="${USER:-}"
KEY=""
DEST="/workspace/FIFO-Diffusion_public"
WITH_LTX=0
WITH_DENOISER=0
DELETE=0
PYTHON_BIN="python3"
INSTALL_TORCH=1
TORCH_VERSION="2.9.1+cu128"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"

usage() {
  cat <<EOF
Usage: $0 --host <ip> [--port 22] [--user <user>] [--key <ssh_key>] [--dest /workspace/FIFO-Diffusion_public]
          [--python python3] [--no-torch] [--torch-version 2.9.1+cu128]
          [--torch-index-url https://download.pytorch.org/whl/cu128]
          [--with-ltx] [--with-denoiser] [--delete]

Examples:
  $0 --host 10.0.0.12 --port 22 --user ubuntu --key ~/.ssh/id_rsa --with-ltx --with-denoiser
  $0 --host 10.0.0.12 --user ubuntu --python python3.12 --torch-version 2.9.1+cu128

Notes:
- Copies the current repo to the remote host via rsync.
- Creates a venv and installs demo requirements.
- Installs torch from the specified PyTorch index unless --no-torch is set.
- Optional: runs LTX-2 deps via uv (if installed) and builds the CPU denoiser.
- Use --delete to remove remote files not present locally (be careful).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --user) USER_NAME="$2"; shift 2;;
    --key) KEY="$2"; shift 2;;
    --dest) DEST="$2"; shift 2;;
    --python) PYTHON_BIN="$2"; shift 2;;
    --no-torch) INSTALL_TORCH=0; shift;;
    --torch-version) TORCH_VERSION="$2"; shift 2;;
    --torch-index-url) TORCH_INDEX_URL="$2"; shift 2;;
    --with-ltx) WITH_LTX=1; shift;;
    --with-denoiser) WITH_DENOISER=1; shift;;
    --delete) DELETE=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1"; usage; exit 1;;
  esac
done

if [[ -z "$HOST" ]]; then
  echo "Missing --host"
  usage
  exit 1
fi

if [[ -z "$USER_NAME" ]]; then
  echo "Missing --user (or set USER env var)"
  exit 1
fi

SSH_OPTS=( -p "$PORT" )
if [[ -n "$KEY" ]]; then
  SSH_OPTS+=( -i "$KEY" )
fi

RSYNC_OPTS=( -az --progress )
if [[ "$DELETE" -eq 1 ]]; then
  RSYNC_OPTS+=( --delete )
fi

# Exclude heavy artifacts and caches
RSYNC_OPTS+=(
  --exclude .git
  --exclude .venv
  --exclude __pycache__
  --exclude '*.safetensors'
  --exclude '*.ckpt'
  --exclude '*.pt'
  --exclude '*.bin'
  --exclude '*.mp4'
  --exclude '*.gif'
  --exclude '*.zip'
  --exclude '*.tar'
  --exclude '*.tar.gz'
  --exclude 'results'
  --exclude 'cache'
  --exclude 'outputs'
  --exclude 'tmp'
  --exclude 'test_denoiser/*.png'
  --exclude 'test_denoiser/*.jpg'
  --exclude 'test_denoiser/*.mp4'
)

REMOTE="$USER_NAME@$HOST"

echo "==> Creating destination on remote: $DEST"
ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p '$DEST'"

echo "==> Syncing repo to remote..."
rsync "${RSYNC_OPTS[@]}" -e "ssh ${SSH_OPTS[*]}" ./ "$REMOTE:$DEST/"

echo "==> Setting up venv and installing demo requirements"
ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc 'cd "$DEST" && "$PYTHON_BIN" -m venv .venv && source .venv/bin/activate && pip install -U pip setuptools wheel'"

if [[ "$INSTALL_TORCH" -eq 1 ]]; then
  echo "==> Installing torch $TORCH_VERSION from $TORCH_INDEX_URL"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc 'cd "$DEST" && source .venv/bin/activate && pip install --index-url "$TORCH_INDEX_URL" "torch==${TORCH_VERSION}"'"
else
  echo "==> Skipping torch install (--no-torch)"
fi

ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc 'cd "$DEST" && source .venv/bin/activate && pip install -r demo/ltx_fifo_webrtc/requirements.txt'"

if [[ "$WITH_LTX" -eq 1 ]]; then
  echo "==> Installing LTX-2 deps via uv (if available)"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc 'cd "$DEST/LTX-2" && if command -v uv >/dev/null 2>&1; then uv sync --frozen; else echo "uv not found; install deps manually per LTX-2/README.md"; fi'"
fi

if [[ "$WITH_DENOISER" -eq 1 ]]; then
  echo "==> Building CPU denoiser"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc 'cd "$DEST/test_denoiser" && make cpu'"
fi

echo "==> Done. Remote path: $DEST"
