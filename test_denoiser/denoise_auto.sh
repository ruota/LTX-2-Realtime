#!/bin/bash
#===============================================================================
# DENOISE AUTO - Script intelligente per denoising video AI
# Rileva automaticamente risoluzione e applica tuning ottimale
# Supporta: CPU (OpenMP) | GPU (CUDA - se disponibile)
#===============================================================================

set -e

# Colori per output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# Path
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DENOISER_CPU="${SCRIPT_DIR}/denoiser_fast"
DENOISER_GPU="${SCRIPT_DIR}/denoiser_cuda"  # Se implementato

# Parametri default
FRAME0=""
FRAMET=""
OUTPUT=""
USE_GPU=false
FORCE_RESOLUTION=""
VERBOSE=false
DRY_RUN=false

#===============================================================================
# FUNZIONI UTILITA
#===============================================================================

show_help() {
    cat << EOF
${BOLD}DENOISE AUTO - Denoising ottimizzato per video AI${NC}

Uso: $0 [OPZIONI] -i <frame0.png> -n <frame_noisy.png> -o <output.png>

OPZIONI:
    -i, --input-frame0     Primo frame (guida pulita)
    -n, --input-noisy      Frame corrente con rumore AI
    -o, --output           File output denoised
    -r, --resolution       Forza risoluzione: 720p, 1080p, 4k, 8k
    -g, --gpu              Usa implementazione GPU (CUDA) se disponibile
    -c, --cpu              Forza uso CPU (default)
    -v, --verbose          Output dettagliato
    -d, --dry-run          Mostra comando senza eseguire
    -h, --help             Mostra questo help

ESEMPI:
    # Auto-detect risoluzione e ottimizza
    $0 -i frame0.png -n frame_noisy.png -o output.png

    # Forza modalità 1080p ottimizzata
    $0 -i frame0.png -n frame_noisy.png -o output.png -r 1080p

    # Usa GPU se disponibile
    $0 -i frame0.png -n frame_noisy.png -o output.png -g

AUTORE: Script generato automaticamente dal benchmark
EOF
}

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "${CYAN}[STEP]${NC} ${BOLD}$1${NC}"
}

# Rileva dimensioni immagine
get_image_size() {
    local file="$1"
    if command -v identify &> /dev/null; then
        # ImageMagick
        identify -format "%w %h" "$file" 2>/dev/null
    elif command -v ffprobe &> /dev/null; then
        # FFmpeg
        ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$file" 2>/dev/null | tr 'x' ' '
    elif command -v python3 &> /dev/null; then
        # Python/PIL fallback
        python3 -c "from PIL import Image; img = Image.open('$file'); print(img.size[0], img.size[1])" 2>/dev/null
    else
        echo "0 0"
    fi
}

# Classifica risoluzione
classify_resolution() {
    local w=$1
    local h=$2
    local pixels=$((w * h))
    
    if [ $pixels -ge 33177600 ]; then  # 8K (7680×4320)
        echo "8k"
    elif [ $pixels -ge 8294400 ]; then  # 4K (3840×2160)
        echo "4k"
    elif [ $pixels -ge 2073600 ]; then  # 1080p (1920×1080)
        echo "1080p"
    elif [ $pixels -ge 921600 ]; then   # 720p (1280×720)
        echo "720p"
    else
        echo "sd"
    fi
}

# Stima tempo di elaborazione
estimate_time() {
    local resolution=$1
    local use_gpu=$2
    
    # Basato su benchmark (512×512 = 8ms su CPU)
    local cpu_factor=1.0
    if [ "$use_gpu" = true ]; then
        # GPU è ~10x più veloce (stima conservativa)
        cpu_factor=0.1
    fi
    
    python3 -c "
import sys
res = '$resolution'
factor = $cpu_factor
estimates = {'sd': 5, '720p': 25, '1080p': 60, '4k': 240, '8k': 960}
print(int(estimates.get(res, 50) * factor))
"
}

# Ottiene parametri ottimali basati su benchmark
denoiser_params() {
    local resolution=$1
    local use_gpu=$2
    local w=$3
    local h=$4
    
    # Parametri base (dal benchmark)
    local amount="0.95"
    local fast="1"
    local radius="5"
    local threads=$(nproc 2>/dev/null || echo "4")
    
    # Ottimizzazioni per risoluzione
    case "$resolution" in
        "sd")
            # Bassa risoluzione: massima qualità
            radius="6"
            amount="0.95"
            ;;
        "720p")
            # 720p: bilanciato per real-time @ 30fps
            radius="5"
            amount="0.92"
            ;;
        "1080p")
            # 1080p: ottimizzato per velocità
            if [ "$use_gpu" = false ]; then
                # Su CPU: riduci radius per mantenere real-time
                radius="4"
                amount="0.90"
            else
                # Su GPU: puoi permetterti più qualità
                radius="6"
                amount="0.95"
            fi
            ;;
        "4k")
            # 4K: molto aggressivo su CPU, normale su GPU
            if [ "$use_gpu" = false ]; then
                radius="3"
                amount="0.88"
                log_warn "4K su CPU sarà lento (~200-250ms). Considera --gpu"
            else
                radius="5"
                amount="0.92"
            fi
            ;;
        "8k")
            # 8K: richiede GPU obbligatoriamente
            if [ "$use_gpu" = false ]; then
                radius="3"
                amount="0.85"
                log_warn "8K su CPU sarà molto lento (~1s). GPU fortemente consigliata!"
            else
                radius="5"
                amount="0.90"
            fi
            ;;
    esac
    
    # Se c'è molto movimento tra frame, riduci amount per preservare dettagli
    # (questo richiederebbe analisi motion, per ora usiamo valore fisso)
    
    echo "--amount $amount --fast $fast --radius $radius"
}

# Verifica esistenza denoiser
check_denoiser() {
    local use_gpu=$1
    
    if [ "$use_gpu" = true ]; then
        if [ -f "$DENOISER_GPU" ]; then
            echo "$DENOISER_GPU"
            return 0
        else
            log_warn "Denoiser GPU non trovato: $DENOISER_GPU"
            log_info "Fallback a versione CPU"
            USE_GPU=false
        fi
    fi
    
    if [ -f "$DENOISER_CPU" ]; then
        echo "$DENOISER_CPU"
        return 0
    else
        log_error "Denoiser CPU non trovato: $DENOISER_CPU"
        log_info "Compila prima il denoiser: g++ -O3 -fopenmp -march=native denoiser_fast.cpp -o denoiser_fast"
        exit 1
    fi
}

#===============================================================================
# PARSING ARGOMENTI
#===============================================================================

while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--input-frame0)
            FRAME0="$2"
            shift 2
            ;;
        -n|--input-noisy)
            FRAMET="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT="$2"
            shift 2
            ;;
        -r|--resolution)
            FORCE_RESOLUTION="$2"
            shift 2
            ;;
        -g|--gpu)
            USE_GPU=true
            shift
            ;;
        -c|--cpu)
            USE_GPU=false
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -d|--dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            log_error "Opzione sconosciuta: $1"
            show_help
            exit 1
            ;;
    esac
done

#===============================================================================
# VALIDAZIONE
#===============================================================================

if [ -z "$FRAME0" ] || [ -z "$FRAMET" ] || [ -z "$OUTPUT" ]; then
    log_error "Parametri mancanti!"
    show_help
    exit 1
fi

if [ ! -f "$FRAME0" ]; then
    log_error "File non trovato: $FRAME0"
    exit 1
fi

if [ ! -f "$FRAMET" ]; then
    log_error "File non trovato: $FRAMET"
    exit 1
fi

#===============================================================================
# MAIN
#===============================================================================

echo ""
echo -e "${BOLD}╔════════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}║           DENOISE AUTO - Video AI Denoiser                     ║${NC}"
echo -e "${BOLD}╚════════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Step 1: Rileva risoluzione
log_step "Analisi Input"
log_info "Frame 0 (guida): $FRAME0"
log_info "Frame T (noisy): $FRAMET"

read W H <<< "$(get_image_size "$FRAMET")"
if [ "$W" -eq 0 ] || [ "$H" -eq 0 ]; then
    log_warn "Impossibile rilevare risoluzione, uso default 1080p"
    W=1920
    H=1080
fi

RESOLUTION=$(classify_resolution $W $H)
if [ -n "$FORCE_RESOLUTION" ]; then
    log_info "Risoluzione rilevata: ${W}x${H} (${RESOLUTION})"
    log_info "Forzata risoluzione: $FORCE_RESOLUTION"
    RESOLUTION="$FORCE_RESOLUTION"
else
    log_info "Risoluzione: ${BOLD}${W}x${H}${NC} (${RESOLUTION})"
fi

# Step 2: Seleziona backend
log_step "Selezione Backend"
DENOISER_BIN=$(check_denoiser "$USE_GPU")
if [ "$USE_GPU" = true ] && [ "$DENOISER_BIN" = "$DENOISER_GPU" ]; then
    log_success "Usando: ${BOLD}GPU (CUDA)${NC}"
    log_info "Denoiser: $DENOISER_BIN"
elif [ "$USE_GPU" = true ]; then
    log_warn "GPU richiesta ma non disponibile, uso CPU"
    log_info "Denoiser: $DENOISER_BIN"
else
    log_success "Usando: ${BOLD}CPU (OpenMP)${NC}"
    log_info "Denoiser: $DENOISER_BIN"
    log_info "Threads: $(nproc 2>/dev/null || echo 'N/A')"
fi

# Step 3: Calcola parametri ottimali
log_step "Calcolo Parametri Ottimali"
PARAMS=$(denoiser_params "$RESOLUTION" "$USE_GPU" "$W" "$H")
log_info "Parametri: ${BOLD}$PARAMS${NC}"

# Stima tempo
EST_TIME=$(estimate_time "$RESOLUTION" "$USE_GPU")
log_info "Tempo stimato: ~${EST_TIME}ms (${BOLD}$(echo "1000/$EST_TIME" | bc) fps${NC})"

# Step 4: Esegui denoising
log_step "Denoising in corso..."
CMD="$DENOISER_BIN $FRAME0 $FRAMET $OUTPUT $PARAMS"

if [ "$VERBOSE" = true ] || [ "$DRY_RUN" = true ]; then
    echo ""
    echo -e "${CYAN}Comando:${NC}"
    echo "  $CMD"
    echo ""
fi

if [ "$DRY_RUN" = true ]; then
    log_info "Dry-run: comando non eseguito"
    exit 0
fi

# Esegui con timing
START_TIME=$(date +%s%N)
if $CMD 2>&1; then
    END_TIME=$(date +%s%N)
    ELAPSED_MS=$(( (END_TIME - START_TIME) / 1000000 ))
    
    echo ""
    log_success "Denoising completato!"
    log_info "Output: $OUTPUT"
    log_info "Tempo reale: ${BOLD}${ELAPSED_MS}ms${NC}"
    
    # Calcola FPS effettivi
    if [ $ELAPSED_MS -gt 0 ]; then
        FPS=$(python3 -c "print(f'{1000.0/$ELAPSED_MS:.1f}')")
        log_info "FPS effettivi: ${BOLD}$FPS${NC}"
        
        # Verifica se è real-time capable
        RT_CHECK=$(python3 -c "print(1 if 1000.0/$ELAPSED_MS >= 30 else 0)")
        if [ "$RT_CHECK" -eq 1 ]; then
            log_success "✓ Real-time capable @ 30fps"
        else
            RT_CINEMA=$(python3 -c "print(1 if 1000.0/$ELAPSED_MS >= 24 else 0)")
            if [ "$RT_CINEMA" -eq 1 ]; then
                log_warn "⚠ Real-time @ 24fps (cinematografico)"
            else
                log_warn "✗ Non real-time (target: 30fps)"
            fi
        fi
    fi
    
    # Info file output
    if [ -f "$OUTPUT" ]; then
        SIZE=$(stat -f%z "$OUTPUT" 2>/dev/null || stat -c%s "$OUTPUT" 2>/dev/null || echo "0")
        SIZE_KB=$((SIZE / 1024))
        log_info "Dimensione output: ${SIZE_KB}KB"
    fi
    
    echo ""
    log_success "Fatto! 🎉"
    exit 0
else
    echo ""
    log_error "Denoising fallito!"
    exit 1
fi
