#!/bin/bash
#===============================================================================
# DENOISE BATCH - Processamento multi-frame per video
# Ottimizzato per pipeline video (es: estrazione frame → denoise → ricomposizione)
#===============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_SCRIPT="${SCRIPT_DIR}/denoise_auto.sh"

# Colori
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

# Default
INPUT_DIR=""
OUTPUT_DIR=""
FRAME_PATTERN="frame_%04d.png"
GUIDE_FRAME=""
USE_GPU=false
RESOLUTION=""
WORKERS=1
FPS=30

show_help() {
    cat << EOF
${BOLD}DENOISE BATCH - Processamento video multi-frame${NC}

Uso: $0 [OPZIONI] -i <input_dir> -o <output_dir>

OPZIONI:
    -i, --input            Directory con frame input (rumorosi)
    -o, --output           Directory per frame output (denoised)
    -g, --guide            Frame guida singolo (default: primo frame)
    -p, --pattern          Pattern frame (default: frame_%04d.png)
    -r, --resolution       Forza risoluzione: 720p, 1080p, 4k
    -w, --workers          Numero di worker paralleli (default: 1)
    --gpu                  Usa GPU se disponibile
    --fps                  FPS target per stima tempo (default: 30)
    -h, --help             Mostra questo help

ESEMPI:
    # Processa tutti i frame in una directory
    $0 -i ./frames_noisy/ -o ./frames_denoised/

    # Usa frame specifico come guida per tutti
    $0 -i ./frames_noisy/ -o ./frames_denoised/ -g ./reference_clean.png

    # Parallel processing (4 worker)
    $0 -i ./frames_noisy/ -o ./frames_denoised/ -w 4

    # Forza 1080p ottimizzato
    $0 -i ./frames_noisy/ -o ./frames_denoised/ -r 1080p

NOTA: Lo script assume che i frame siano numerati sequenzialmente.
EOF
}

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_step() { echo -e "${CYAN}[STEP]${NC} ${BOLD}$1${NC}"; }

# Conta frame nella directory
count_frames() {
    local dir="$1"
    local pattern="$2"
    # Estrai estensione dal pattern
    ls -1 "$dir" | grep -E '\.(png|jpg|jpeg)$' | wc -l
}

# Estrae numero frame dal filename
get_frame_number() {
    local filename=$(basename "$1")
    echo "$filename" | grep -oE '[0-9]+' | tail -1
}

# Parsa argomenti
while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--input) INPUT_DIR="$2"; shift 2 ;;
        -o|--output) OUTPUT_DIR="$2"; shift 2 ;;
        -g|--guide) GUIDE_FRAME="$2"; shift 2 ;;
        -p|--pattern) FRAME_PATTERN="$2"; shift 2 ;;
        -r|--resolution) RESOLUTION="$2"; shift 2 ;;
        -w|--workers) WORKERS="$2"; shift 2 ;;
        --gpu) USE_GPU=true; shift ;;
        --fps) FPS="$2"; shift 2 ;;
        -h|--help) show_help; exit 0 ;;
        *) log_error "Opzione sconosciuta: $1"; show_help; exit 1 ;;
    esac
done

if [ -z "$INPUT_DIR" ] || [ -z "$OUTPUT_DIR" ]; then
    log_error "Specificare input e output directory!"
    show_help
    exit 1
fi

if [ ! -d "$INPUT_DIR" ]; then
    log_error "Directory input non trovata: $INPUT_DIR"
    exit 1
fi

# Crea output directory
mkdir -p "$OUTPUT_DIR"

# Trova frame guida
if [ -z "$GUIDE_FRAME" ]; then
    # Usa primo frame alfabetico come guida
    GUIDE_FRAME=$(ls -1 "$INPUT_DIR"/*.png "$INPUT_DIR"/*.jpg 2>/dev/null | head -1)
    if [ -z "$GUIDE_FRAME" ]; then
        log_error "Nessun frame trovato in $INPUT_DIR"
        exit 1
    fi
    log_info "Usando come guida: $(basename "$GUIDE_FRAME")"
fi

if [ ! -f "$GUIDE_FRAME" ]; then
    log_error "Frame guida non trovato: $GUIDE_FRAME"
    exit 1
fi

# Conta frame totali
TOTAL_FRAMES=$(count_frames "$INPUT_DIR" "$FRAME_PATTERN")
log_info "Trovati $TOTAL_FRAMES frame da processare"

if [ "$TOTAL_FRAMES" -eq 0 ]; then
    log_error "Nessun frame trovato!"
    exit 1
fi

# Stima tempo
echo ""
log_step "Stima Tempo"

# Leggi risoluzione primo frame
read W H <<< "$(python3 -c "from PIL import Image; img = Image.open('$GUIDE_FRAME'); print(img.size[0], img.size[1])" 2>/dev/null || echo "1920 1080")"
RES=$(echo "$W $H" | awk '{if ($1*$2 >= 8294400) print "4k"; else if ($1*$2 >= 2073600) print "1080p"; else print "720p"}')

# Stima ms per frame (basata su benchmark)
case "$RES" in
    "720p") MS_PER_FRAME=25 ;;
    "1080p") MS_PER_FRAME=60 ;;
    "4k") MS_PER_FRAME=240 ;;
    *) MS_PER_FRAME=50 ;;
esac

if [ "$USE_GPU" = true ]; then
    MS_PER_FRAME=$((MS_PER_FRAME / 10))
fi

TOTAL_MS=$((TOTAL_FRAMES * MS_PER_FRAME))
TOTAL_SEC=$((TOTAL_MS / 1000))
TOTAL_MIN=$((TOTAL_SEC / 60))

if [ "$WORKERS" -gt 1 ]; then
    TOTAL_MIN=$((TOTAL_MIN / WORKERS))
    log_info "Worker paralleli: $WORKERS"
fi

log_info "Risoluzione: ${W}x${H} ($RES)"
log_info "Tempo stimato: ~${TOTAL_MIN} minuti (${MS_PER_FRAME}ms/frame)"
log_info "Target FPS: $FPS"
echo ""

# Progress bar function
show_progress() {
    local current=$1
    local total=$2
    local width=50
    local percentage=$((current * 100 / total))
    local filled=$((width * current / total))
    local empty=$((width - filled))
    
    printf "\r["
    printf "%${filled}s" | tr ' ' '█'
    printf "%${empty}s" | tr ' ' '░'
    printf "] %3d%% (%d/%d)" "$percentage" "$current" "$total"
}

# Processa frame
log_step "Processamento Frame"
echo ""

PROCESSED=0
FAILED=0
START_TIME=$(date +%s)

if [ "$WORKERS" -eq 1 ]; then
    # Modalità sequenziale
    for frame in "$INPUT_DIR"/*.{png,jpg,jpeg} 2>/dev/null; do
        [ -f "$frame" ] || continue
        
        BASENAME=$(basename "$frame")
        OUTPUT_FRAME="$OUTPUT_DIR/$BASENAME"
        
        # Salta se già esiste
        if [ -f "$OUTPUT_FRAME" ]; then
            ((PROCESSED++))
            show_progress $PROCESSED $TOTAL_FRAMES
            continue
        fi
        
        if "$AUTO_SCRIPT" -i "$GUIDE_FRAME" -n "$frame" -o "$OUTPUT_FRAME" \
           ${RESOLUTION:+-r "$RESOLUTION"} \
           ${USE_GPU:+--gpu} \
           > /dev/null 2>&1; then
            ((PROCESSED++))
        else
            ((FAILED++))
            log_error "Fallito: $BASENAME"
        fi
        
        show_progress $PROCESSED $TOTAL_FRAMES
    done
else
    # Modalità parallela (usa xargs o parallel)
    log_info "Modalità parallela con $WORKERS worker"
    
    export AUTO_SCRIPT GUIDE_FRAME OUTPUT_DIR RESOLUTION USE_GPU
    export PROCESSED FAILED
    
    ls -1 "$INPUT_DIR"/*.{png,jpg,jpeg} 2>/dev/null | \
        xargs -P "$WORKERS" -I {} bash -c '
            frame="{}"
            BASENAME=$(basename "$frame")
            OUTPUT_FRAME="$OUTPUT_DIR/$BASENAME"
            
            [ -f "$OUTPUT_FRAME" ] && exit 0
            
            if "$AUTO_SCRIPT" -i "$GUIDE_FRAME" -n "$frame" -o "$OUTPUT_FRAME" \
               ${RESOLUTION:+-r "$RESOLUTION"} \
               ${USE_GPU:+--gpu} \
               > /dev/null 2>&1; then
                echo "OK"
            else
                echo "FAIL: $BASENAME" >&2
            fi
        '
    
    # Ricalcola progresso
    PROCESSED=$(count_frames "$OUTPUT_DIR")
fi

echo ""
echo ""

# Report finale
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
ELAPSED_MIN=$((ELAPSED / 60))

log_step "Report Finale"
log_success "Frame processati: $PROCESSED/$TOTAL_FRAMES"
if [ "$FAILED" -gt 0 ]; then
    log_warn "Frame falliti: $FAILED"
fi
log_info "Tempo impiegato: ${ELAPSED_MIN}m $(($ELAPSED % 60))s"

if [ "$PROCESSED" -gt 0 ]; then
    AVG_TIME=$((ELAPSED * 1000 / PROCESSED))
    AVG_FPS=$(echo "scale=1; 1000 / $AVG_TIME" | bc)
    log_info "Tempo medio/frame: ${AVG_TIME}ms"
    log_info "FPS medio: $AVG_FPS"
    
    RT_CHECK=$(python3 -c "print(1 if $AVG_FPS >= $FPS else 0)")
    if [ "$RT_CHECK" -eq 1 ]; then
        log_success "✓ Pipeline real-time capable @ ${FPS}fps"
    else
        log_warn "⚠ Pipeline non real-time (target: ${FPS}fps)"
    fi
fi

echo ""
log_success "Batch completato! 🎬"
log_info "Output in: $OUTPUT_DIR"
