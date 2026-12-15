#!/usr/bin/env bash
# ==============================================================================
# Run deep_portfolios experiments remotely on Google Colab using Colab CLI.
# ==============================================================================
set -euo pipefail

GPU="L4"
TPU=""
USE_CPU=false
SESSION="deep-portfolios"
EXPERIMENT="mlp"  # 'mlp' or 'attention'
SEED=42
KEEP_SESSION=false
DOWNLOAD_RESULTS=true
STOP_ONLY=false
STATUS_ONLY=false
URL_ONLY=false
VERBOSE=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run deep_portfolios experiments remotely on Google Colab via the colab CLI.

Options:
  -e, --experiment <mlp|attention>  Experiment to run (default: mlp)
      --seed <INTEGER>              Random seed (default: 42)
  -g, --gpu <GPU>                   GPU accelerator (e.g. L4, T4, A100)
      --tpu <TPU>                   TPU accelerator (e.g. v5e1, v6e1)
      --cpu                         Run on CPU runtime instead of GPU/TPU
  -s, --session <NAME>              Colab session name (default: deep-portfolios)
  -k, --keep                        Keep the session running after execution (default: false)
  -v, --verbose                     Enable extended debug logging from Colab CLI (default: false)
      --no-download                 Skip downloading results archive after execution
      --status                      Check status of the session and exit
      --url                         Display the browser URL to attach to the session and exit
      --stop                        Stop the remote session and exit
  -h, --help                        Show this help message and exit

Examples:
  $(basename "$0") --gpu L4 --experiment mlp
  $(basename "$0") --tpu v5e1 --experiment mlp
  $(basename "$0") --cpu --experiment mlp
  $(basename "$0") --gpu L4 --experiment attention --seed 123
  $(basename "$0") -v --gpu L4 --experiment mlp
  $(basename "$0") --status
  $(basename "$0") --stop
EOF
}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        -e|--experiment)
            EXPERIMENT="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        -g|--gpu)
            GPU="$2"
            TPU=""
            USE_CPU=false
            shift 2
            ;;
        --tpu)
            TPU="$2"
            GPU=""
            USE_CPU=false
            shift 2
            ;;
        --cpu)
            USE_CPU=true
            GPU=""
            TPU=""
            shift
            ;;
        -s|--session)
            SESSION="$2"
            shift 2
            ;;
        -k|--keep)
            KEEP_SESSION=true
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        --no-download)
            DOWNLOAD_RESULTS=false
            shift
            ;;
        --status)
            STATUS_ONLY=true
            shift
            ;;
        --url)
            URL_ONLY=true
            shift
            ;;
        --stop)
            STOP_ONLY=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ ! "$SEED" =~ ^-?[0-9]+$ ]]; then
    echo "Error: --seed must be an integer." >&2
    exit 2
fi

# Ensure colab CLI is available
if ! command -v colab >/dev/null 2>&1; then
    echo "Error: 'colab' CLI is not found in PATH." >&2
    echo "Install it via 'pip install google-colab-cli' or activate the appropriate conda environment." >&2
    exit 1
fi

# Quick actions
if [[ "$STOP_ONLY" == true ]]; then
    echo "Stopping Colab session '$SESSION'..."
    colab stop -s "$SESSION"
    exit 0
fi

if [[ "$STATUS_ONLY" == true ]]; then
    colab status -s "$SESSION"
    exit 0
fi

if [[ "$URL_ONLY" == true ]]; then
    colab url -s "$SESSION"
    exit 0
fi

# Validate experiment
if [[ "$EXPERIMENT" != "mlp" && "$EXPERIMENT" != "attention" ]]; then
    echo "Error: Unknown experiment '$EXPERIMENT'. Supported: 'mlp', 'attention'." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMP_ARCHIVE="/tmp/deep_portfolios_$(date +%s).tar.gz"

# Event timing trackers
TOTAL_START=$(date +%s)
STEP_NAMES=()
STEP_DURATIONS=()

record_step() {
    local name="$1"
    local duration="$2"
    STEP_NAMES+=("$name")
    STEP_DURATIONS+=("$duration")
}

cleanup() {
    rm -f "$TEMP_ARCHIVE"
    if [[ "$KEEP_SESSION" == false ]]; then
        echo -e "\nStopping session '$SESSION' to conserve compute units..."
        colab stop -s "$SESSION" 2>/dev/null || true
    else
        echo -e "\nSession '$SESSION' is still running. Stop it when finished: colab stop -s $SESSION"
    fi
}
trap cleanup EXIT

echo "=== [$(date +'%T')] 1. Checking Colab account and active sessions ==="
T0=$(date +%s)
colab usage || true

SESSION_EXISTS=false
if colab sessions 2>/dev/null | grep -q "$SESSION"; then
    SESSION_EXISTS=true
    echo "Existing session '$SESSION' detected. Reusing..."
fi
T1=$(date +%s)
record_step "Auth & session check" "$((T1 - T0))"

if [[ "$SESSION_EXISTS" == false ]]; then
    NEW_ARGS=("-s" "$SESSION")
    TARGET_LABEL="CPU"
    if [[ -n "$GPU" ]]; then
        NEW_ARGS+=("--gpu" "$GPU")
        TARGET_LABEL="GPU: $GPU"
    elif [[ -n "$TPU" ]]; then
        NEW_ARGS+=("--tpu" "$TPU")
        TARGET_LABEL="TPU: $TPU"
    else
        TARGET_LABEL="CPU"
    fi

    echo -e "\n=== [$(date +'%T')] 2. Provisioning new session '$SESSION' ($TARGET_LABEL) ==="
    T0=$(date +%s)
    COLAB_NEW_CMD=("colab")
    if [[ "$VERBOSE" == true ]]; then
        COLAB_NEW_CMD+=("--logtostderr")
    fi
    COLAB_NEW_CMD+=("new" "${NEW_ARGS[@]}")
    "${COLAB_NEW_CMD[@]}"
    T1=$(date +%s)
    PROV_TIME=$((T1 - T0))
    echo "--> Provisioning completed in ${PROV_TIME}s."
    record_step "VM provisioning ($TARGET_LABEL)" "$PROV_TIME"
else
    record_step "VM provisioning (reused)" "0"
fi

echo -e "\n=== [$(date +'%T')] 3. Verifying hardware environment ==="
T0=$(date +%s)
if [[ -n "$GPU" ]]; then
    echo "!nvidia-smi" | colab exec --timeout 0 -s "$SESSION"
else
    echo "import torch, platform; print(f'Device: {torch.cuda.is_available() and \"CUDA\" or \"CPU\"}, Cores: {platform.processor()}')" | colab exec --timeout 0 -s "$SESSION"
fi
T1=$(date +%s)
record_step "Hardware verification" "$((T1 - T0))"

echo -e "\n=== [$(date +'%T')] 4. Packaging and uploading local workspace ==="
T0=$(date +%s)
cd "$REPO_ROOT"
tar -czf "$TEMP_ARCHIVE" \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='results' \
    code notebooks README.md

echo "Uploading $TEMP_ARCHIVE to /content/deep_portfolios.tar.gz..."
colab upload -s "$SESSION" "$TEMP_ARCHIVE" "/content/deep_portfolios.tar.gz"

echo "Unpacking workspace on Colab VM..."
echo "!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios" | colab exec --timeout 0 -s "$SESSION"
T1=$(date +%s)
UPLOAD_TIME=$((T1 - T0))
echo "--> Workspace upload & unpack completed in ${UPLOAD_TIME}s."
record_step "Workspace sync & unpack" "$UPLOAD_TIME"

echo -e "\n=== [$(date +'%T')] 5. Running experiment: $EXPERIMENT ==="
T0=$(date +%s)
SCRIPT_PATH="code/run_${EXPERIMENT}.py"
ENV_PREFIX=""
if [[ -n "$TPU" ]]; then
    ENV_PREFIX="DEVICE=tpu "
    echo "Ensuring torch_tpu is available on the VM..."
    echo "!python -c 'import torch_tpu' 2>/dev/null || pip install -q torch_tpu" | colab exec --timeout 0 -s "$SESSION"
elif [[ "$USE_CPU" == true ]]; then
    ENV_PREFIX="DEVICE=cpu "
fi
echo "!cd /content/deep_portfolios && ${ENV_PREFIX}python $SCRIPT_PATH --seed $SEED" | colab exec --timeout 0 -s "$SESSION"
T1=$(date +%s)
EXEC_TIME=$((T1 - T0))
echo "--> Experiment execution completed in ${EXEC_TIME}s."
record_step "Experiment execution ($EXPERIMENT)" "$EXEC_TIME"

if [[ "$DOWNLOAD_RESULTS" == true ]]; then
    echo -e "\n=== [$(date +'%T')] 6. Archiving and downloading results & session log ==="
    T0=$(date +%s)
    REMOTE_ZIP="/content/results_${EXPERIMENT}_seed${SEED}_$(date +%Y%m%d_%H%M%S).zip"
    LOCAL_EXPERIMENTS="$REPO_ROOT/experiments"
    mkdir -p "$LOCAL_EXPERIMENTS"

    echo "!cd /content/deep_portfolios && zip -r $REMOTE_ZIP results/" | colab exec --timeout 0 -s "$SESSION"
    LOCAL_ZIP="$LOCAL_EXPERIMENTS/$(basename "$REMOTE_ZIP")"
    echo "Downloading results to $LOCAL_ZIP..."
    colab download -s "$SESSION" "$REMOTE_ZIP" "$LOCAL_ZIP"

    LOCAL_RESULTS_DIR="$LOCAL_EXPERIMENTS/$(basename "$LOCAL_ZIP" .zip)"
    mkdir -p "$LOCAL_RESULTS_DIR"
    echo "Extracting downloaded results into $LOCAL_RESULTS_DIR..."
    unzip -q -o "$LOCAL_ZIP" -d "$LOCAL_RESULTS_DIR"

    # Export Colab's native session event history
    LOG_FILE="$LOCAL_EXPERIMENTS/colab_${EXPERIMENT}_session_log.md"
    echo "Exporting Colab session event log to $LOG_FILE..."
    colab log -s "$SESSION" -o "$LOG_FILE" 2>/dev/null || true

    T1=$(date +%s)
    DOWNLOAD_TIME=$((T1 - T0))
    echo "--> Results download & extraction completed in ${DOWNLOAD_TIME}s."
    record_step "Download & log export" "$DOWNLOAD_TIME"
fi

TOTAL_END=$(date +%s)
TOTAL_DURATION=$((TOTAL_END - TOTAL_START))

echo -e "\n========================================================"
echo "                   EXECUTION TIMING SUMMARY             "
echo "========================================================"
for i in "${!STEP_NAMES[@]}"; do
    printf "%-35s : %4ds\n" "${STEP_NAMES[$i]}" "${STEP_DURATIONS[$i]}"
done
echo "--------------------------------------------------------"
printf "%-35s : %4ds (~%dm %ds)\n" "Total elapsed time" "$TOTAL_DURATION" "$((TOTAL_DURATION / 60))" "$((TOTAL_DURATION % 60))"
echo "========================================================"
