#!/usr/bin/env bash
#
#  slurm_step_AER.sh  –  Generic single-step SBATCH wrapper for AERRTml process
#
#  Same logic as DUSTR/execution_B/slurm_step.sh, with AERRTml names.
#
#  This script is NOT submitted directly by the user.
#  It is submitted by the coordinator: run_slurm_AER_*.sh
#
#  Arguments passed by the coordinator via SBATCH --export:
#    AER_SCRIPT   – path to the Python (or R) script to run
#    AER_PROFILE  – profile name (passed as -p to Python, --profile to R)
#    AER_CONDA    – conda env name  (dustr_gpu_3.11)
#    AER_LANG     – "python" | "Rscript"
#    AER_OUTDIR   – directory for per-script output txt log
#    AER_TIMEOUT  – timeout in seconds (from --time; lowered below if
#                   Slurm granted a shorter limit because of --time-min)
#
#  SBATCH resource directives are set by the coordinator at submit time
#  with --nodes, --ntasks, --cpus-per-task, --gres, --time, --time-min, --partition
#  so this wrapper stays generic.
#

##  ── Slurm environment info  --------------------------------------------------
echo ""
echo "===================================================================="
echo "  SLURM_JOB_ID   : $SLURM_JOB_ID"
echo "  SLURM_JOB_NAME : $SLURM_JOB_NAME"
echo "  Node           : $(hostname)"
echo "  Started        : $(date)"
echo "  Script         : $AER_SCRIPT"
echo "  Profile        : $AER_PROFILE"
echo "  Conda env      : $AER_CONDA ($AER_LANG)"
echo "  CPUs per task  : ${SLURM_CPUS_PER_TASK:-n/a}   CPUs on node: ${SLURM_CPUS_ON_NODE:-n/a}"
echo "===================================================================="
echo ""

##  ── Fail fast on missing arguments  -----------------------------------------
: "${AER_SCRIPT:?  ERROR: AER_SCRIPT not set}"
: "${AER_PROFILE:? ERROR: AER_PROFILE not set}"
: "${AER_CONDA:?   ERROR: AER_CONDA not set}"
: "${AER_LANG:?    ERROR: AER_LANG not set}"
: "${AER_OUTDIR:?  ERROR: AER_OUTDIR not set}"
: "${AER_TIMEOUT:? ERROR: AER_TIMEOUT not set}"

mkdir -p "$AER_OUTDIR"

##  ── Fail-safe: the script must exist on the node  ----------------------------
##  The job runs in the submit directory ($PROJECT), relative paths are resolved there
if [[ ! -f "$AER_SCRIPT" ]]; then
    echo "ERROR: script not found: $AER_SCRIPT  (working dir: $(pwd))"
    exit 1
fi

##  ── Real time limit of this job  (--time-min)  ------------------------------
##  The coordinator sends --time-min, so Slurm may have started this job with a
##  limit SHORTER than the --time used to compute AER_TIMEOUT.  If so, Slurm
##  would kill the job before the internal timeout fires (no clean exit, no
##  TIMEOUT message).  Read the limit the job really got and keep the same
##  5 min (300 s) margin the coordinator uses.
##  squeue %l formats:  MM:SS | HH:MM:SS | D-HH:MM:SS | UNLIMITED
limit_to_seconds() {
    local lim="$1"  d=0  h=0  m=0  s=0
    [[ "$lim" == *-* ]] && { d="${lim%%-*}" ; lim="${lim#*-}" ; }
    IFS=: read -r -a parts <<< "$lim"
    case ${#parts[@]} in
        3) h=${parts[0]} ; m=${parts[1]} ; s=${parts[2]} ;;
        2) m=${parts[0]} ; s=${parts[1]} ;;
        1) m=${parts[0]} ;;
    esac
    echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}

GRANTED_LIMIT="$(squeue -h -j "$SLURM_JOB_ID" -o "%l" 2>/dev/null | head -1 | tr -d ' ')"

if [[ -z "$GRANTED_LIMIT" ]]; then
    ##  Not a stop: without the value the job runs with the requested timeout
    echo "WARNING: could not read the time limit of job $SLURM_JOB_ID, keeping AER_TIMEOUT=${AER_TIMEOUT}s"
elif [[ "$GRANTED_LIMIT" == "UNLIMITED" ]]; then
    echo "Time limit     : UNLIMITED, keeping AER_TIMEOUT=${AER_TIMEOUT}s"
else
    GRANTED_TIMEOUT=$(( $(limit_to_seconds "$GRANTED_LIMIT") - 300 ))
    echo "Time limit     : $GRANTED_LIMIT granted by Slurm  ->  ${GRANTED_TIMEOUT}s usable"
    ##  Fail-safe: a limit of 5 min or less leaves no time for the script
    if [[ $GRANTED_TIMEOUT -le 0 ]]; then
        echo "ERROR: granted time limit $GRANTED_LIMIT is too short (5 min margin)"
        exit 1
    fi
    if [[ $GRANTED_TIMEOUT -lt $AER_TIMEOUT ]]; then
        echo "NOTE: job started with less than its requested walltime (--time-min),"
        echo "      internal timeout lowered from ${AER_TIMEOUT}s to ${GRANTED_TIMEOUT}s"
        AER_TIMEOUT=$GRANTED_TIMEOUT
    fi
fi
echo ""

##  ── Conda init  --------------------------------------------------------------
CONDA_INIT="$HOME/miniconda3/etc/profile.d/conda.sh"
if [[ ! -f "$CONDA_INIT" ]]; then
    echo "ERROR: conda init not found at $CONDA_INIT"
    exit 1
fi
source "$CONDA_INIT"

##  ── Build the run command  ---------------------------------------------------
##  Compose: conda run -n <env> --live-stream <lang> <script> -p <profile>
##  For R scripts the flag is --profile instead of -p
if [[ "$AER_LANG" == "Rscript" ]]; then
    PROFILE_FLAG="--profile"
    EXT=".R"
else
    PROFILE_FLAG="-p"
    EXT=".py"
fi

RUNNER="conda run -n $AER_CONDA --live-stream $AER_LANG"

OUTFL="$AER_OUTDIR/$(date +'%F_%T')_$(hostname)_$(basename "$AER_SCRIPT" "$EXT").txt"

echo "RUNNING: timeout $AER_TIMEOUT $RUNNER $AER_SCRIPT $PROFILE_FLAG $AER_PROFILE"
echo "OUTPUT:  $OUTFL"
echo ""

##  python immediate output
export PYTHONUNBUFFERED=1

##  ── Execute  -----------------------------------------------------------------
timeout "$AER_TIMEOUT" $RUNNER "$AER_SCRIPT" $PROFILE_FLAG "$AER_PROFILE" 2>&1 | tee "$OUTFL"
##  Exit code of the script (first command of the pipe), NOT of tee: "$?" after a
##  pipe is the exit code of tee, which is always 0, so a failed script would end
##  COMPLETED and release its afterok dependents.
EXIT_CODE=${PIPESTATUS[0]}

##  ── Report exit  -------------------------------------------------------------
echo ""
if [[ $EXIT_CODE -eq 124 ]]; then
    echo "TIMEOUT: $(basename "$AER_SCRIPT") exceeded ${AER_TIMEOUT}s"
    exit 124
elif [[ $EXIT_CODE -ne 0 ]]; then
    echo "FAILED:  $(basename "$AER_SCRIPT") exit code $EXIT_CODE"
    exit $EXIT_CODE
else
    echo "OK:      $(basename "$AER_SCRIPT") finished at $(date)"
    exit 0
fi
