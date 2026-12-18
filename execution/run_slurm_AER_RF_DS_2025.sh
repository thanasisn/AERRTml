#!/usr/bin/env bash
#
#  run_slurm_AER_RF_DS_2025.sh
#
#  Slurm coordinator for AERRTml process  –  profile hpc_AER_RF_DS_2025
#
#  Same structure as DUSTR/execution_B/run_slurm_*.sh, with the AERRTml steps
#  of execution/run_hpc_AER_RF_DS_2025.sh.
#
#  Run this script on the LOGIN NODE.
#  Uncomment the steps you want to submit.  Each runs as an independent Slurm job.
#
#  ── QUICK GUIDE ──────────────────────────────────────────────────────────────
#
#  To change partition / resources for a step, edit the PART_ / NCPU_ / NGPU_ /
#  MEM_ / TIME_ line just above its submit_job call.  When more than one line is
#  uncommented, the LAST one wins (same as in DUSTR).
#
#  Partitions on this cluster:
#    interactive  n01      max 4 h    immediate start, good for watching output
#    compute      n03–n11  max 48 h   CPU batch work
#    gpu          n02      max 48 h   GPU work  (--gpus=1 or =2)
#
#  WHOLE-NODE JOBS:  set NCPU_<step>="all" to request a complete node.
#  submit_job then uses --exclusive (and no --cpus-per-task), so Slurm gives
#  the job every CPU of whichever node it lands on.  Pair it with
#  MEM_<step>="0" (= all memory of the node).  The job waits for an empty node.
#
#  CHAINING:  by default (CHAIN=yes) every submitted step carries a Slurm
#  dependency on its upstream steps (the  after ...  argument of each
#  submit_job call).  Upstream steps that are commented out are skipped, so any
#  step can still be run on its own.  With CHAIN=no all jobs are independent:
#
#      CHAIN=no bash execution/run_slurm_AER_RF_DS_2025.sh
#
#  DEP_TYPE=afterok (default) starts a step only if its upstream steps finished
#  OK; a failed upstream step cancels the waiting steps (kill-on-invalid-dep).
#
#  TIME-MIN:  every submit also sends  --time-min=$TIME_MIN  (default 00:30:00).
#  Slurm may then start a job earlier (backfill) with a time limit anywhere
#  between TIME_MIN and TIME_<step>.  slurm_step_AER.sh reads the limit the job
#  really got and shortens its internal timeout to match.
#  Change it with   TIME_MIN=01:00:00 bash execution/<this script>
#  Disable it with  TIME_MIN= bash execution/<this script>   (only --time is sent)
#
#  GIT COMMIT:  COMMIT=yes commits the .py / .sh / profile files before the
#  submit (as DUSTR does), so every run can be traced back to its code.
#  Default here is COMMIT=no, enable with  COMMIT=yes bash execution/<this script>
#
#  CHAIN OF STEPS  (arrows = dependency)
#
#    A011 stations ─┬─> A012 direct sun ─┐
#                   └─> A013 inversions ─┴─> A020 init ─> A030 match ─> A034 sun geometry
#                                         ─> A040 explore ─> A044 split ─> A045 variables
#                                         ─> A055 tuning (GPU) ─> A060 evaluation ─> A070 retrieve
#
#  NOTE downloads (A011, A012, A013) need internet on the node they run.
#  CHECK that the compute nodes can reach aeronet.gsfc.nasa.gov, otherwise run
#  them on the interactive partition or with the plain run_hpc_*.sh script.
#

##  --  Host configuration  ----------------------------------------------------
HOSTNAME=$(hostname)
PROJECT="$HOME/AERRTml"

echo "Configuration for $HOSTNAME"

if [[ "$HOSTNAME" == "login" ]]; then

  PROFILE="hpc_AER_RF_DS_2025"
  source "$HOME/miniconda3/etc/profile.d/conda.sh"

else
  ##  sbatch exists only on the cluster: stop on any other host
  echo "Warning: Unknown hostname '$HOSTNAME', this coordinator runs only on the hpc login node"
  exit 2
fi


##  --  Check profile and wrapper  -----------------------------------------------
profiles_dir="$PROJECT/process/run_profiles"
profile_file="$profiles_dir/$PROFILE.yaml"
WRAPPER="$PROJECT/execution/slurm_step_AER.sh"

if [ -f "$profile_file" ]; then
  echo "PROFILE EXIST:    $profile_file"
else
  echo "PROFILE MISSING:  $profile_file"
  exit 1
fi

if [ -f "$WRAPPER" ]; then
  echo "WRAPPER  EXIST:   $WRAPPER"
else
  echo "WRAPPER  MISSING: $WRAPPER"
  exit 1
fi

##  Fail-safe: no point to continue without Slurm
if ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: sbatch not found on $HOSTNAME"
  exit 1
fi


##  --  Lock  --------------------------------------------------------------------
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)/$(basename "$0")"
echo "Script:           $SCRIPT_PATH"
lckfl="/dev/shm/$(echo "$SCRIPT_PATH" | tr "/" "_" | sed 's/^_//')_${PROFILE}.lock"
exec 9>"$lckfl"
if ! flock -n 9 ; then
  echo ; echo "Already running: $0" ; echo "Lock: $lckfl" ; echo ; exit 1
fi


##  --  Parse DataScheme (no yq required)  ----------------------------------------
DataScheme="$(grep -E '^\s+DataScheme:' "$profile_file" | head -1 \
  | sed 's/.*DataScheme:[[:space:]]*//' | tr -d '"'"'")"

##  Fail-safe: the logs folder is named after it
if [[ -z "$DataScheme" ]]; then
  echo "ERROR: could not read Mode.DataScheme from $profile_file"
  exit 1
fi


##  --  Logs  --------------------------------------------------------------------
ldir="$PROJECT/00_LOGs/$(basename "$0")"
outdr="$PROJECT/00_LOGs/scripts_logging_$DataScheme/"
mkdir -p "$ldir" "$outdr"
LOG_FILE="$ldir/$(basename "$0")_$(hostname)_$(date +%F_%R).log"
ERR_FILE="$ldir/$(basename "$0")_$(hostname)_$(date +%F_%R).err"
exec  > >(tee -i "${LOG_FILE}")
exec 2> >(tee -i "${ERR_FILE}" >&2)


##  --  Helper functions  --------------------------------------------------------
: "${ID:=$(hostname)}"
SCRIPT="$(basename "$0")"

info()     { echo ; echo "$(date +'%F %T') ::${SCRIPT}::${ID}:: $* ::" ; echo ; }
seperator(){ echo ; echo "===================================================================================" ; echo ; }

##  Notifications: plug in your own sender here (keep tokens out of the repo,
##  e.g. read them from an env var or a file outside git)
notification() { : ; }

CONDA_GPU="dustr_gpu_3.11"

##  Prefix of the Slurm job names, used also to cancel all jobs of this run
JOB_PREFIX="A25"


##  Internal timeout = walltime minus 5 min (for clean exit before Slurm kills)
timeout_from_time() {
  local hh mm ss
  IFS=: read -r hh mm ss <<< "$1"
  echo $(( 10#$hh * 3600 + 10#$mm * 60 + 10#${ss:-0} - 300 ))
}

##  Walltime HH:MM:SS in seconds (no margin), used to compare TIME_MIN with the step walltime
seconds_from_time() {
  local hh mm ss
  IFS=: read -r hh mm ss <<< "$1"
  echo $(( 10#$hh * 3600 + 10#$mm * 60 + 10#${ss:-0} ))
}

##  ════════════════════════════════════════════════════════════════════════════


##  --  CHAIN SETTINGS  ----------------------------------------------------------
##  CHAIN=no   every step is independent (all start when resources are free)
##  CHAIN=yes  a step waits for the upstream steps listed in its  after ...  call
##  Can be set from the command line:  CHAIN=no bash <this script>
CHAIN="${CHAIN:-yes}"

##  DEP_TYPE: when is a waiting step released?
##    afterok      only if the upstream job(s) COMPLETED successfully  (default)
##    afterany     when the upstream job(s) ended, whatever the outcome
##    afternotok   only if the upstream job(s) FAILED
DEP_TYPE="${DEP_TYPE:-afterok}"

##  Fail-safe: stop on a mistyped option rather than silently run unchained
if [[ "$CHAIN" != "yes" && "$CHAIN" != "no" ]]; then
  echo "ERROR: CHAIN must be 'yes' or 'no' (got '$CHAIN')" ; exit 1
fi
if [[ "$DEP_TYPE" != "afterok" && "$DEP_TYPE" != "afterany" && "$DEP_TYPE" != "afternotok" ]]; then
  echo "ERROR: DEP_TYPE must be afterok | afterany | afternotok (got '$DEP_TYPE')" ; exit 1
fi


##  --  COMMIT SETTINGS  ---------------------------------------------------------
COMMIT="${COMMIT:-no}"
if [[ "$COMMIT" != "yes" && "$COMMIT" != "no" ]]; then
  echo "ERROR: COMMIT must be 'yes' or 'no' (got '$COMMIT')" ; exit 1
fi


##  --  TIME-MIN SETTINGS  -----------------------------------------------------
##  TIME_MIN  minimum time limit, sent to every sbatch as --time-min.
##            Slurm may start the job with any limit between TIME_MIN and the
##            step walltime (TIME_<step>), if that lets it start sooner.
##  TIME_MIN=""  disables the option: only --time is sent.
##  ( ${TIME_MIN-...} and not ${TIME_MIN:-...}, so an empty TIME_MIN stays empty )
TIME_MIN="${TIME_MIN-00:30:00}"

##  Fail-safe: HH:MM:SS only (the format timeout_from_time can read)
if [[ -n "$TIME_MIN" && ! "$TIME_MIN" =~ ^[0-9]{2}:[0-5][0-9]:[0-5][0-9]$ ]]; then
  echo "ERROR: TIME_MIN must be HH:MM:SS or empty (got '$TIME_MIN')" ; exit 1
fi
##  Fail-safe: the wrapper keeps 5 min (300 s) for a clean exit, so a shorter
##  TIME_MIN would leave the script no time to run
if [[ -n "$TIME_MIN" && $(seconds_from_time "$TIME_MIN") -le 300 ]]; then
  echo "ERROR: TIME_MIN must be longer than 00:05:00 (got '$TIME_MIN')" ; exit 1
fi


##  --  after  -----------------------------------------------------------------
##
##  after <jobid> [<jobid> ...]   prints the dependency string for submit_job
##
##  Every submitted step stores its Slurm job id in  JOB_ID_<step>  (the part of
##  the job name before the first "_":  A030_Match_DirectSun -> $JOB_ID_A030), so
##  a step is chained with:   "$(after "$JOB_ID_A012" "$JOB_ID_A013")"
##    * CHAIN=no            -> prints nothing  (step is independent)
##    * empty job ids       -> skipped  (upstream step commented out / not submitted)
##    * all ids empty       -> prints nothing  (step starts without waiting)
after() {
    [[ "$CHAIN" == "yes" ]] || return 0
    local ids=""  jid
    for jid in "$@"; do
        [[ -n "$jid" ]] && ids+=":${jid}"
    done
    [[ -n "$ids" ]] && echo "${DEP_TYPE}${ids}"
    return 0
}


##  --  submit_job  ------------------------------------------------------------
##
##  submit_job <name> <script> <conda_env> <lang> \
##             <walltime> <timeout_sec> <partition> <ncpu> <ngpu> <mem> [<dep>]
##
N_SUBMITTED=0
submit_job() {
    local name="$1"  script="$2"  conda_env="$3"  lang="$4"
    local walltime="$5"  timeout_sec="$6"  partition="$7"
    local ncpu="$8"  ngpu="$9"  mem="${10}"  dep="${11}"

    ##  Fail-safe: the job name must not contain spaces (used in file names and JOB_ID_<step>)
    if [[ "$name" =~ [[:space:]] ]]; then
        echo "  [FAIL] job name '$name' contains spaces"
        exit 1
    fi

    ##  Fail-safe: do not queue a job for a script that is not there
    if [[ ! -f "$PROJECT/$script" ]]; then
        echo "  [FAIL] $name: script not found: $PROJECT/$script"
        notification "$ID FAILED sbatch $name" "$PROFILE  missing $script"
        exit 1
    fi

    local slog="$ldir/${name}_%j.out"
    ##  A dependency makes the job wait (state PD, reason Dependency).
    ##  --kill-on-invalid-dep=yes cancels it if the dependency can never be met
    ##  (e.g. an afterok upstream job failed) instead of leaving it pending forever.
    local dep_flag=""  ; [[ -n "$dep"  ]] && dep_flag="--dependency=${dep} --kill-on-invalid-dep=yes"
    local gpu_flag=""  ; [[ -n "$ngpu" && "$ngpu" -gt 0 ]] 2>/dev/null \
                           && gpu_flag="--gpus=${ngpu}"

    ##  Fail-safe: a GPU request outside the gpu partition will never start
    if [[ -n "$gpu_flag" && "$partition" != "gpu" ]]; then
        echo "  [FAIL] $name: NGPU=$ngpu requested on partition '$partition' (only 'gpu' has GPUs)"
        exit 1
    fi

    ##  ncpu="all"  -> whole node: --exclusive, no --cpus-per-task
    ##  ncpu=<N>    -> fixed number of CPUs (SLURM_CPUS_PER_TASK = N)
    local cpu_flag="--cpus-per-task=${ncpu}"
    [[ "$ncpu" == "all" ]] && cpu_flag="--exclusive"

    ##  TIME_MIN set -> --time-min: the job may start earlier with a limit
    ##                  between TIME_MIN and walltime (backfill)
    ##  TIME_MIN=""  -> no flag, the job always gets the full walltime
    local tmin_flag=""
    if [[ -n "$TIME_MIN" ]]; then
        ##  Fail-safe: the minimum cannot be longer than the step walltime
        if [[ $(seconds_from_time "$TIME_MIN") -gt $(seconds_from_time "$walltime") ]]; then
            echo "  [FAIL] $name: TIME_MIN=$TIME_MIN is longer than its walltime $walltime"
            notification "$ID FAILED sbatch $name" "$PROFILE  TIME_MIN $TIME_MIN > walltime $walltime"
            exit 1
        fi
        tmin_flag="--time-min=${TIME_MIN}"
    fi

    local result
    result=$(sbatch \
        --job-name="${JOB_PREFIX}_${name}" \
        --partition="$partition" \
        --chdir="$PROJECT" \
        --nodes=1 \
        --ntasks=1 \
        $cpu_flag \
        --time="$walltime" \
        $tmin_flag \
        --mem="$mem" \
        $gpu_flag \
        $dep_flag \
        --output="$slog" \
        --error="$slog" \
        --export="ALL,AER_SCRIPT=${script},AER_PROFILE=${PROFILE},AER_CONDA=${conda_env},AER_LANG=${lang},AER_OUTDIR=${outdr},AER_TIMEOUT=${timeout_sec}" \
        "$WRAPPER" 2>&1)

    local exit_code=$?

    if [[ $exit_code -ne 0 ]]; then
        echo "  [FAIL] sbatch $name failed: $result"
        notification "$ID FAILED sbatch $name" "$PROFILE  $result"
        exit 1
    fi

    LAST_JOB_ID=$(echo "$result" | awk '{print $NF}')

    ##  Fail-safe: the id must be numeric, otherwise a later  after ...  would
    ##  build a broken dependency
    if ! [[ "$LAST_JOB_ID" =~ ^[0-9]+$ ]]; then
        echo "  [FAIL] could not read a job id from sbatch output: $result"
        notification "$ID FAILED sbatch $name" "$PROFILE  bad job id: $result"
        exit 1
    fi

    ##  Remember the id for chaining:  A030_Match_DirectSun -> JOB_ID_A030
    printf -v "JOB_ID_${name%%_*}" '%s' "$LAST_JOB_ID"
    N_SUBMITTED=$(( N_SUBMITTED + 1 ))
    local ncpu_txt ; [[ "$ncpu" == "all" ]] && ncpu_txt="all (--exclusive)" || ncpu_txt="$ncpu"
    echo "  [OK]   $name  →  job $LAST_JOB_ID  part=$partition  cpu=$ncpu_txt  gpu=${ngpu:-0}  mem=$mem  time=$walltime  tmin=${TIME_MIN:-none}  dep=${dep:-none}"
    notification "$ID submitted $name" "$PROFILE  job=$LAST_JOB_ID"
}


##  --  Work from the project root  ----------------------------------------------
##  The step scripts are given relative to $PROJECT (./process/...)
cd "$PROJECT" || exit 1


## --  Commit code before submitting (optional)  -------------------------------
if [[ "$COMMIT" == "yes" ]]; then
  find ./process ./execution -type f \( -iname '*.py' -o -iname '*.sh' -o -iname '*.R' \) -print0 |
    xargs -t -0 git add
  find "$profiles_dir" -type f -iname '*.yaml' -print0 |
    xargs -t -0 git add
  git commit -uno -a -m "Run $PROFILE $(date +'%F %R')"
fi


## --  MAIN SEQUENCE  ----------------------------------------------------------
##  Uncomment any step to submit it.
echo ""
echo "****    $(date +"%F %T") $USER@$HOSTNAME $PROFILE    ****"
echo ""
info "Submitting pipeline jobs …  (CHAIN=$CHAIN, DEP_TYPE=$DEP_TYPE, TIME_MIN=${TIME_MIN:-none}, COMMIT=$COMMIT)"


## --  Stations and AERONET downloads  -----------------------------------------
##  Downloads are light on CPU; the profile keeps Download.NWorkers=4 for the
##  public AERONET service, so 4 CPUs are enough.  CHECK internet on the node.

# PART_A011="compute"     ; NCPU_A011=1 ; NGPU_A011=0 ; MEM_A011="4G" ; TIME_A011="01:00:00"
# PART_A011="interactive" ; NCPU_A011=1 ; NGPU_A011=0 ; MEM_A011="4G" ; TIME_A011="01:00:00"
# submit_job  "A011_Select_stations" \
#     "./process/A011_Select_stations.py" \
#     "$CONDA_GPU"  "python"  "$TIME_A011"  "$(timeout_from_time $TIME_A011)" \
#     "$PART_A011"  "$NCPU_A011"  "$NGPU_A011"  "$MEM_A011"  ""

PART_A012="compute"     ; NCPU_A012=4 ; NGPU_A012=0 ; MEM_A012="8G" ; TIME_A012="12:00:00"
PART_A012="interactive" ; NCPU_A012=4 ; NGPU_A012=0 ; MEM_A012="8G" ; TIME_A012="04:00:00"
submit_job  "A012_Get_DirectSun" \
    "./process/A012_Get_AERONET_DirectSun.py" \
    "$CONDA_GPU"  "python"  "$TIME_A012"  "$(timeout_from_time $TIME_A012)" \
    "$PART_A012"  "$NCPU_A012"  "$NGPU_A012"  "$MEM_A012"  "$(after "$JOB_ID_A011")"

PART_A013="compute"     ; NCPU_A013=4 ; NGPU_A013=0 ; MEM_A013="8G" ; TIME_A013="12:00:00"
PART_A013="interactive" ; NCPU_A013=4 ; NGPU_A013=0 ; MEM_A013="8G" ; TIME_A013="04:00:00"
submit_job  "A013_Get_Inversions" \
    "./process/A013_Get_AERONET_Inversions.py" \
    "$CONDA_GPU"  "python"  "$TIME_A013"  "$(timeout_from_time $TIME_A013)" \
    "$PART_A013"  "$NCPU_A013"  "$NGPU_A013"  "$MEM_A013"  "$(after "$JOB_ID_A011")"


## --  Explore the targets of the inversion tables  -----------------------------
##  Reads inversions_lev15 / _lev20 of the A013 db, writes a report and plots to
##  LOGs.Plots. No step depends on it. Needs Inversions.Product "ALL" in A013
##  (spectral fluxes), else it stops on the missing target columns.
##  ~150k retrievals: a few minutes, the look-up baselines take most of the time
PART_A015="compute"     ; NCPU_A015=1 ; NGPU_A015=0 ; MEM_A015="8G" ; TIME_A015="01:00:00"
PART_A015="interactive" ; NCPU_A015=1 ; NGPU_A015=0 ; MEM_A015="8G" ; TIME_A015="01:00:00"
submit_job  "A015_Explore_targets" \
    "./process/A015_Explore_targets.py" \
    "$CONDA_GPU"  "python"  "$TIME_A015"  "$(timeout_from_time $TIME_A015)" \
    "$PART_A015"  "$NCPU_A015"  "$NGPU_A015"  "$MEM_A015"  "$(after "$JOB_ID_A013")"


## --  TOA emulator: actual flux or aerosol difference, value of extra inputs  --
##  Reads the A013 db, gradient boosting with station-wise folds (scikit-learn),
##  6 targets x 5 input sets x 5 folds. No step depends on it. Needs Product "ALL"
PART_A016="compute"     ; NCPU_A016=4 ; NGPU_A016=0 ; MEM_A016="16G" ; TIME_A016="02:00:00"
PART_A016="interactive" ; NCPU_A016=4 ; NGPU_A016=0 ; MEM_A016="16G" ; TIME_A016="02:00:00"
submit_job  "A016_Explore_TOA_emulator" \
    "./process/A016_Explore_TOA_emulator.py" \
    "$CONDA_GPU"  "python"  "$TIME_A016"  "$(timeout_from_time $TIME_A016)" \
    "$PART_A016"  "$NCPU_A016"  "$NGPU_A016"  "$MEM_A016"  "$(after "$JOB_ID_A013")"


## --  Build the matched table  -------------------------------------------------

## PART_A020="interactive" ; NCPU_A020=1 ; NGPU_A020=0 ; MEM_A020="4G" ; TIME_A020="01:00:00"
## PART_A020="compute"     ; NCPU_A020=1 ; NGPU_A020=0 ; MEM_A020="4G" ; TIME_A020="01:00:00"
## submit_job  "A020_Init" \
##     "./process/A020_Init.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A020"  "$(timeout_from_time $TIME_A020)" \
##     "$PART_A020"  "$NCPU_A020"  "$NGPU_A020"  "$MEM_A020"  "$(after "$JOB_ID_A012" "$JOB_ID_A013")"

##  Mode.NWorkers=20 in the profile: give A030 the same number of CPUs
## PART_A030="interactive" ; NCPU_A030=20 ; NGPU_A030=0 ; MEM_A030="16G" ; TIME_A030="04:00:00"
## PART_A030="compute"     ; NCPU_A030=20 ; NGPU_A030=0 ; MEM_A030="32G" ; TIME_A030="08:00:00"
## submit_job  "A030_Match_DirectSun" \
##     "./process/A030_Match_DirectSun.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A030"  "$(timeout_from_time $TIME_A030)" \
##     "$PART_A030"  "$NCPU_A030"  "$NGPU_A030"  "$MEM_A030"  "$(after "$JOB_ID_A012" "$JOB_ID_A013" "$JOB_ID_A020")"

## PART_A034="interactive" ; NCPU_A034=4 ; NGPU_A034=0 ; MEM_A034="8G"  ; TIME_A034="02:00:00"
## PART_A034="compute"     ; NCPU_A034=4 ; NGPU_A034=0 ; MEM_A034="16G" ; TIME_A034="04:00:00"
## submit_job  "A034_Sun_geometry" \
##     "./process/A034_Sun_geometry.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A034"  "$(timeout_from_time $TIME_A034)" \
##     "$PART_A034"  "$NCPU_A034"  "$NGPU_A034"  "$MEM_A034"  "$(after "$JOB_ID_A030")"

## PART_A040="interactive" ; NCPU_A040=2 ; NGPU_A040=0 ; MEM_A040="8G"  ; TIME_A040="02:00:00"
## PART_A040="compute"     ; NCPU_A040=2 ; NGPU_A040=0 ; MEM_A040="16G" ; TIME_A040="02:00:00"
## submit_job  "A040_Data_explore" \
##     "./process/A040_Data_explore.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A040"  "$(timeout_from_time $TIME_A040)" \
##     "$PART_A040"  "$NCPU_A040"  "$NGPU_A040"  "$MEM_A040"  "$(after "$JOB_ID_A034")"


## --  ML  -----------------------------------------------------------------------

## PART_A044="interactive" ; NCPU_A044=2 ; NGPU_A044=0 ; MEM_A044="8G"  ; TIME_A044="01:00:00"
## PART_A044="compute"     ; NCPU_A044=2 ; NGPU_A044=0 ; MEM_A044="16G" ; TIME_A044="02:00:00"
## submit_job  "A044_Data_split" \
##     "./process/A044_Data_split.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A044"  "$(timeout_from_time $TIME_A044)" \
##     "$PART_A044"  "$NCPU_A044"  "$NGPU_A044"  "$MEM_A044"  "$(after "$JOB_ID_A040")"

## PART_A045="interactive" ; NCPU_A045=2 ; NGPU_A045=0 ; MEM_A045="8G"  ; TIME_A045="01:00:00"
## PART_A045="compute"     ; NCPU_A045=2 ; NGPU_A045=0 ; MEM_A045="16G" ; TIME_A045="02:00:00"
## submit_job  "A045_Variables_process" \
##     "./process/A045_Variables_process.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A045"  "$(timeout_from_time $TIME_A045)" \
##     "$PART_A045"  "$NCPU_A045"  "$NGPU_A045"  "$MEM_A045"  "$(after "$JOB_ID_A044")"

##  --  ML training  (GPU node, n02)  -------------------------------------------

## PART_A055="interactive" ; NCPU_A055=4  ; NGPU_A055=0 ; MEM_A055="32G" ; TIME_A055="04:00:00"
## PART_A055="compute"     ; NCPU_A055=20 ; NGPU_A055=0 ; MEM_A055="64G" ; TIME_A055="18:00:00"
## PART_A055="gpu"         ; NCPU_A055=20 ; NGPU_A055=1 ; MEM_A055="32G" ; TIME_A055="24:00:00"
## submit_job  "A055_Models_tuning" \
##     "./process/A055_Models_tuning_GPU.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A055"  "$(timeout_from_time $TIME_A055)" \
##     "$PART_A055"  "$NCPU_A055"  "$NGPU_A055"  "$MEM_A055"  "$(after "$JOB_ID_A045")"

##  --  Post ML training and evaluation  ---------------------------------------

## PART_A060="interactive" ; NCPU_A060=2  ; NGPU_A060=0 ; MEM_A060="24G" ; TIME_A060="02:00:00"
## PART_A060="compute"     ; NCPU_A060=2  ; NGPU_A060=0 ; MEM_A060="24G" ; TIME_A060="04:00:00"
## PART_A060="gpu"         ; NCPU_A060=8  ; NGPU_A060=1 ; MEM_A060="32G" ; TIME_A060="04:00:00"
## submit_job  "A060_Models_evaluation" \
##     "./process/A060_Models_evaluation.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A060"  "$(timeout_from_time $TIME_A060)" \
##     "$PART_A060"  "$NCPU_A060"  "$NGPU_A060"  "$MEM_A060"  "$(after "$JOB_ID_A055")"


## --  Apply to all direct sun times  -------------------------------------------
##  Needs Mode.Retrieval: yes in the profile (it is "no" now)
##  Retrieve.Device: auto  ->  uses the GPU when the job runs on the gpu partition

## PART_A070="interactive" ; NCPU_A070=4 ; NGPU_A070=0 ; MEM_A070="24G" ; TIME_A070="04:00:00"
## PART_A070="compute"     ; NCPU_A070=4 ; NGPU_A070=0 ; MEM_A070="32G" ; TIME_A070="08:00:00"
## PART_A070="gpu"         ; NCPU_A070=4 ; NGPU_A070=1 ; MEM_A070="32G" ; TIME_A070="08:00:00"
## submit_job  "A070_Retrieve_DirectSun" \
##     "./process/A070_Retrieve_DirectSun.py" \
##     "$CONDA_GPU"  "python"  "$TIME_A070"  "$(timeout_from_time $TIME_A070)" \
##     "$PART_A070"  "$NCPU_A070"  "$NGPU_A070"  "$MEM_A070"  "$(after "$JOB_ID_A060")"



##  --  Summary  ---------------------------------------------------------------
seperator

##  Fail-safe: tell clearly when every step is commented out
if [[ $N_SUBMITTED -eq 0 ]]; then
  info "No step submitted: uncomment the steps you want in the MAIN SEQUENCE"
  exit 1
fi

info "Submitted $N_SUBMITTED jobs. All jobs of $USER:"
##  squeue -o fields are %[.][size]<type>: without "." a field is left justified
squeue -u "$USER" -o "  %.10i  %32j  %.9P  %.8T  %.10M  %.9l  %R" 2>/dev/null \
  || echo "  (squeue not available)"
echo ""
echo "  Job logs: $ldir"
echo "  Step txt: $outdr"
echo "  Cancel:   scancel -u $USER --name=<job name>   (job names start with ${JOB_PREFIX}_)"
echo "            squeue -u $USER -h -o '%i %j' | awk '\$2 ~ /^${JOB_PREFIX}_/ {print \$1}' | xargs -r scancel"
echo ""

notification "$ID: jobs submitted" "$PROFILE"

info "Coordinator done in $SECONDS seconds"
exit 0
