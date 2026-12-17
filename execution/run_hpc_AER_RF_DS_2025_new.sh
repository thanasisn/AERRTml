#!/usr/bin/env bash

##  Host configuration  --------------------------------------------------------
HOSTNAME=$(hostname)
PROJECT="$HOME/AERRTml"

echo "Configuration for $HOSTNAME"
if [[ "$HOSTNAME" == "gpu-2.react.internal" ]]; then
  PROFILE="gpu-2_AER_RF_DS_2025"
  source "/home/anatsis/miniconda3/etc/profile.d/conda.sh"
else
  ##  hpc and any other host
  PROFILE="hpc_AER_RF_DS_2025"
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi


##  Check profile  -------------------------------------------------------------
profiles_dir="$PROJECT/process/run_profiles"
profile_file="$profiles_dir/$PROFILE.yaml"

if [ -f "$profile_file" ]; then
  echo "PROFILE EXIST:    $profile_file"
else
  echo "PROFILE MISSING:  $profile_file"
  exit 1
fi

##  Lock script execution  ------------------------------------------------------
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)/$(basename "$0")"
echo "Script:           $SCRIPT_PATH"
lckfl="/dev/shm/$(echo "$SCRIPT_PATH" | tr "/" "_" | sed 's/^_//')_${PROFILE}.lock"

exec 9>"$lckfl"
if ! flock -n 9 ; then
  echo "Already running:  $0   Locked with: $lckfl"
  exit 1
fi

DataScheme="$(yq -r '.Mode.DataScheme' "$profile_file")"


##  Create logs  ---------------------------------------------------------------
outdr="$PROJECT/00_LOGs/scripts_logging_$DataScheme/"
ldir="$PROJECT/00_LOGs/$(basename "$0")"
mkdir -p "$ldir" "$outdr"
LOG_FILE="$ldir/$(basename "$0")_$(hostname)_$(date +%F_%R).log"
ERR_FILE="$ldir/$(basename "$0")_$(hostname)_$(date +%F_%R).err"
exec  > >(tee -i "${LOG_FILE}")
exec 2> >(tee -i "${ERR_FILE}" >&2)


##  Variables and notification functions  --------------------------------------
: "${ID:=$(hostname)}"
SCRIPT="$(basename "$0")"

info()      { echo ; echo "$(date +'%F %T') ::${SCRIPT}::${ID}:: $* ::" ; echo ; }
seperator() { echo ; echo "==================================================================================="; echo ; }

##  Notifications: plug in your own sender here (keep tokens out of the repo,
##  e.g. read them from an env var or a file outside git)
notification() { : ; }

end_status() {
  STATUS=$1
  NAME="$(basename $2)"
  if [ $STATUS == 0 ]; then
    notification "$ID OK: $NAME $PROFILE"
  else
    notification "$ID FAILED!!!: $NAME $PROFILE"
    exit 1
  fi
}

## execution environments  -----------------------------------------------------
conda311=" conda run -n dustr_gpu_3.11 --live-stream python"
condaR311="conda run -n dustr_gpu_3.11 --live-stream Rscript"

##  Run functions  -------------------------------------------------------------
run_conda311() {
    local ascript="$1"
    local outfl="$outdr/$(date +'%F_%T')_$(hostname)_$(basename "$ascript" .py).txt"
    local TIMEOUT_SEC=$((12*3600))

    info "ENVIRONMENT >> $conda311"
    info "RUNNING     >> $ascript (timeout: ${TIMEOUT_SEC}s)"
    notification "$ID start: $(basename $ascript) $PROFILE"

    echo timeout $TIMEOUT_SEC "$conda311" "$ascript" -p "$PROFILE"
         timeout $TIMEOUT_SEC  $conda311  "$ascript" -p "$PROFILE" 2>&1 | tee "$outfl"
    local exit_code=${PIPESTATUS[0]}

    if [ $exit_code -eq 124 ]; then
        info "TIMEOUT: $ascript exceeded ${TIMEOUT_SEC}s limit and was terminated"
    fi

    end_status $exit_code "$ascript"
    seperator
    return $exit_code
}

run_condaR() {
    local ascript="$1"
    local outfl="$outdr/$(date +'%F_%T')_$(hostname)_$(basename "$ascript" .R).txt"
    local TIMEOUT_SEC=$((5*3600))

    info "ENVIRONMENT >> $condaR311"
    info "RUNNING     >> $ascript (timeout: ${TIMEOUT_SEC}s)"

    timeout $TIMEOUT_SEC $condaR311 "$ascript" --profile "$PROFILE" 2>&1 | tee "$outfl"
    local exit_code=${PIPESTATUS[0]}

    end_status $exit_code "$ascript"
    seperator
    return $exit_code
}

## python immediate output
export PYTHONUNBUFFERED=1


##  MAIN SEQUENCE  -------------------------------------------------------------
cd "$PROJECT" || exit 1
echo ""
echo "****    $(date +"%F %T") $USER@$HOSTNAME $PROFILE    ****"
echo ""

##  Stations and AERONET downloads
# run_conda311  "./process/A011_Select_stations.py"
# run_conda311  "./process/A012_Get_AERONET_DirectSun.py"
# run_conda311  "./process/A013_Get_AERONET_Inversions.py"

##  Build the matched table
# run_conda311  "./process/A020_Init.py"
# run_conda311  "./process/A030_Match_DirectSun.py"
# run_conda311  "./process/A034_Sun_geometry.py"
# run_conda311  "./process/A040_Data_explore.py"

##  ML
# run_conda311  "./process/A044_Data_split.py"
# run_conda311  "./process/A045_Variables_process.py"
# run_conda311  "./process/A055_Models_tuning_GPU.py"
# run_conda311  "./process/A060_Models_evaluation.py"

##  Apply to all direct sun times
# run_conda311  "./process/A070_Retrieve_DirectSun.py"

info "END in $SECONDS seconds"
exit 0
