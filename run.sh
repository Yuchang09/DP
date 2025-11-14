#!/bin/bash

cd "$( cd "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )" || exit


CFG_FILE="default.conf"  # Loads config constants

# shellcheck disable=SC1090
. "$CFG_FILE"

# export the required path variables
for i in "${!PATHS[@]}"
do
    printf "%s \u2190 %s\n" "${i}" "${PATHS[$i]}"
    export "${i}=${PATHS[$i]}"
done


CONT="${ENV['cont_img']}"
COMMAND="$*"  # Parse the incoming command
SING="${ENV['exec']} exec --nv --bind=/gpfs/radev/project:/gpfs/radev/scratch"
#SING="${ENV['exec']} exec --nv"

printf "=%.0s"  $(seq 1 79)
printf "\nExecuting: %s\n" "${COMMAND}"
printf "=%.0s"  $(seq 1 79)
printf "\n"
${SING} ${CONT} bash -c "source ${ENV['env']}/bin/activate \
        && cd ${PWD} \
        && exec $COMMAND \
        && deactivate"
