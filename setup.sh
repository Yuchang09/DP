#!/bin/bash


CFG_FILE="default.conf"  # Loads config constants

# shellcheck disable=SC1090
. "$CFG_FILE"

# export the required path variables
for i in "${!PATHS[@]}"
do
    printf "%s \u2190 %s\n" "${i}" "${PATHS[$i]}"
    export "${i}=${PATHS[$i]}"
done


usage="Syntax: $(basename "$0") [-h|--help] [COMPONENTS...] -- will set up the project environment,
where:
    -h | --help     Print this help
    COMPONENTS...   Specify component to set up

Valid COMPONENTS:
    all: setup all components (container will be pulled, not built; python packages will be installed)
    cont_[pull|build]: pull the singularity container or build it
    python: add python venv and install necessary packages
    p_remove: remove python venv and installed packages
    data: pull data"


echo_green () { echo -e "\033[1;38;5;047m$* \033[0m"; }
echo_blue () { echo -e "\033[1;38;5;051m$* \033[0m"; }
echo_orange () { echo -e "\033[1;38;5;202m$* \033[0m"; }
echo_red () { echo -e "\033[1;38;5;196m$* \033[0m"; }
echo_yellow () { echo -e "\033[1;38;5;226m$* \033[0m"; }
echo_purple () { echo -e "\033[1;38;5;141m$* \033[0m"; }

remove(){ if [ -d "$1" ]; then rm -rf "$1"; fi }
add(){ if [ ! -d "$1" ]; then mkdir -p "$1"; fi }


if [[ $# -eq 0 ]] || [[ "$*" =~ "--help" ]] || [[ "$*" =~ "-h" ]];then
    echo "$usage"
    exit 0
fi


## ==========================================================================
## ------------------------- apptainer container setup ------------------- ##
## ==========================================================================
if [[ "$*" =~ "cont_pull" ]] || [[ "$*" =~ "all" ]];then
    echo_blue "Pulling apptainer container..."
    wget "https://yaleedu-my.sharepoint.com/:u:/g/personal/aalap_shah_yale_edu/EW6vi9_M-jZGs6uPNC4-mqgBZxSsnD6GyPImpIos-MV4Sw?e=xevT1c&download=1" -O "${ENV[cont_img]}"
elif [[ "$*" =~ "cont_build" ]];then
    echo_blue "Building apptainer container..."
    remove "${ENV[cont_img]}"
    sudo -E apptainer build "${ENV[cont_img]}" "${ENV[cont_def]}"
elif [[ "$*" =~ "cont_build_fk" ]];then
    echo_blue "Building apptainer container..."
    apptainer build --fakeroot "${ENV[cont_img]}" "${ENV[cont_def]}"
fi


## ==========================================================================
## ------------------------- python setup ---------------------------------- ##
## ==========================================================================
if [[ "$*" =~ "python" ]] || [[ "$*" =~ "all" ]];then
    echo_blue "Setting up Python venv..."

    singularity exec "${ENV[cont_img]}" bash -c "python -m venv ${ENV[env]}"
    ./run.sh "python -m pip install --upgrade pip"
    ./run.sh "python -m pip install pillow==10.0.0"
    ./run.sh "python -m pip install numpy==1.23.*"
    ./run.sh "python -m pip install scipy==1.10.1"
    ./run.sh "python -m pip install scikit-learn==1.3.1"
    ./run.sh "python -m pip install matplotlib==3.7.3"
    ./run.sh "python -m pip install click-help-colors==0.9.2"
    ./run.sh "python -m pip install opencv-python==4.8.1.78"
    ./run.sh "python -m pip install torch==2.1"
    ./run.sh "python -m pip install torchvision==0.16"
    ./run.sh "python -m pip install gdown==4.6.0"
    ./run.sh "python -m pip install lightning==2.2.0.post0"
    ./run.sh "python -m pip install lightning-bolts==0.7.0"
    ./run.sh "python -m pip install websockets==12.0"
    ./run.sh "python -m pip install pingouin==0.5.5"
    ./run.sh "python -m pip install kmodes"
fi


## ==========================================================================
## ------------------------- data setup ------------------------------------ ##
## ==========================================================================
if [[ "$*" =~ "data" ]] || [[ "$*" =~ "all" ]];then
    echo "Pulling data..."
    ./run.sh gdown "1jGWfs0FeeIi-68gbW0qnh0t_N0iNn0ZV" --no-cookies
    rm -rf library
    chmod +777 library.zip
    unzip library.zip
    rm -rf library.zip
fi
