#!/bin/bash
set -eu

usage() {
    printf 'Usage: %s [freeroam|post-prologue|story|bench] ["/path/to/game.exe"]\n' "$0"
}

profile=freeroam
case ${1:-} in
    freeroam|post-prologue|story|bench) profile=$1; shift ;;
    -h|--help) usage; exit 0 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

# Story leaves WinMac's normal save selection alone. Test profiles must never
# fall back to personal saves or silently start an empty game.
if [[ $profile != story && $profile != bench ]]; then
    data_dir="$HOME/Library/Application Support/Martini/profiles/$profile"
    if [[ ! -d "$data_dir/7952987A/saves" ]]; then
        printf 'Missing %s saves in %s. Use %s story for personal saves.\n' "$profile" "$data_dir" "$0" >&2
        exit 1
    fi
    export WINMAC_DATA_DIR="Z:${data_dir//\//\\}"
fi

game=${1:-${GAME:-${WINMAC_GAME_EXE:-}}}
if [[ -z $game ]]; then
    shopt -s nullglob
    matches=("$HOME"/Downloads/*/*/game_scarlett_master.exe)
    if (( ${#matches[@]} != 1 )); then
        printf 'Found %d game executables in Downloads. Run: %s "/path/to/game.exe"\n' "${#matches[@]}" "$0" >&2
        exit 1
    fi
    game=${matches[0]}
fi

# Resolve a supplied relative path before switching to the project directory.
[[ $game = /* ]] || game="$PWD/$game"
cd "$(dirname "$0")"
export WINMAC_DUALSENSE=1 WINMAC_DUALSENSE_FEEDBACK=1 WINMAC_PROMPTS=playstation
if [[ $profile == bench ]]; then
    exec python3 compiler/inst/benchmark.py "$game"
fi
export WINMAC_KEYS='' # Let the controller handle the startup screens.
exec make live-profile GAME="$game"
