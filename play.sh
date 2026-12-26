#!/bin/bash
set -eu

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
export WINMAC_KEYS='' # Let the controller handle the startup screens.
exec make live-profile GAME="$game"
