#!/bin/bash
# Runs the plugin inside the stand-in under WinMac's ARM64 Wine, once in an x86-64 process and
# once in an ARM64EC one (as winmac.exe is). Usage: scene_standin.sh REPOSITORY WINMAC_TARGET
set -euo pipefail
root=$1
wine=$2/wine-arm64/bin/wine
export WINEPREFIX=$root/.build/wine-test WINEDEBUG=-all WINEMSYNC=1 LMISXH_AKMOCL_EFLAGS=0
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
[ -x "$wine" ] || { echo "no ARM64 Wine at $wine" >&2; exit 1; }

windows() { printf 'Z:%s' "$1" | tr / '\\'; }
standin() { # PROCESS FOLDER [other-build]
    MARTINI_SCENE_DIR=$2 "$wine" "$(windows "$root/.build/win/standin-$1.exe")" \
        "$(windows "$root/.build/win/standin.dll")" "$(windows "$root/.build/win/director.asi")" \
        "$(windows "$2/")" "${@:3}" < /dev/null
}

for process in x86_64 arm64ec; do
    for build in '' other-build; do
        folder=$(mktemp -d "$root/.build/standin.XXXXXX")
        printf '%s\n' 'runs 1' 'scene standin' 'settle 1' 'measure 2' \
            'at 0 ped a s_m_x_pg_policeambient_00 0 0 0 count 4 arm lo_police_officer' \
            'at 0 ped b a_m_y_skater_01 0 9 0 count 4' \
            'at 0 vehicle ambulance 5 5 0 count 2' \
            'at 1 fight a b' 'at 1.5 explode grenade 0 4 0' > "$folder/session.txt"
        echo "$process ${build:-title}:"
        standin "$process" "$folder" ${build:+"$build"} || { cat "$folder/director.log" >&2; exit 1; }
    done
done
