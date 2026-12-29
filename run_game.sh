#!/bin/sh
set -eu

: "${MARTINI_BUILD:?Set MARTINI_BUILD to the build directory}"
: "${MARTINI_EXE:?Set MARTINI_EXE to the game executable}"
: "${MARTINI_UNIT:?Set MARTINI_UNIT to the translated executable}"
: "${MARTINI_DLLS:?Set MARTINI_DLLS to the translated DLL directory}"
: "${MARTINI_TITLE_DATA:?Set MARTINI_TITLE_DATA to a writable copy of the title data}"

exec "$MARTINI_BUILD/martini" guest "$MARTINI_EXE" "$MARTINI_UNIT" "$MARTINI_DLLS" \
    --title-data "$MARTINI_TITLE_DATA" --window "$@"
