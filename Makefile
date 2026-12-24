export GAME ?= $(WINMAC_GAME_EXE)
export WINMAC_WINE_ARM64 ?= 1

.PHONY: run
run:
	@test -n "$$GAME" || { echo 'Usage: make run GAME="/path/to/game.exe"' >&2; exit 2; }
	@test -f "$$GAME" || { echo "Game executable not found: $$GAME" >&2; exit 1; }
	@test -x vendor/WinMac/tools/macos/repro-native.sh || { echo 'Run git submodule update --init --recursive first.' >&2; exit 1; }
	@case "$$GAME" in /*) ;; *) GAME="$$PWD/$$GAME" ;; esac; \
	    exec vendor/WinMac/tools/macos/repro-native.sh "$$GAME"
