export GAME ?= $(WINMAC_GAME_EXE)
export WINMAC_WINE_ARM64 ?= 1

.PHONY: run budget
run budget:
	@test -n "$$GAME" || { echo 'Usage: make $@ GAME="/path/to/game.exe"' >&2; exit 2; }
	@test -f "$$GAME" || { echo "Game executable not found: $$GAME" >&2; exit 1; }
	@test -x vendor/WinMac/tools/macos/repro-native.sh || { echo 'Run git submodule update --init --recursive first.' >&2; exit 1; }
	@case "$$GAME" in /*) ;; *) GAME="$$PWD/$$GAME" ;; esac; \
	    exec vendor/WinMac/tools/macos/repro-native.sh "$$GAME"

budget: export WINMAC_FRAME_RATE := 30
budget: export WINMAC_METALFX_FG := 0
budget: export WINMAC_FRAME_BUDGET := observe
budget: export WINMAC_METAL_STATS := 1
budget: export WINMAC_LOG := info

# The live build shares compiler objects with the offline tools, not their shader caches.
SAMPLES ?= 15
OFFLINE_CXX := /usr/bin/clang++
OFFLINE_FLAGS := -std=c++23 -O2 -Wall -Wextra -Werror -MMD -MP

.build:
	@mkdir -p $@
.build/inst-%.o: compiler/inst/%.mm | .build
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -fobjc-arc -iquote compiler -c $< -o $@

# Standalone Metal memory benchmarks.
.PHONY: pages
pages: .build/pages
	@$< "$(SAMPLES)"
.build/pages: .build/inst-pages.o
	$(OFFLINE_CXX) $^ -framework Metal -framework Foundation -o $@
-include .build/inst-pages.d

# WinMac's Rust frontend only. Keep even Cargo's build products out of the submodule.
CONTAINERS ?= $(HOME)/Library/Caches/Martini/shader-containers
RUST_BIN ?= $(HOME)/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin
WINMAC_LIB := .build/winmac/debug/libwinmac_shader.rlib
NATIVE := .build/native-compiler.o .build/native-flow.o .build/frontend.a
.PHONY: native-scan
native-scan: .build/native-scan
	@$< "$(CONTAINERS)"
WINMAC_SHADER := vendor/WinMac/crates/winmac-shader
$(WINMAC_LIB): vendor/WinMac/Cargo.lock vendor/WinMac/Cargo.toml $(WINMAC_SHADER)/Cargo.toml $(WINMAC_SHADER)/build.rs $(shell find $(WINMAC_SHADER)/src -name '*.rs' 2>/dev/null) | .build
	PATH="$(RUST_BIN):$$PATH" CARGO_PROFILE_DEV_OPT_LEVEL=2 cargo build --offline --locked --manifest-path vendor/WinMac/Cargo.toml -p winmac-shader --target-dir .build/winmac
FRONTEND := compiler/frontend.rs compiler/audit.rs compiler/mesh.rs compiler/alpha_extra.rs compiler/vbatch.rs compiler/glare.rs compiler/entity.rs compiler/flow.rs
.build/frontend.a: $(FRONTEND) $(WINMAC_LIB)
	PATH="$(RUST_BIN):$$PATH" rustc --edition 2024 --crate-type staticlib -O -L dependency=.build/winmac/debug/deps --extern winmac_shader=$(WINMAC_LIB) $< -o $@
.build/native-flow.o: compiler/flow.cpp compiler/compiler.h compiler/integer.h compiler/floating.h | .build
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -c $< -o $@
.build/native-compiler.o: compiler/compiler.cpp | .build
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -c $< -o $@
.build/native-scan: .build/inst-native-scan.o $(NATIVE)
	$(OFFLINE_CXX) $^ -framework Foundation -framework Metal -o $@
-include .build/inst-native-scan.d .build/native-compiler.d

# Reuse Wine and the cross tools, but keep build outputs and the prefix local to .build.
PROFILE ?= $(CURDIR)/.build/profile.tsv
.PHONY: hot
hot:
	@test -s "$(PROFILE)" || { echo 'No profile; run make live-profile first.' >&2; exit 1; }
	@python3 compiler/inst/benchmark.py --hot "$(PROFILE)"

.PHONY: blockers
blockers: .build/native-scan
	@python3 -B compiler/inst/blockers.py --scanner $< --containers "$(CONTAINERS)" "$(PROFILE)"

LIVE_STAGE := .build/live-winmac
LIVE_BRIDGE := $(LIVE_STAGE)/target/metal-arm64/aarch64-unix/winmac_metal.so
LIVE_TOOLS := $(CURDIR)/vendor/WinMac/target
LIVE_ENV := PATH="$(RUST_BIN):$$PATH" RUSTUP_TOOLCHAIN=1.98.1 \
    WINMAC_LLVM_MINGW="$(LIVE_TOOLS)/llvm-mingw" \
    WINMAC_ARM64EC_SDK="$(HOME)/Library/Caches/winmac-macos-arm64/arm64ec-sdk" \
    CARGO_TARGET_DIR="$(CURDIR)/.build/live-target"

# Recheck the patch list (including removals) without invalidating unchanged builds.
.PHONY: live-check-stage
$(LIVE_STAGE)/.staged: live-check-stage | .build
	@set -e; \
	pin=$$(git rev-parse HEAD:vendor/WinMac); \
	test "$$(git -C vendor/WinMac rev-parse HEAD)" = "$$pin" || { echo 'Run git submodule update --init vendor/WinMac first.' >&2; exit 1; }; \
	set -- patches/*.patch; \
	test -f "$$1" || { echo 'Missing live patches in patches/' >&2; exit 1; }; \
	inputs=$$(printf '%s\n' "$$pin"; shasum -a 256 "$$@"); \
	if test -f $@ && test "$$(cat $@)" = "$$inputs"; then exit 0; fi; \
	stage=$$(mktemp -d .build/live-stage.XXXXXX); \
	trap 'rm -rf "$$stage"' EXIT; \
	git -C vendor/WinMac archive "$$pin" > "$$stage/source.tar"; \
	tar -xmf "$$stage/source.tar" -C "$$stage"; rm "$$stage/source.tar"; \
	unset GIT_DIR GIT_WORK_TREE; \
	export GIT_CEILING_DIRECTORIES="$$(cd .build && pwd -P)"; \
	for patch in "$$@"; do git -C "$$stage" apply < "$$patch"; done; \
	printf '%s\n' "$$inputs" > "$$stage/.staged"; \
	rm -rf .build/live-winmac; mv "$$stage" .build/live-winmac

.PHONY: live-build live-guest
live-build: live-guest $(LIVE_BRIDGE)
live-guest: $(LIVE_STAGE)/.staged
	cd $(LIVE_STAGE) && $(LIVE_ENV) cargo build --offline --locked --release -p winmac --target arm64ec-pc-windows-msvc

$(LIVE_BRIDGE): $(LIVE_STAGE)/.staged $(NATIVE) .build/inst-live.o .build/inst-profile.o .build/inst-graphics.o compiler/live.h
	cd $(LIVE_STAGE) && MARTINI_ROOT="$(CURDIR)" WINMAC_BRIDGE_ARCH=arm64 \
	    sh tools/macos/metal-bridge.sh target/metal-arm64 "$(LIVE_TOOLS)/llvm-mingw/bin/arm64ec-w64-mingw32-clang"
-include .build/inst-live.d .build/inst-profile.d .build/inst-graphics.d .build/live-test.d .build/live-bridge-test.d

.PHONY: live-bridge-test
live-bridge-test: .build/live-bridge-test
	@set -e; for queue in 0 1; do \
	    WINMAC_METAL4_CMD=$$queue WINMAC_METAL_COMPLETION_EARLY=0 MARTINI_SAMPLE_EVERY=1 MARTINI_SHADER= MARTINI_WARMUP=0 \
	        WINMAC_MSC_LIB=/usr/local/lib/libmetalirconverter.dylib \
	        $< "$(CONTAINERS)" "$(LIVE_BRIDGE)"; \
	done
.build/live-bridge-test: tests/live.mm $(LIVE_BRIDGE) $(NATIVE)
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -fobjc-arc -iquote compiler $< $(NATIVE) $(LIVE_BRIDGE) -Wl,-rpath,$(CURDIR)/$(dir $(LIVE_BRIDGE)) -framework Foundation -framework Metal -o $@

.PHONY: live-test
live-test: .build/live-test
	@$< "$(CONTAINERS)"
.build/live-test: tests/live.mm .build/inst-live.o .build/inst-profile.o .build/inst-graphics.o $(NATIVE)
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -fobjc-arc -iquote compiler $< .build/inst-live.o .build/inst-profile.o .build/inst-graphics.o $(NATIVE) -framework Foundation -framework Metal -o $@

.PHONY: live live-profile live-game
live-game:
	@test -n "$$GAME" || { echo 'Usage: make live[-profile] GAME="/path/to/game.exe"' >&2; exit 2; }
	@test -f "$$GAME" || { echo "Game executable not found: $$GAME" >&2; exit 1; }

# Same fidelity baseline for play and profiling. Explicit launch overrides win.
live live-profile: export WINMAC_CONSOLE ?= series-x
live live-profile: export WINMAC_OUTPUT ?= 1920x1080
live live-profile: export WINMAC_UPSCALER ?= own
live live-profile: export WINMAC_UPSCALER_MODE ?= quality
live live-profile: export WINMAC_CROWD_DENSITY ?= 1
live live-profile: export WINMAC_TRAFFIC_DENSITY ?= 1
live live-profile: export WINMAC_DRAW_SCALE ?= 1
live live-profile: export WINMAC_METAL_TEX_MIP_DROP ?= 0
live live-profile: export WINMAC_CONSERVATIVE_GRID ?= 1
live live-profile: export RAYS ?= 1
# Full-density Series X scenes can exceed WinMac's 256 MiB default on 16 GB Macs.
live live-profile: export WINMAC_METAL_RT_POSITIONS_MB ?= 512
live live-profile: export WINMAC_FAST_MATH ?= 0
live live-profile: export WINMAC_FAST_FLUSH ?= 0
live live-profile: export WINMAC_FAST_MINMAX ?= 0
live live-profile: export WINMAC_FAST_LEGACY_MUL ?= 0
live live-profile: export WINMAC_DXIL_FAST_MATH ?= 0
live live-profile: export WINMAC_METAL_BARRIER_FILTER ?= 0
live live-profile: export WINMAC_METAL_SCOPED_BARRIERS ?= 0
# Keep WinMac's targeted exposure barrier when allowing the title's dispatches to overlap.
live live-profile: export WINMAC_METAL_SERIAL_COMPUTE ?= 0
live live-profile: export WINMAC_METAL_BARRIER_AFTER_PIPES ?= d511f57ab09c0a90
live live-profile: export WINMAC_UPLOAD_ASSIST ?= 1
live live-profile: export WINMAC_METAL_CONCURRENT_RUN ?= 0
live live-profile: export WINMAC_LIVE_BUDGET ?= 0
live live-profile: live-game live-build
	@set -e; \
	case "$$GAME" in /*) ;; *) GAME="$$PWD/$$GAME" ;; esac; \
	unset WINMAC_METAL_DLL WINMAC_METAL_DYLIB WINEDLLPATH WINMAC_METAL; \
	unset MARTINI_PROFILE WINMAC_METAL_GPU_TIMES; \
	if test "$@" = live-profile; then \
	    export MARTINI_PROFILE="$(abspath $(PROFILE))" WINMAC_FRAME_BUDGET=observe WINMAC_METAL_STATS=1; \
	    export WINMAC_RENDER_SIZE_LOG=1 WINMAC_LOG="$${WINMAC_LOG:-info}"; \
	fi; \
	export $(LIVE_ENV) WINMAC_WINE_ARM64=1 WINMAC_ARM64EC=1; \
	export MARTINI_ROOT="$(CURDIR)" WINMAC_METAL_CC="$$WINMAC_LLVM_MINGW/bin/arm64ec-w64-mingw32-clang"; \
	export WINE="$(LIVE_TOOLS)/wine-arm64/bin/wine" WINEPREFIX="$(CURDIR)/.build/live-prefix"; \
	export _WINMAC_WIN_BUILT=1 WINMAC_GPU=metal WINMAC_METAL_LATE_ENTRIES=0 WINMAC_METALFX_FG=0 BRIDGE_DIR=metal-arm64; \
	if test ! -f "$$WINEPREFIX/.martini-configured"; then \
	    WINEDEBUG=-all WINEMSYNC=1 LMISXH_AKMOCL_EFLAGS=0 WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d" "$$WINE" reg add 'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d xtajit64.dll /f; \
	    touch "$$WINEPREFIX/.martini-configured"; \
	fi; \
	exec $(LIVE_STAGE)/tools/macos/repro-native.sh "$$GAME"

# Whole-shader comparisons need Apple's Metal Shader Converter SDK.
SHADERS ?= $(HOME)/Library/Caches/Martini/shaders
.PHONY: replay
replay: .build/replay
	@.build/replay "$(SHADERS)" "$(SAMPLES)" "$(CONTAINERS)"
.build/inst-replay.o: compiler/inst/replay.mm | .build
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -fobjc-arc -iquote compiler -isystem /usr/local/include -c $< -o $@
.build/replay: .build/inst-replay.o $(NATIVE)
	$(OFFLINE_CXX) .build/inst-replay.o $(NATIVE) -o $@ -framework Metal -framework Foundation -L/usr/local/lib -Wl,-rpath,/usr/local/lib -lmetalirconverter
-include .build/inst-replay.d

.PHONY: native-test
native-test: .build/native-test .build/flow-unit
	@CONTAINERS="$(CONTAINERS)" .build/flow-unit
	@$< "$(CONTAINERS)"
.build/flow-unit: $(FRONTEND) $(WINMAC_LIB)
	PATH="$(RUST_BIN):$$PATH" rustc --edition 2024 --test -L dependency=.build/winmac/debug/deps --extern winmac_shader=$(WINMAC_LIB) $< -o $@
.build/native-test: tests/native.cpp compiler/compiler.h $(NATIVE)
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) $< $(NATIVE) -o $@

.PHONY: images
images: .build/images
	@$< "$(CONTAINERS)" "$(SAMPLES)"
.build/images: .build/inst-images.o $(NATIVE)
	$(OFFLINE_CXX) $^ -framework Foundation -framework Metal -o $@
-include .build/inst-images.d

# Original Xbox container prefix, not a translated cache key. The offline
# fixture specializes root constants to zero except user dwords 5 = 16 and 8 = 4.
XBOX ?= d03e92d301
.PHONY: native
native: .build/native-scan
	@$< "$(CONTAINERS)" "$(XBOX)"

# Read-only private Metal properties are opt-in, never dispatch conditions.
PRIVATE ?= 0
.PHONY: probe
probe: .build/probe
	@$< "$(CONTAINERS)" "$(SAMPLES)" "$(PRIVATE)"
.build/probe: .build/inst-probe.o $(NATIVE)
	$(OFFLINE_CXX) $^ -framework Foundation -framework Metal -o $@
-include .build/inst-probe.d

.PHONY: coverage
coverage: .build/native-scan
	@$< "$(CONTAINERS)" --coverage

# Lint all offline translation units, even if an earlier one has findings.
.PHONY: lint
lint: $(WINMAC_LIB)
	"$(RUST_BIN)/rustfmt" --edition 2024 --check compiler/frontend.rs
	"$(RUST_BIN)/clippy-driver" --edition 2024 --crate-type staticlib --emit metadata -D warnings -L dependency=.build/winmac/debug/deps --extern winmac_shader=$(WINMAC_LIB) compiler/frontend.rs -o .build/clippy.rmeta
	clang-format -style='{BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 110}' --dry-run --Werror compiler/*.cpp compiler/*.h compiler/inst/*.mm tests/*.cpp
	@status=0; sdk=$$(xcrun --show-sdk-path) || exit 1; \
	for src in compiler/*.cpp compiler/inst/*.mm tests/*.cpp; do \
	    case "$$src" in *.mm) arc=-fobjc-arc;; *) arc=;; esac; \
	    clang-tidy "$$src" -- -std=c++23 -isysroot "$$sdk" -iquote compiler $$arc -isystem /usr/local/include || status=1; \
	done; exit $$status
