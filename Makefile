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

# Offline only. Keep the launcher independent of the local shader caches.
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
.build/frontend.a: compiler/frontend.rs compiler/mesh.rs compiler/alpha_extra.rs compiler/vbatch.rs compiler/glare.rs compiler/entity.rs compiler/flow.rs $(WINMAC_LIB)
	PATH="$(RUST_BIN):$$PATH" rustc --edition 2024 --crate-type staticlib -O -L dependency=.build/winmac/debug/deps --extern winmac_shader=$(WINMAC_LIB) $< -o $@
.build/native-flow.o: compiler/flow.cpp compiler/compiler.h compiler/integer.h compiler/floating.h | .build
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -c $< -o $@
.build/native-compiler.o: compiler/compiler.cpp | .build
	$(OFFLINE_CXX) $(OFFLINE_FLAGS) -c $< -o $@
.build/native-scan: .build/inst-native-scan.o $(NATIVE)
	$(OFFLINE_CXX) $^ -framework Foundation -framework Metal -o $@
-include .build/inst-native-scan.d .build/native-compiler.d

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
native-test: .build/native-test
	@$< "$(CONTAINERS)"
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
