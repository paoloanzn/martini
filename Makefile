# Apple Silicon, GNU Make 3.81+, Homebrew LLVM. Only Martini sources enter these rules.
SHELL := /bin/bash
.DEFAULT_GOAL := check
.DELETE_ON_ERROR:

LLVM_CONFIG ?= /opt/homebrew/opt/llvm/bin/llvm-config
LLVM_BIN := $(shell $(LLVM_CONFIG) --bindir)
CXX := $(LLVM_BIN)/clang++
TIDY := $(LLVM_BIN)/clang-tidy
FORMAT := $(LLVM_BIN)/clang-format
SDK := $(shell xcrun --show-sdk-path)
FLAGS := -std=c++20 -isysroot $(SDK) -I. -isystem $(shell $(LLVM_CONFIG) --includedir) \
         -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror
CXXFLAGS ?= -O3 -gline-tables-only
LLVM_LIBS := $(shell $(LLVM_CONFIG) --ldflags --link-shared --libs orcjit native)

sources := $(wildcard render_pass/*.cpp tile_graph/*.cpp) profiler/profiler.cpp
# The stand-in is Windows code; scenario/Makefile builds it.
programs := $(filter-out tests/scene_standin.cpp,$(wildcard tests/*.cpp)) profiler/analyze.cpp
files := $(sources) $(programs) $(wildcard render_pass/*.h profiler/*.h tests/*.h tile_graph/*.h tests/*.m)
objects := $(sources:%.cpp=.build/%.o)
library := .build/libmartini.a
log = @printf '[%s] %-9s %s\n' "$$(date +%T)" '$(1)' '$(2)'
include scenario/Makefile

.PHONY: build check test bench format format-check lint clean help log
build: $(library)
check: format-check lint test
	$(call log,OK,Martini checks passed)

$(library): $(objects)
	$(call log,AR,$@)
	@$(LLVM_BIN)/llvm-ar rcs $@ $^

.build/%.o: %.cpp Makefile
	$(call log,CXX,$<)
	@mkdir -p $(@D)
	@$(CXX) $(FLAGS) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

.build/%: .build/tests/%.o $(library)
	$(call log,LINK,$@)
	@$(CXX) -isysroot $(SDK) $(LDFLAGS) $^ $(LLVM_LIBS) -o $@

test_objects := $(programs:%.cpp=.build/%.o)
.SECONDARY: $(test_objects)
-include $(objects:.o=.d) $(test_objects:.o=.d)

.build/analyze: .build/profiler/analyze.o
	$(call log,LINK,$@)
	@$(CXX) -isysroot $(SDK) $(LDFLAGS) $^ -o $@

test: .build/pass .build/profile-test .build/analyze .build/model .build/graph
	@.build/model
	@.build/graph
	$(call log,TEST,$<)
	@MARTINI_JIT=0 $<
	@MARTINI_JIT=1 $<
	@set -eo pipefail; dir=$$(mktemp -d .build/trace-test.XXXXXX); \
	    MARTINI_JIT=1 MARTINI_TRACE="$$dir/test.trace" .build/profile-test; \
	    .build/analyze "$$dir/test.trace" | awk -F, 'NR==1 {for(i=1;i<=NF;i++) if (seen[$$i]++) exit 1} NR==2 {ok=($$1==2 && $$6==40 && $$10==26 && $$12==9 && $$13==2)} END {exit !ok}'; \
	    .build/analyze "$$dir/test.trace" --operations | grep -Fx '3,123,0,2,1,125000,125000,125000,125000'; \
	    .build/analyze "$$dir/test.trace" --plans | grep -Fx '19,8,1,2100000,2000000,100000'; \
	    .build/analyze "$$dir/test.trace" --events | awk -F, '$$1=="execute" {n++} $$1=="producer" {p++} $$1=="footprint" && $$6 {f++} $$1=="thread" && $$8>=512 {w++} $$1=="pc" {pc++} END {exit !(n==400 && p==396 && f && w && pc)}'; \
	    .build/analyze "$$dir/test.trace" --dispatches | awk -F, '$$5==456 && $$19==0 && $$20==1 {hit++} END {exit !hit}'; \
	    .build/analyze "$$dir/test.trace" --gaps | awk -F, '$$1==2 && $$4==3 && $$8==1 {g++} END {exit !g}'; \
	    .build/analyze "$$dir/test.trace" --layouts | awk -F, 'NR>1 && $$6>0 {ok=1} END {exit !ok}'; \
	    ! .build/analyze /dev/null

.build/profile-test: .build/tests/profiler.o $(library)
	$(call log,LINK,$@)
	@$(CXX) -isysroot $(SDK) $(LDFLAGS) $^ $(LLVM_LIBS) -o $@

.PHONY: metal-test
metal-test: preflight bridge .build/finish-test .build/tile-bridge-test .build/analyze
	@.build/finish-test
	@set -eo pipefail; dir=$$(mktemp -d .build/tile-test.XXXXXX); \
	    export WINMAC_METAL_NO_CACHE=1 WINMAC_METAL4_CMD=1 WINMAC_METAL_GPU_TIMES=0; \
	    export WINMAC_MTL4_FX=1 WINMAC_METALFX_FG=0 WINMAC_METALFX_FG_PASS_CAPTURE=0; \
	    export WINMAC_METAL_SINGLE_CLAMP=1 WINMAC_METAL_DIRECT_INDIRECT_COMPUTE=0 MARTINI_COMPUTE=0; \
	    export WINMAC_METALFX_FG_PROJECT=0 WINMAC_METALFX_FG_UI_SPLIT=0; \
	    for mode in observe verify adaptive; do \
	        MARTINI_TILEGRAPH=$$mode MARTINI_TRACE="$(CURDIR)/$$dir/$$mode.trace" \
	            .build/tile-bridge-test $(bridge_so) | tee "$$dir/$$mode.hash"; \
	        cmp "$$dir/observe.hash" "$$dir/$$mode.hash"; \
	    done; \
	    .build/analyze "$$dir/verify.trace" --events | awk -F, '$$1=="tile_plan" && $$7>0 {seen[$$8]++} END {exit !(seen[5] && seen[6])}'; \
	    .build/analyze "$$dir/adaptive.trace" --plans | awk -F, '$$2+0>0 && $$4 && $$5 {seen++} END {exit !seen}'; \
	    MARTINI_TILEGRAPH=adaptive MARTINI_COMPUTE=1 MARTINI_WAVE=1 MARTINI_DISPATCH=all WINMAC_METAL_GPU_TIMES=1 MARTINI_TRACE="$(CURDIR)/$$dir/counters.trace" \
	        .build/tile-bridge-test $(bridge_so) | cmp "$$dir/observe.hash" -; \
	    .build/analyze "$$dir/counters.trace" --operations | awk -F, 'NR>1 && $$6>0 {seen++} END {exit !seen}'; \
	    .build/analyze "$$dir/counters.trace" --dispatches | awk -F, 'NR>1 {n++; if ($$19!=1 || $$11!=32) bad++; timed+=($$7>0)} END {exit !(n==41 && !bad && timed>0)}'; \
	    .build/analyze "$$dir/counters.trace" --events | awk -F, '$$1=="tile_plan" && $$8!=9 && $$8!=10 {exit 1}'; \
	    .build/analyze "$$dir/counters.trace" --events | awk -F, '$$1=="clamp" && $$4==38 && $$8==1 {hit++} $$1=="clamp" && !$$8 {fallback++} $$1=="dispatch" {n++} $$1=="grid" && $$8==37 && $$4==4294967333 {grid++} END {exit !(hit && fallback && grid && n==41)}'; \
	    echo "PASS: both rewrites, 38 indirect dispatches, direct and multi-record fallback, identical outputs in $$dir"

.build/tile-bridge-test: tests/tile_bridge.m tile_graph/wave.h Makefile
.build/finish-test: tests/finish.m tile_graph/finish.h Makefile
.build/finish-test .build/tile-bridge-test:
	@mkdir -p $(@D)
	@xcrun clang -O2 -Wall -Wextra -Werror -fobjc-arc -I. -framework Foundation -framework Metal $< -o $@

bench: .build/benchmark
	$(call log,BENCH,$<)
	@$<

format:
	$(call log,FORMAT,Martini sources)
	@$(FORMAT) -i $(files)

format-check:
	$(call log,FORMAT,Checking style)
	@$(FORMAT) --dry-run --Werror $(files)

# One invocation per translation unit keeps diagnostics live and lets make -j control memory.
tidy_jobs := $(addprefix lint/,$(sources) $(programs))
.PHONY: $(tidy_jobs) verify-config
verify-config:
	@$(TIDY) --config-file=.clang-tidy --verify-config

lint: $(tidy_jobs)
$(tidy_jobs): lint/%: % | verify-config
	$(call log,TIDY,$<)
	@$(TIDY) --quiet $< -- $(FLAGS) $(CPPFLAGS)

# Report nonzero scores separately. The actual enforcement threshold lives in .clang-tidy.
.PHONY: complexity sanitize
metric := readability-function-cognitive-complexity
score_config := {Checks: "-*,$(metric)", HeaderFilterRegex: "(^|/)(render_pass|profiler|scenario|tile_graph|tests)/.*", \
                 CheckOptions: {$(metric).Threshold: "0", $(metric).DescribeBasicIncrements: "false"}}
complexity:
	$(call log,SCORES,Cognitive complexity by function)
	@set -o pipefail; $(TIDY) --quiet --config='$(score_config)' $(sources) $(programs) \
	    -- $(FLAGS) $(CPPFLAGS) | awk '/has cognitive complexity of/ {print $$9, $$4, $$1}' | sort -u | sort -nr

# ORC entry points have no Clang UBSan function-type prefix. Keep all other UB checks.
sanitize: .build/sanitized .build/sanitize-model .build/sanitize-graph
	$(call log,SANITIZE,$<)
	@MARTINI_JIT=1 MARTINI_JIT_STATS=1 $<
	@.build/sanitize-model
	@.build/sanitize-graph

.build/sanitize-%: tests/%.cpp tile_graph/model.cpp tile_graph/compiler.cpp profiler/profiler.cpp $(filter %.h,$(files)) Makefile
	$(call log,CXX,$@)
	@mkdir -p $(@D)
	@$(CXX) $(FLAGS) $(CPPFLAGS) -O1 -gline-tables-only -fno-omit-frame-pointer \
	    -fsanitize=address,undefined -fno-sanitize-recover=all $(filter %.cpp,$^) $(LDFLAGS) -o $@

.build/sanitized: $(sources) tests/pass.cpp $(filter %.h,$(files)) Makefile
	$(call log,CXX,$@)
	@mkdir -p $(@D)
	@$(CXX) $(FLAGS) $(CPPFLAGS) -O1 -gline-tables-only -fno-omit-frame-pointer \
	    -fsanitize=address,undefined -fno-sanitize=function -fno-sanitize-recover=all \
	    $(filter %.cpp,$^) $(LDFLAGS) $(LLVM_LIBS) -o $@

# Build only from the pinned Git object. The patch also depends on command IDs and
# pre-switch bookkeeping outside its hunks, so require review when WinMac changes.
winmac := vendor/WinMac
bridge_patch := patches/metal4-render-pass.patch
bridge_rev := 54821e14e7588f72310a304f45ef5698b7982ac4
bridge_cc := $(CURDIR)/$(winmac)/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang
profile_patch := patches/winmac-profiler.patch
tile_patch := patches/tile-graph.patch
flight_patch := patches/flight.patch
bridge_root := .build/flight-bridge
bridge_so := $(bridge_root)/aarch64-unix/winmac_metal.so
bridge_dll := $(bridge_root)/aarch64-windows/winmac_metal.dll
profile_root := .build/flight-winmac
profile_target := arm64ec-pc-windows-msvc

.PHONY: profile-winmac profile preflight
preflight:
	@test "$$(git rev-parse :$(winmac))" = "$(bridge_rev)" && test ! -L .build
	@! pgrep -if '[/]winmac\.exe|[g]ame_scarlett_master\.exe' >/dev/null || \
	    { echo 'Refusing a build during gameplay.' >&2; exit 1; }

profile: profile-winmac bridge .build/analyze

# Build with CARGO_TARGET_DIR; the upstream launcher accepts this directory
# with _WINMAC_WIN_BUILT=1 and WINMAC_NATIVE_PREBUILD=0 (no stock rebuild).
profile-winmac: preflight $(profile_patch) $(flight_patch)
	$(call log,WINMAC,Staging instrumented ARM64EC executable)
	@test ! -L $(profile_root) && mkdir -p $(profile_root)
	@set -eo pipefail; \
	    stage=$$(mktemp -d $(profile_root)/stage.XXXXXX); \
	    trap 'rm -rf "$$stage"' EXIT; \
	    git -C $(winmac) archive $(bridge_rev) | tar -xf - -C "$$stage"; \
	    git apply --whitespace=error --directory="$$stage" --include="$$stage/crates/*" $(profile_patch); \
	    git apply --whitespace=error --directory="$$stage" --include="$$stage/crates/*" $(flight_patch); \
	    grep -q 'fn martini_cache' "$$stage/crates/winmac-gpu/src/metal/mod.rs"; \
	    grep -q 'pub(crate) mod profile' "$$stage/crates/winmac-gpu/src/metal/mod.rs"; \
	    cd "$$stage"; \
	    PATH="/opt/homebrew/opt/rustup/bin:$$PATH" WINMAC_WINE_ARM64=1 WINMAC_GPU=metal \
	        WINMAC_LLVM_MINGW="$(CURDIR)/$(winmac)/target/llvm-mingw" CARGO_NET_OFFLINE=true \
	        CARGO_TARGET_DIR="$(CURDIR)/$(profile_root)" cargo build --frozen --release -j4 \
	        -p winmac --target $(profile_target)
	@$(LLVM_BIN)/llvm-readobj --file-headers $(profile_root)/$(profile_target)/release/winmac.exe | grep -q 'Format: COFF-ARM64EC'

# Optional host evidence. Restrict sampling to the isolated executable; never
# attach to an arbitrary PID or reuse a capture path. No privilege escalation.
.PHONY: sample
sample:
	@set -eu; pid="$$PID"; case "$$pid" in ''|*[!0-9]*) exit 2;; esac; \
	    lsof -nP -a -p "$$pid" -d txt -Fn | grep -Fxq 'n$(CURDIR)/$(profile_root)/$(profile_target)/release/winmac.exe' || \
	        { echo 'PID is not running the isolated WinMac executable' >&2; exit 1; }; \
	    dir=$$(mktemp -d .build/stacks.XXXXXX); date -u; \
	    /usr/bin/sample "$$pid" 3 2 -file "$$dir/stacks.txt"; date -u

.PHONY: bridge
bridge: preflight $(library) $(bridge_patch) $(profile_patch) $(tile_patch) $(flight_patch)
	$(call log,PATCH,$(bridge_patch))
	@test "$$(git rev-parse :$(winmac))" = "$(bridge_rev)" || \
	    { echo 'WinMac pin changed: review $(bridge_patch) and bridge_rev first.' >&2; exit 1; }
	@test -x "$(bridge_cc)" || { echo 'Missing ARM64EC compiler: $(bridge_cc)' >&2; exit 1; }
	@test ! -L .build && test ! -L $(bridge_root)
	@mkdir -p $(bridge_root)
	@test -z "$$(find $(bridge_root) -type l -print -quit)" || \
	    { echo 'Refusing to build into a bridge tree containing symlinks.' >&2; exit 1; }
	@set -eo pipefail; \
	    stage=$$(mktemp -d $(bridge_root)/stage.XXXXXX); \
	    trap 'rm -rf "$$stage"' EXIT; \
	    git -C $(winmac) archive $(bridge_rev) tools/macos/metal-bridge.sh tools/metal/bridge \
	        'tools/metal/frame-replay/*.h' 'tools/metal/fg-projection/*.h' | tar -xf - -C "$$stage"; \
	    git apply --whitespace=error --directory="$$stage" $(bridge_patch); \
	    git apply --whitespace=error --directory="$$stage" --include="$$stage/tools/*" $(profile_patch); \
	    git apply --whitespace=error --directory="$$stage" $(tile_patch); \
	    git apply --whitespace=error --directory="$$stage" --include="$$stage/tools/*" $(flight_patch); \
	    grep -q tile_compile "$$stage/tools/metal/bridge/mtl4-cmd-submit.h"; \
	    printf '[%s] BRIDGE    arm64 + arm64ec\n' "$$(date +%T)"; \
	    git apply --whitespace=error --directory="$$stage" $(scene_patch); \
	    MARTINI_ROOT="$(CURDIR)" LLVM_CONFIG="$(LLVM_CONFIG)" WINMAC_BRIDGE_ARCH=arm64 \
	        WINMAC_BUILD_FSR4=0 sh "$$stage/tools/macos/metal-bridge.sh" \
	        "$(CURDIR)/$(bridge_root)" "$(bridge_cc)"
	@codesign --verify --strict $(bridge_so)
	@cmp $(bridge_so) $(bridge_root)/arm64-unix/winmac_metal.dylib
	@lipo -verify_arch arm64 $(bridge_so)
	@$(LLVM_BIN)/llvm-readobj --file-headers $(bridge_dll) | grep -q 'Format: COFF-ARM64EC'
	@otool -L $(bridge_so) | grep -q libLLVM
	$(call log,OK,Experimental bridge: $(bridge_so))

# Optional transcript. Keep live output and the original build's exit status.
GOAL ?= check
log:
	@mkdir -p .build
	@set -o pipefail; $(MAKE) $(GOAL) 2>&1 | tee .build/latest.log

clean:
	@test ! -L .build
	@rm -rf $(bridge_root)
	@rm -f $(objects) $(objects:.o=.d) $(test_objects) $(test_objects:.o=.d) \
	    $(library) .build/pass .build/benchmark .build/sanitized .build/analyze .build/profile-test \
	    .build/finish-test .build/graph .build/model .build/sanitize-graph .build/sanitize-model

help:
	@printf '%s\n' 'make [-j4] check   Format check, clang-tidy and native tests (default)' \
	    'make build         Build .build/libmartini.a' \
	    'make bridge        Build and sign the isolated Metal 4 bridge in $(bridge_root)' \
	    '                   Enable at runtime: MARTINI_JIT=1 [MARTINI_JIT_STATS=1]' \
	    '                   MARTINI_TILEGRAPH=observe|adaptive (off by default); verify for tests only' \
	    '                   GPU_TIMES instrumentation forces adaptive to observe only' \
	    'make metal-test    Offscreen kernel differential + original/forced/adaptive bridge checks' \
	    'make profile       Isolated staged ARM64EC WinMac + profiling bridge + .build/analyze' \
	    '                   MARTINI_TRACE=/absolute/new.trace MARTINI_JIT=1 MARTINI_MODE=blocks' \
	    '                   Modes: blocks (12s warmup then 8s blocks), frozen, adaptive (default)' \
	    '                   Interpreter only: MARTINI_JIT=0. Deep: MARTINI_DEEP=1 WINMAC_METAL_GPU_TIMES=1' \
	    '                   MARTINI_MEMORY=1 and MARTINI_COMPUTE=1 (independent, opt-in)' \
	    '                   MARTINI_WAVE=paired|1 (paired comparison or force eligible alternate PSO)' \
	    '                   MARTINI_DISPATCH=sample|all with WINMAC_METAL_GPU_TIMES=1 and tracing' \
	    '                   .build/analyze TRACE [--gaps|--dispatches|--events|--layouts|--operations|--plans] writes CSV' \
	    'make sample PID=N  Optional 3s stack capture from the isolated executable only' \
	    'make scenes        Build all that scenario/run.py needs to play scenes in the title' \
	    'make scene-test    Scene files, director, recorder and report, without the title' \
	    'make scene-plugin-test | scene-bridge-test   Plugin under Wine; recorder through Metal' \
	    'make test | bench  Run native tests or the synthetic replay benchmark' \
	    'make format | lint Format Martini files or run clang-tidy' \
	    'make complexity    Report nonzero function scores, highest first' \
	    'make sanitize      Run native tests with ASan and UBSan on the C++ host' \
	    'make log GOAL=test Stream output and save .build/latest.log' \
	    'make clean         Remove compiled Martini artifacts'
