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

sources := $(wildcard render_pass/*.cpp) profiler/profiler.cpp
programs := $(wildcard tests/*.cpp) profiler/analyze.cpp
files := $(sources) $(programs) $(wildcard render_pass/*.h profiler/*.h tests/*.h)
objects := $(sources:%.cpp=.build/%.o)
library := .build/libmartini.a
log = @printf '[%s] %-9s %s\n' "$$(date +%T)" '$(1)' '$(2)'
include scenario/scenes.mk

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

test: .build/pass .build/profile-test .build/analyze
	$(call log,TEST,$<)
	@MARTINI_JIT=0 $<
	@MARTINI_JIT=1 $<
	@set -eo pipefail; dir=$$(mktemp -d .build/trace-test.XXXXXX); \
	    MARTINI_JIT=1 MARTINI_TRACE="$$dir/test.trace" .build/profile-test; \
	    .build/analyze "$$dir/test.trace" | awk -F, 'NR==2 {ok=($$1==2 && $$6==40 && $$10==25 && $$12==10 && $$13==2)} END {exit !ok}'; \
	    .build/analyze "$$dir/test.trace" --events | awk -F, '$$1=="execute" {n++} END {exit (n!=400)}'; \
	    .build/analyze "$$dir/test.trace" --layouts | awk -F, 'NR>1 && $$6>0 {ok=1} END {exit !ok}'; \
	    ! .build/analyze /dev/null

.build/profile-test: .build/tests/profiler.o $(library)
	$(call log,LINK,$@)
	@$(CXX) -isysroot $(SDK) $(LDFLAGS) $^ $(LLVM_LIBS) -o $@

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
score_config := {Checks: "-*,$(metric)", HeaderFilterRegex: "(^|/)(render_pass|profiler|tests)/.*", \
                 CheckOptions: {$(metric).Threshold: "0", $(metric).DescribeBasicIncrements: "false"}}
complexity:
	$(call log,SCORES,Cognitive complexity by function)
	@set -o pipefail; $(TIDY) --quiet --config='$(score_config)' $(sources) $(programs) \
	    -- $(FLAGS) $(CPPFLAGS) | awk '/has cognitive complexity of/ {print $$9, $$4, $$1}' | sort -u | sort -nr

# ORC entry points have no Clang UBSan function-type prefix. Keep all other UB checks.
sanitize: .build/sanitized
	$(call log,SANITIZE,$<)
	@MARTINI_JIT=1 MARTINI_JIT_STATS=1 $<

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
bridge_root := .build/profile-bridge
bridge_so := $(bridge_root)/aarch64-unix/winmac_metal.so
bridge_dll := $(bridge_root)/aarch64-windows/winmac_metal.dll
profile_root := .build/profile-winmac
profile_target := arm64ec-pc-windows-msvc

.PHONY: profile-winmac profile preflight
preflight:
	@test "$$(git rev-parse :$(winmac))" = "$(bridge_rev)" && test ! -L .build
	@! pgrep -if '[/]winmac\.exe|[g]ame_scarlett_master\.exe' >/dev/null || \
	    { echo 'Refusing a build during gameplay.' >&2; exit 1; }

profile: profile-winmac bridge .build/analyze

# Build with CARGO_TARGET_DIR; the upstream launcher accepts this directory
# with _WINMAC_WIN_BUILT=1 and WINMAC_NATIVE_PREBUILD=0 (no stock rebuild).
profile-winmac: preflight $(profile_patch)
	$(call log,WINMAC,Staging instrumented ARM64EC executable)
	@test ! -L $(profile_root) && mkdir -p $(profile_root)
	@set -eo pipefail; \
	    stage=$$(mktemp -d $(profile_root)/stage.XXXXXX); \
	    trap 'rm -rf "$$stage"' EXIT; \
	    git -C $(winmac) archive $(bridge_rev) | tar -xf - -C "$$stage"; \
	    git apply --whitespace=error --directory="$$stage" --include="$$stage/crates/*" $(profile_patch); \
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
bridge: preflight $(library) $(bridge_patch) $(profile_patch)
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
	    grep -q martini_profile_init "$$stage/tools/macos/metal-bridge.sh"; \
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
	    $(library) .build/pass .build/benchmark .build/sanitized .build/analyze .build/profile-test

help:
	@printf '%s\n' 'make [-j4] check   Format check, clang-tidy and native tests (default)' \
	    'make build         Build .build/libmartini.a' \
	    'make bridge        Build and sign the isolated Metal 4 bridge in $(bridge_root)' \
	    '                   Enable at runtime: MARTINI_JIT=1 [MARTINI_JIT_STATS=1]' \
	    'make profile       Isolated staged ARM64EC WinMac + profiling bridge + .build/analyze' \
	    '                   MARTINI_TRACE=/absolute/new.trace MARTINI_JIT=1 MARTINI_MODE=blocks' \
	    '                   Modes: blocks (12s warmup then 8s blocks), frozen, adaptive (default)' \
	    '                   Interpreter only: MARTINI_JIT=0. Deep: MARTINI_DEEP=1 WINMAC_METAL_GPU_TIMES=1' \
	    '                   .build/analyze TRACE [--events|--layouts] writes CSV, diagnostics to stderr' \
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
