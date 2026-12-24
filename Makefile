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

sources := $(wildcard render_pass/*.cpp)
programs := $(wildcard tests/*.cpp)
files := $(sources) $(programs) $(wildcard render_pass/*.h tests/*.h)
objects := $(sources:%.cpp=.build/%.o)
library := .build/libmartini.a
log = @printf '[%s] %-9s %s\n' "$$(date +%T)" '$(1)' '$(2)'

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

test: .build/pass
	$(call log,TEST,$<)
	@$<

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
score_config := {Checks: "-*,$(metric)", HeaderFilterRegex: "(^|/)(render_pass|tests)/.*", \
                 CheckOptions: {$(metric).Threshold: "0", $(metric).DescribeBasicIncrements: "false"}}
complexity:
	$(call log,SCORES,Cognitive complexity by function)
	@set -o pipefail; $(TIDY) --quiet --config='$(score_config)' $(sources) $(programs) \
	    -- $(FLAGS) $(CPPFLAGS) | awk '/has cognitive complexity of/ {print $$9, $$4, $$1}' | sort -u | sort -nr

# ORC entry points have no Clang UBSan function-type prefix. Keep all other UB checks.
sanitize: .build/sanitized
	$(call log,SANITIZE,$<)
	@$<

.build/sanitized: $(sources) tests/pass.cpp $(filter %.h,$(files)) Makefile
	$(call log,CXX,$@)
	@mkdir -p $(@D)
	@$(CXX) $(FLAGS) $(CPPFLAGS) -O1 -gline-tables-only -fno-omit-frame-pointer \
	    -fsanitize=address,undefined -fno-sanitize=function -fno-sanitize-recover=all \
	    $(filter %.cpp,$^) $(LDFLAGS) $(LLVM_LIBS) -o $@

# Optional transcript. Keep live output and the original build's exit status.
GOAL ?= check
log:
	@mkdir -p .build
	@set -o pipefail; $(MAKE) $(GOAL) 2>&1 | tee .build/latest.log

clean:
	@rm -f $(objects) $(objects:.o=.d) $(test_objects) $(test_objects:.o=.d) \
	    $(library) .build/pass .build/benchmark .build/sanitized

help:
	@printf '%s\n' 'make [-j4] check   Format check, clang-tidy and native tests (default)' \
	    'make build         Build .build/libmartini.a' \
	    'make test | bench  Run native tests or the synthetic replay benchmark' \
	    'make format | lint Format Martini files or run clang-tidy' \
	    'make complexity    Report nonzero function scores, highest first' \
	    'make sanitize      Run native tests with ASan and UBSan on the C++ host' \
	    'make log GOAL=test Stream output and save .build/latest.log' \
	    'make clean         Remove compiled Martini artifacts'
