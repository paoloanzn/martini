# Scenes: scripted, measured pieces of the running title. The root Makefile includes this
# file, so run make from the repository root; paths here are relative to it.
# See `make help`, scenario/run.py --help and the examples in scenario/scenes.
scene_winmac := vendor/WinMac
scene_patch := patches/scenario.patch
scene_sources := $(addprefix scenario/,plan.cpp director.cpp recorder.cpp)
sources += $(scene_sources)
objects += $(scene_sources:%.cpp=.build/%.o)
files += $(scene_sources) $(wildcard scenario/*.h) scenario/plugin.cpp tests/scene_standin.cpp

test: run-streams scene-test
bridge: $(scene_patch) scenario/metal.h
.PHONY: scene-paths
scene-paths: # For scenario/run.py: where the bridge and the title's host are built.
	@echo $(bridge_root) $(profile_root)

.PHONY: run-streams
run-streams: .build/streams
	@$<

.PHONY: scene-test
.build/scene-test: .build/tests/scenario.o $(library)
	$(call log,LINK,$@)
	@$(CXX) -isysroot $(SDK) $(LDFLAGS) $^ -o $@

scene-test: .build/scene-test
	$(call log,TEST,$<)
	@$< scenario/scenes/*.scene
	@set -e; dir=$$(mktemp -d "$(CURDIR)/.build/scene.XXXXXX"); MARTINI_SCENE_DIR="$$dir" $<
	@tests/scene_run.py

# The plugin runs inside the title, so it is x86-64 like the title. The stand-in has no title
# code: one process of each kind runs the plugin through a whole session under Wine.
.PHONY: scenes scene-plugin scene-plugin-test scene-bridge-test
scenes: profile scene-plugin .build/streams
wine_tools := $(scene_winmac)/target/llvm-mingw/bin
plugin_flags := -std=c++20 -O2 -I. -static -Wall -Wextra -Wshadow -Werror
plugin_code := scenario/director.cpp scenario/plan.cpp
scene_headers := $(wildcard scenario/*.h) Makefile
scene-plugin: .build/win/director.asi

.build/win/director.asi: scenario/plugin.cpp $(plugin_code) $(scene_headers)
	$(call log,PLUGIN,$@)
	@mkdir -p $(@D)
	@$(wine_tools)/x86_64-w64-mingw32-clang++ $(plugin_flags) -shared $(filter %.cpp,$^) -o $@

.build/win/standin.dll: tests/scene_standin.cpp Makefile
	@mkdir -p $(@D)
	@$(wine_tools)/x86_64-w64-mingw32-clang++ $(plugin_flags) -shared -DSTANDIN_IMAGE $< -o $@

.build/win/standin-%.exe: tests/scene_standin.cpp $(plugin_code) $(scene_headers)
	@mkdir -p $(@D)
	@$(wine_tools)/$*-w64-mingw32-clang++ $(plugin_flags) $(filter %.cpp,$^) -o $@

scene-plugin-test: $(addprefix .build/win/,director.asi standin.dll standin-x86_64.exe standin-arm64ec.exe)
	$(call log,TEST,$<)
	@tests/scene_standin.sh "$(CURDIR)" "$(scene_winmac)/target"

.build/scene-bridge-test: tests/scene_bridge.m scenario/control.h Makefile
	@xcrun clang -O2 -Wall -Wextra -Werror -fobjc-arc -I. -framework Foundation -framework Metal $< -o $@

scene-bridge-test: bridge .build/scene-bridge-test .build/analyze
	$(call log,TEST,$(bridge_so))
	@set -e; dir=$$(mktemp -d "$(CURDIR)/.build/scene.XXXXXX"); \
	    WINMAC_METAL_NO_CACHE=1 WINMAC_METAL4_CMD=1 WINMAC_METAL_GPU_TIMES=0 \
	        MARTINI_TILEGRAPH=verify MARTINI_TRACE="$$dir/bridge.trace" MARTINI_SCENE_DIR="$$dir" \
	        .build/scene-bridge-test $(bridge_so); \
	    awk -F, '$$4==3 && $$12==2 {measured++} {gpu+=$$9} END {exit !(measured==4 && gpu>0)}' "$$dir/frames.csv"; \
	    test "$$(xxd -s 8 -l 4 -p "$$dir/picture-0-0.bgra")" = 0080ffff; \
	    test "$$(stat -f %z "$$dir/picture-0-0.bgra")" = 8200; \
	    test "$$(stat -f %z "$$dir/stream-0-0.mmstream")" = 968; \
	    .build/analyze "$$dir/bridge.trace" --events | awk -F, '$$1=="tile_plan" && $$8%8==5 {on++} END {exit !(on==6)}'; \
	    echo "PASS: frames, picture, stream and the off side through the bridge in $$dir"
