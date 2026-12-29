# Martini

## Martini Launcher

See the [Martini Launcher guide](launch/README.md) for screenshots, scheme setup, profiling, and troubleshooting.

Build and open the macOS development tool from the checkout with Swift 6. Use a macOS 26 or newer SDK for Liquid Glass.

```sh
open "$(./launch/build-app.sh)"
```

In **General**, select a CMake build folder outside the checkout. Choose **Render Test** and turn on **Build before running** to check Metal without a game. New builds use Ninja and need CMake, LLVM, Zydis and Opus. The launcher can also use an existing build.

- Use the toolbar to switch actions or duplicate a scheme for an experiment. Schemes save locally. **⌘B** builds the selected target, **⌘R** runs the current action and **⌘.** stops it.
- For **Run Game**, choose the executable, matching translated libraries and a writable copy of the title data. **Translate Images** uses the same display settings and writes to new, out-of-tree paths. Choose an empty DLL folder to translate all DLLs beside the executable.
- **Pipelines Only** uses the same discovery and cache options as `run_game.sh`. Select **Rebuild from shader inputs** and **Discard cache changes** together for a disposable cold run.
- Search by setting or variable name. **Modified Flags** shows runtime overrides. **⇧⌘L** previews the zsh command. The first scheme picks up paths from the launcher's environment. Runs clear inherited `MARTINI_*` and `MTL_*` values before applying scheme settings.
- **Telemetry** saves each capture in a new folder under `~/Library/Logs/Martini` by default. To use **Open in Frame Graph**, build the viewer once with `./frame_graph/build-app.sh`.

The CLI source lives in `launch/Sources/MartiniLauncher/command_line.mm`. CMake builds it with the native engine, and the launcher uses the selected build's `martini`. Run the launcher tests with `swift test --package-path launch`.

## Run a game

On Apple silicon (macOS 15+), start with a built `martini` binary, the game installation and matching translated libraries. Use a writable **copy** of the title data for saves. Set these paths in your shell, then run `./run_game.sh` from the repository root:

```sh
export MARTINI_BUILD=/path/to/build
export MARTINI_EXE=/path/to/game.exe
export MARTINI_UNIT=/path/to/game.dylib
export MARTINI_DLLS=/path/to/translated-dlls
export MARTINI_TITLE_DATA=/path/to/copied-title-data

./run_game.sh
```

Keep `MicrosoftGame.Config` beside the executable. Translate the EXE and each DLL with [`benchmarking/compile_image.sh`](benchmarking/compile_image.sh) `BUILD IMAGE OUTPUT.dylib` outside the checkout. Name DLL translations in lowercase, e.g. `example.dll.dylib`.

## Launch options

Telemetry is off by default. For example, if you translated the EXE with these display settings, launch with HDR reporting and frame interpolation:

```sh
MARTINI_OUTPUT=1920x1080 MARTINI_RENDER_SCALE=0.6667 MARTINI_UPSCALER=6 \
MARTINI_REPORT_HDR=1 MARTINI_PRESENT_INTERPOLATION=on \
  ./run_game.sh --telemetry off
```

Frame graph capture is independent of `--telemetry`. If you previously exported `MARTINI_FRAME_GRAPH`, prefix the command with `env -u MARTINI_FRAME_GRAPH` to disable capture for that launch only. Otherwise omit the prefix.

### Display and input

Use the same output, scale and upscaler settings when translating and launching the EXE.

| Environment variable | Effect |
| --- | --- |
| `MARTINI_OUTPUT` | Output resolution, e.g. `1920x1080` (default `1280x720`). |
| `MARTINI_RENDER_SCALE` | Internal render scale from `0.5` to `1.0` (default `2/3`). |
| `MARTINI_UPSCALER` | Upscaler mode: `6` (default), `7`, `9` or `9-check`. |
| `MARTINI_REPORT_HDR=1` | Report HDR support to the game. |
| `MARTINI_PRESENT_INTERPOLATION=on` | Enable frame interpolation. |
| `MARTINI_MOUSE_LOOK=0` | Disable mouse look. |
| `MARTINI_MOUSE_LOOK_SENSITIVITY` | Mouse sensitivity, a positive number (default `0.025`). |
| `MARTINI_KEYS=5:Enter,10:W:2` | Press Enter at 5 seconds, then hold W for 2 seconds at 10 seconds. |

### Pipeline preparation and caching

```sh
./run_game.sh --pipelines-only                              # saved plan, save cache misses
./run_game.sh --pipelines-only --skip-discovery --keep-cache # discard all Martini cache changes
./run_game.sh --pipelines-only --rebuild-cache               # rebuild from saved shader inputs
./run_game.sh --pipelines-only --discover --rebuild-cache    # extend the plan first, then rebuild
```

Choose discovery and cache behavior independently. `--skip-discovery` (default) needs only `MARTINI_BUILD` and a populated cache. It never loads the guest. Keep the same shader options as your normal launch. `--discover` runs the guest behind the collection progress window using a temporary copy of the title data, then compiles and exits. It uses `MARTINI_COLLECTION_SECONDS` (default 240) and `MARTINI_KEYS` (default Enter at 42 seconds). Neither mode enters gameplay after compilation.

`--update-cache` (default) reuses the current cache and saves new entries. `--keep-cache` works on a disposable copy, including any discovery changes. `--rebuild-cache` ignores Martini's translations, libraries and GPU archives, and publishes rebuilt entries after successful compilation. It doesn't clear Apple's system caches or delete entries for other settings. Pipeline-only mode uses Python 3 and disables frame graph capture.

| Environment variable | Effect |
| --- | --- |
| `MARTINI_AOT=1` | Request pipeline preparation before guest entry. `run_game.sh` already requests it through `--title-data`. |
| `MARTINI_CACHE` | Use an existing cache directory. Takes precedence over `MARTINI_CACHE_DIR`. With neither set, `run_game.sh` reuses the saved `replay_route.sh` plan under `$(getconf DARWIN_USER_CACHE_DIR)org.martini/martini-aot` if present, otherwise Martini uses the macOS user cache directory. |
| `MARTINI_CONSOLE_PIPELINES=0` | Request pipeline streams with explicit shader stages. This is the default in `run_game.sh` and matches the FreeRoam collection. |
| `MARTINI_PREWARM_WORKERS` | Limit startup pipeline preparation and set background shader prewarming workers. Startup defaults to all logical CPUs, capped by the number of independent pipeline groups. Metal schedules compiler tasks separately. |
| `MARTINI_NO_SHADER_PREWARM=1` | Disable shader prewarming. |
| `MARTINI_NO_SHADER_CACHE=1` | Disable the disk shader cache. |
| `MARTINI_NO_LIBRARY_CACHE=1` | Disable Martini’s Metal library cache. |
| `MARTINI_NO_PIPELINE_ARCHIVE=1` | Disable Metal binary pipeline archives. |

### Experimental graphics options

These switches change shader translation or command scheduling. They are not a recommended preset.

| Environment variable | Effect |
| --- | --- |
| `MARTINI_REDUCE_PS_GUARDS=1` | Reduce redundant control-flow checks in eligible pixel shaders with at least 128 blocks. Changing this setting can trigger recompilation. |
| `MARTINI_REDUCE_PC_GUARDS=1` | Apply guard reduction to eligible non-pixel shaders. |
| `MARTINI_FRAME_OVERLAP=1` | Allow eligible lists of 16 or more passes to split into smaller command buffers. |
| `MARTINI_EMPTY_DISPATCH` | Experimental. Use `verify` to check a GPU prediction against the original indirect compute grids, `1` to skip confirmed empty work, or `0` to disable (default). |
| `MARTINI_PASSES_PER_BUFFER` | Set an explicit pass limit instead of automatic overlap splitting. The 384-pass ceiling still applies. |
| `MARTINI_BVH_BUILDER=1` | Enable the guest's structure builders and software intersection routines. Run pipeline discovery with this setting before relying on a saved plan. Upload caching and chunk reuse default to on in this mode. |
| `MARTINI_CACHE_UPLOADS` | Reuse live Metal buffer registrations for matching upload ranges across commands. On by default. Setting `0` can expose stale reads between aliases. |
| `MARTINI_UPLOAD_CHUNKS` | Allow wider registrations for direct upload views. Requires caching and defaults to on with the BVH builder. Turning either setting off with the builder can exceed the Metal working set. |
| `MARTINI_METAL_RT=1` | Enable experimental Metal ray query selection. Requires `MARTINI_RAY_QUERIES`. |
| `MARTINI_RAY_QUERIES=1` | Select all eligible shaders for ray queries, or supply comma-separated shader hash prefixes instead of `1`. |

With the builder off (the default), translated BVH intersection instructions return misses without reading geometry. The game dispatch path has no ready Metal acceleration structures. Selecting Metal ray queries alone cannot enable hardware traversal. The frame graph's `compute_walks` field counts compute layouts recorded for a pass, not rays or hits.

To find additional internal switches, including diagnostics and test controls, run: `git grep -hoE 'MARTINI_[A-Z0-9_]+' -- '*.cpp' '*.h' '*.hpp' '*.mm' | sort -u`.

## Inspect telemetry with `frame_graph`

Capture frames 384–385, then open the run folder with Swift 6 after the game exits:

```sh
capture=$(mktemp -d "${TMPDIR}martini-capture.XXXXXXXX")
MARTINI_FRAME_GRAPH="$capture/graph.jsonl" \
MARTINI_FRAME_GRAPH_FRAMES=384,2 \
MARTINI_FRAME_GRAPH_IMAGES=passes \
  ./run_game.sh --seconds 60 --telemetry deep --jsonl "$capture/frames.jsonl"
swift run --package-path frame_graph MartiniFrameGraph "$capture" 384
```

Select a frame. Use **Timeline** for command timings, **Graph** to trace passes and resources, and **Images** to inspect pixels. Open the whole folder so the viewer joins timing and graph data from the same run.

**Graph → Sequence** lists passes in recorded order, labels each queue and puts the presentation last. Use **First Node** and the up and down arrows to step through the frame. **Final Frame** jumps to the composed image when captured. **Presentation** marks the same event without an image. If filters hide it, choose **Show Hidden Presentation**. Queues can overlap. Only the arrows show recorded links to the selection, with solid lines for data and dashed lines for synchronization. Switch to **Dependencies** to see all links.

In **Timeline → Tracks**, choose **With Overlap** and click **Largest Gap**. The inspector separates time with a submitted command pending from time spent encoding with nothing queued and time with neither visible. The arrows beside the selection jump to the commands on either side. **This Frame** hides neighboring frames, so gaps in that view can include other GPU work. A frame's full span can also overlap other frames. Use consecutive presents to measure cadence.

Use **Timeline → Insights** to count empty indirect mesh and compute grids in the selected frame. On recent captures, the inspector shows the Metal grid for completed single-record indirect passes. Its three dimensions come from the GPU after argument filtering and translation. A zero dimension means no threadgroups launched. The host still prepared and encoded the pass. In **Graph**, open the filter menu and choose **Metal Grid → Only Empty Grids** to isolate these passes. **Hide Empty Grids** keeps passes without measurements visible.

If a mesh disappears, compare its **indirect arguments** with the preceding compute writes in the same command. Check the Metal resource ID and the 12-byte grid's offset within the written range. Separate registrations of the same guest pages can yield stale grid values. For a single uncounted mesh draw, Martini reuses the compute writer's buffer when that write covers the entire grid and both registrations still refer to the same live mapping. A later partial write rules out that substitution.

For **Dispatch checks**, select **Scheduling → Compute → Skip empty dispatches** in the launcher. In `verify` mode, Martini encodes every pass and compares the GPU prediction with the resulting grid in the capture. Look for **Verified empty**, **Unexpected live grid** and **Grid unavailable** in **Timeline → Insights**. With `1`, the scheduler waits on that queue for the GPU result and skips confirmed empty work. Skipped passes have no measured Metal grid.

The check looks for runs of at least 128 uncounted, single-record indirect compute dispatches after a barrier or memory write. It stops at the first potentially live dispatch because that shader could rewrite the remaining arguments. Unavailable or expired mappings and late results fall back to normal encoding. Pipeline discovery, per-pass GPU timestamps and detailed resource tracing can disable the check. Keep **Cache uploads** enabled for host-backed arguments. Use light telemetry without graph capture for timing. The extra command boundaries can cost more than the work saved.

For a compute shader with BVH operations, **Ray path** identifies the translated intersection code. A dispatch with a nonempty grid can still branch around that code. To test software traversal in a windowed benchmark, set `MARTINI_BVH_BUILDER=1` on `benchmarking/replay_route.sh`. The first run collects the additional pipelines when the saved plan lacks a builder-enabled discovery receipt. Check the log for zero playback misses and refusals before comparing results.

`MARTINI_FRAME_GRAPH_FRAMES` takes `FIRST[,COUNT]` (up to 120 frames). For a scripted drive, use `route,5` to record five frames starting with the next frame after the first timed input. This avoids guessing how many frames loading will take. Use `frames` for final images only or omit `MARTINI_FRAME_GRAPH_IMAGES` to skip readbacks. For timing runs, omit all three graph flags and use `--telemetry light --jsonl PATH`.
