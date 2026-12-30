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
| `MARTINI_REDUCE_PS_GUARDS` | Defaults to ten verified FreeRoam material shaders. A comma-separated list of 16-digit hexadecimal pixel shader IDs replaces the default set. `1` requests all eligible pixel shaders with at least 128 blocks. `0` keeps the original layout. |
| `MARTINI_VERIFY_FRAGMENT` | Compare selected pixel shader IDs with their original implementations on scratch render targets. The original handles the live draw. |
| `MARTINI_VERIFY_FRAGMENT_COUNT` | Limit comparisons per selected shader per process. Defaults to one. |
| `MARTINI_REDUCE_PC_GUARDS=1` | Apply guard reduction to eligible non-pixel shaders. |
| `MARTINI_FRAME_OVERLAP=1` | Allow eligible lists of 16 or more passes to split into smaller command buffers. |
| `MARTINI_EMPTY_DISPATCH` | Experimental. Use `verify` to check a GPU prediction against the original indirect compute grids, `1` to skip confirmed empty work, or `0` to disable (default). |
| `MARTINI_COMPUTE_GRID_BATCH` | Use `verify` to compare grouped indirect argument checks with the original GPU filters, or `1` to consume the grouped results. Each payload retains its own pipeline and dispatch. Defaults to `0`. |
| `MARTINI_COMPUTE_GRID_WRITER=1` | Experimental. Reuse the most recent complete compute writer's registration for a single indirect grid when both views still map the same guest memory. Keep normal argument filtering. |
| `MARTINI_COMPUTE_GRID_SPLIT=1` | Put the recognized late material dispatch chain in a separate command buffer. A Metal event orders the two pieces. Off by default. |
| `MARTINI_MATERIAL_HEAP=0` | Disable [layered material discovery](shader_packs/README.md#layered-materials) on recognized pixel shaders for a comparison. The normal texture scan still runs. |
| `MARTINI_MATERIAL_LOD=guest` | On macOS 26 or later, include the console sampler's negative secondary bias when selecting texture mip levels. Experimental. Does not change the texture budget or geometry LOD. |
| `MARTINI_RECONSTRUCTION` | Experimental [reconstruction modes](shader_packs/README.md#compare-reconstruction) for the observed 1280 × 720 to 1920 × 1080 pass. Choose `leonida` with the pack or `metalfx` / `metalfx-temporal` for MetalFX comparisons. Unset by default. |
| `MARTINI_SHADER_PACK` | Path to a trusted [native Metal pack](shader_packs/README.md). Leave unset to use translated kernels. |
| `MARTINI_VERIFY_SHADER_PACK=1` | Compare selected native kernels with the translation on live inputs. Keep the translated output on screen. |
| `MARTINI_SHADER_INTERFACES=1` | Print eligible compute interfaces to the console during pipeline creation. |
| `MARTINI_WAVE_REGIONS` | Comma-separated 16-digit compute shader IDs. Try structured control flow for a single wave64 or a single barrier between waves of 32 lanes. Empty by default. |
| `MARTINI_TILE_LIGHTNESS` | Share repeated lightness calculations in the temporal upscaler. Use `verify` to check the original output, `1` to use the tile or `0` for the original. Off by default. |
| `MARTINI_WAVE_VOTES` | Comma-separated 16-digit compute shader IDs. Test fewer wave64 vote exchanges for eligible single-wave kernels. Empty by default. |
| `MARTINI_PASSES_PER_BUFFER` | Set an explicit pass limit instead of automatic overlap splitting. The 384-pass ceiling still applies. |
| `MARTINI_BVH_BUILDER=1` | Enable the guest's structure builders and software intersection routines. Run pipeline discovery with this setting before relying on a saved plan. Upload caching and chunk reuse default to on in this mode. |
| `MARTINI_DESCRIPTOR_REUSE` | Reuse repeated buffer lookups by default (`1`). Use `verify` to compare with fresh bindings or `0` to disable. |
| `MARTINI_KEEP_HEAP_TABLES=1` | Under memory pressure, release idle replicas and cached address mappings in stages. Keep the published table only when measured allocation returns below the existing admission limit. |
| `MARTINI_RT_PROBE=1` | Compare native Metal ray intersections against a CPU reference for an isolated sample of guest geometry. Leaves game lighting and traversal unchanged. |
| `MARTINI_CACHE_UPLOADS` | Reuse live Metal buffer registrations for matching upload ranges across commands. On by default. Setting `0` can expose stale reads between aliases. |
| `MARTINI_INFLIGHT_UPLOADS=1` | After eviction, reuse a still-live Metal buffer for the exact registered range while the guest reservation remains valid. The lookup holds weak references and leaves the 512 MiB cache budget unchanged. Off by default. |
| `MARTINI_UPLOAD_BIP=1` | Requires `MARTINI_INFLIGHT_UPLOADS=1`. Test bimodal insertion when a scan exceeds the cache. Most new registrations enter at the eviction end. A hit promotes them. |
| `MARTINI_TRACE_COMPUTE=1` | Log compute shader IDs for each Metal encoder with GPU timestamps in deep telemetry. Off by default. |
| `MARTINI_ENCODER_STATUS=1` | Request Metal encoder status without tracing every pipeline. On failure, inspect the faulted and affected encoders, last completed encoder and first pending encoder when the driver supplies them. A compute label spans the first and last guest dispatches in that encoder. |
| `MARTINI_WATCH_DISPATCH=2da4beb386509b77` | Use one exact 16-digit compute shader ID. Bracket each matching dispatch with GPU progress signals and report the last completed and next checkpoint on errors or missing callbacks. This changes encoder boundaries and timing. Disable for benchmarks. |
| `MARTINI_TRACE_COMMAND_SCHEDULE=1` | Add a Metal scheduling callback to each submitted command to help investigate timeouts. Disable this when comparing frame times. |
| `MARTINI_UPLOAD_CHUNKS` | Allow wider registrations for direct upload views. Requires caching and defaults to on with the BVH builder. Turning either setting off with the builder can exceed the Metal working set. |
| `MARTINI_METAL_RT=1` | Enable experimental Metal ray query selection. Requires `MARTINI_RAY_QUERIES`. |
| `MARTINI_RAY_COUNT` | Comma-separated compute shader IDs for software BVH instrumentation. Requires `MARTINI_BVH_BUILDER=1`. Leave empty when measuring frame times. |
| `MARTINI_RAY_QUERIES=1` | Select all eligible shaders for ray queries, or supply comma-separated shader hash prefixes instead of `1`. |

With the builder off (the default), translated BVH intersection instructions return misses without reading geometry. The game dispatch path has no ready Metal acceleration structures. Selecting Metal ray queries alone cannot enable hardware traversal. The frame graph's `compute_walks` field counts compute layouts recorded for a pass, not rays or hits.

With software traversal enabled, `MARTINI_RAY_COUNT=0873f80dd84a3c5c,f22a76fcb967ee59` reports completed GPU work per command and shader site. Sum rows with the same frame and shader for totals. `BVH nodes` reports node visits, nonempty box tests, triangle tests and provisional intersections. The approximate distance histogram is in ray parameter units. A ray may visit many nodes, and the shader can still discard a candidate. A missing row does not establish that the scene contains no rays.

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

`MARTINI_FRAME_GRAPH_FRAMES` takes `FIRST[,COUNT]` (up to 120 frames). For a scripted drive, use `route,5` to record five frames starting with the next frame after the first timed input. This avoids guessing how many frames loading will take. Use `sequence` for just the presentation passes and their final images, `frames` for the full graph with final images, or omit `MARTINI_FRAME_GRAPH_IMAGES` to skip readbacks. For timing runs, omit all three graph flags and use `--telemetry light --jsonl PATH`.

### Native shader packs

Choose **Shaders → Native Metal → Shader pack** in Martini Launcher, or set `MARTINI_SHADER_PACK="$PWD/shader_packs/leonida"` when running the game from this folder. [Leonida](shader_packs/README.md) is opt-in. It replaces selected compute kernels while retaining the original bindings and dispatch order. Use the [inspection tool](shader_packs/inspect.py) to match observed interfaces to a pack and analyze costs across captures.

### Measuring compute shaders

Use deep telemetry with `MARTINI_TRACE_COMPUTE=1` to identify expensive kernels on devices with stage timestamps. Match each `compute stage` line to a `gpu_compute` interval by frame, command and sample number (the interval’s `amount`). Several dispatches can share a sample. Count its duration once and keep the whole group together. Disable tracing and use light telemetry to compare displayed frame intervals over the same route.

`MARTINI_WAVE_REGIONS=f0c91b4d2578f5bf,a64f464c720ebaed,4fb416369fc50b6e` selects three kernels for a control flow experiment. It targets compute kernels with one wave64 and 32–511 basic blocks. Both SIMD groups still follow the same scalar branches. If the generated control flow cannot represent every original edge, translation keeps the program counter loop. A valid graph does not establish image parity. Check the same scene and watch the Metal completion log before expanding a selection.

`MARTINI_WAVE_REGIONS=d9978c76c746d809` tests a separate path for multiple waves of 32 lanes. The translator checks that all paths to an exit cross the same barrier exactly once. Shared memory writes must precede that barrier and reads must follow it. Eligible SIMD groups execute independently within each phase, using shuffles for first-lane reads. The existing scheduler handles unsupported control flow, partial waves, atomics and other shared memory patterns. This experiment is off by default.

`MARTINI_TILE_LIGHTNESS=verify` keeps the original upscaler result and compares the bit patterns of all nine lightness samples per output pixel. Look for `lightness check` lines with `completed=1`, positive `taps` and `differences=0`. A full 1920 × 1080 dispatch checks 18,662,400 values. `fallback` counts samples whose source coordinates exceeded the shared tile. No log means no comparison. Use `1` in a separate run to measure the shared calculation. It preserves jitter and edge coordinates and requires the exact shader digest, resource layout and full threadgroups.

### Comparing pixel shaders

Copy the **PS** hash from a captured pass. Use the same input sequence and saved pipeline plan for both runs. These are the three busiest pixel shaders in the December FreeRoam material pass.

```sh
pixels=1cd9bc634417a981,78a7a69c077ecfdc,01999631eaafe981
MARTINI_VERIFY_FRAGMENT="$pixels" MARTINI_VERIFY_FRAGMENT_COUNT=5 ./run_game.sh
```

Look for `MRTVERIFY` in the log. Each comparison replays one single-record indirect rectangle twice with the same bindings and read-only depth. Only eligible draws use a comparison slot. An eligible draw can still be empty, so request several samples and check each ID separately. Separate RGBA16Float and R32Uint targets start with sentinel values so an empty draw or a missing output cannot pass as a match. Only `status=equal` with nonzero coverage and zero differing pixels on both targets counts. A missing ID, a rejected layout or a failed command leaves that shader unverified. A match establishes agreement with Martini's original shader on those inputs. It cannot establish console correctness.

For timing, remove both verification variables. Compare `MARTINI_REDUCE_PS_GUARDS=0` and `MARTINI_REDUCE_PS_GUARDS="$pixels"` with light telemetry. Use a separate deep capture to identify individual GPU stages. Verification adds extra draws and readbacks. Changing a list only changes translation keys for the selected shaders and pipelines linked to them.

### Isolating depth rejection

When moving black patches appear, inspect the material buffers before lighting. In the FreeRoam arm capture, mesh shader `b354dadf022cb415` wrote depth and `5bd95fdec765c0d6` drew the same geometry into the material buffers. A multiply-add in the prepass and separate multiplies and adds in the color pass must round consistently. Martini disables implicit contraction in mesh shaders containing non-fused FP32 MAD or MAC instructions. Explicit fused operations stay fused.

Compare the same draw with normal depth and with `MARTINI_DEBUG_DEPTH_ALWAYS=398971d1222d8f95+w`. Replace the example with the PS or MS hash from the affected pass. The override forces the depth test to pass. The `+w` suffix enables depth writes. Without it, writes are disabled. The stencil test and face culling remain active.

Use an existing pipeline plan collected with normal depth. The renderer applies the override to the loaded plan and live pipelines for that process. Check the pass in Frame Graph for depth comparison `8` (Always). If missing pixels return, compare the prepass and color pass vertex inputs, rounding and depth bias. Clear the override before timing, collecting a plan or evaluating the final image. It can expose hidden surfaces.

### Checking buffer bindings

With `MARTINI_DESCRIPTOR_REUSE=verify` and `MARTINI_SUBMIT_TIMING=1`, inspect each `submit timing` line. The renderer decodes each cache hit (`decoded_hits`) again and checks the shared buffer, bounds, format and write metadata for every reused span. For uploads split across VM regions it checks the mapping against a fresh view. Require `span_hits == checked_bindings`, `split_hits == checked_splits` and `refused == 0`. Any mismatch invalidates the run. The renderer still scans descriptor snapshots for changes.

To investigate a table rebuild, match the `memory admission` command number to the following `table rebuild` and `submit timing` lines. A reset can expire the published buffer table even when `unchanged_slots` equals `scanned_slots`. With **Keep heap tables** enabled, `table bypass` identifies an older snapshot that gets a separate destination. Check `space_bytes` for newly registered guest address ranges. For upload buffers, `registered_bytes` and `evicted_bytes` count registration traffic, which can include the same memory many times. `in_flight_hits` counts exact matches after eviction.

For `MARTINI_COMPUTE_GRID_BATCH=verify`, leave `MARTINI_EMPTY_DISPATCH` and gate tracing off and keep compute batch gates enabled. Each `Metal grid batch` line reports how many grids were checked and how many were live. Require a positive check count and zero mismatches. Verification runs the original filters for the live dispatches and compares the proposed outputs at command completion. Time the enabled path separately.

On a completion timeout, inspect `Metal unreported` for the queue, serial, label, elapsed time and native status. A native status of `-1` means the weak command reference expired. With scheduling tracing enabled, a zero `scheduled_ns` means no scheduling callback was observed before recovery. Neither condition alone establishes a GPU fault.

### Checking hardware ray queries

For a compute shader with BVH operations, **Ray path** identifies the translated intersection code. A dispatch with a nonempty grid can still branch around that code. To test software traversal in a windowed benchmark, set `MARTINI_BVH_BUILDER=1` on `benchmarking/replay_route.sh`. The first run collects the additional pipelines when the saved plan lacks a builder-enabled discovery receipt. Check the log for zero playback misses and refusals before comparing results.

Use `MARTINI_RT_PROBE=1` alone to sample an opaque geometry and instance submitted through XboxBvhBuilder. Look for `Metal RT probe` lines in the run log. The probe builds separate Metal acceleration structures, aims validation rays at the sampled triangles and checks nearest hits, instance metadata and a masked miss. The log distinguishes a full geometry range from the single-triangle fallback. This probe cannot establish image parity or the cost of full-scene ray tracing. Run `"$MARTINI_BUILD/output-equivalence" --metal-ray-query` to exercise the hardware query path on known geometry without loading the game.
