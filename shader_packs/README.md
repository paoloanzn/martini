# Native Metal shader packs

A pack replaces selected compute kernels at pipeline creation. Martini keeps the guest's threadgroup shape, resource bindings, dispatch order and synchronization. Everything outside the selection uses the usual translator. With the pack folder unset, Martini loads no replacements.

**Use only trusted packs.** Their contents run on your GPU. The loader checks compatibility and handles compile failures. It cannot prove that arbitrary Metal code respects buffer bounds, terminates or produces correct pixels.

## Run Leonida

In [Martini Launcher](../launch/README.md), open **Shaders → Native Metal → Shader pack**, choose the [leonida](leonida) folder and run the scheme. Use the reset arrow to go back to translation. Restart after editing a pack. Martini takes one snapshot per process, shared by all pipeline workers.

For a windowed run from the repository root, set up the [usual build and title paths](../README.md) with a writable copy of the title data. Keep the display settings used to translate your executable.

```sh
MARTINI_SHADER_PACK="$PWD/shader_packs/leonida" ./run_game.sh --telemetry light
```

`shader pack: loaded` counts entries in the manifest. `shader pack: applied` identifies a compiled replacement. Preparation can compile kernels that the current scene never dispatches. Use a frame graph or a verification run to establish actual use.

## What Leonida changes

| Kernel | Work | Native implementation |
| --- | --- | --- |
| [Count](leonida/count.metal) | Tile classification | Pack five counters into one SIMD sum and reduce 32 partial histograms. |
| [Scatter](leonida/scatter.metal) | Ordered tile lists | Rank lanes with bit masks, popcounts and a SIMD exclusive prefix sum. Preserve the intervening offset pass. |
| [Volume](leonida/volume.metal) | Clustered light lists | Evaluate a 4 × 4 × 4 brick in Morton order and preserve the guest's plane tests. |
| [Atmosphere](leonida/atmosphere.metal) | Cloud density | Sample the two cloud layers and density curves directly per voxel. |
| [Depth pyramid](leonida/depth_pyramid.metal) | Hierarchical depth | Gather four quadrants and emit four outputs using the guest view dimensions. |
| [Depth upsampling](leonida/depth_upsample.metal) | Full-resolution reversed Z | Gather the four depths and select the nearest surface. |
| [Reconstruction](leonida/reconstruction.metal) | Previous-frame depth | Project motion and resolve overlapping contributions with an unsigned texture atomic maximum. |
| [Reactive mask](leonida/reactive_mask.metal) | Temporal weighting | Share a 10 × 10 half-precision neighborhood across each 8 × 8 tile. |
| [History rejection](leonida/history_rejection.metal) | Disocclusion and material edges | Share depth and stencil samples, preserve tie order and reject history per bilinear tap. |
| [Jacobi](leonida/jacobi.metal) | Volumetric pressure solve | Read six neighbors directly, preserve solid-cell NaNs and alternate the two volumes. |
| [Matrix–vector](leonida/matrix_vector.metal) | Repeated packed matrix products | Use four half values per element and preserve reduction order and page accumulation. |

The intended result for each replacement is byte equality with the translated shader. A shared error in the original inputs, translation or render state can survive that comparison. Validate final images separately, especially exposure, silhouettes, motion, disocclusion and transparency. This pack does not supply a ray tracing backend.

## Layered materials

The renderer follows indirect texture references for the two verified material pixel shaders `94d281151ca58b4f` and `818a9a0ec6a53abb`. This works with or without a pack. Use **Shaders → Native Metal → Resolve layered material textures** in the launcher or set `MARTINI_MATERIAL_HEAP=0` to reproduce the original scan.

A 48-byte parameter buffer contains an offset into a 4,915,200-byte material bank. The renderer checks the full shader digest, both root slots, read-only access, record alignment and bounds. It reads the 256 bytes containing the eight layers' texture indices, then uses the existing descriptor table to bind compatible textures. Invalid layouts continue through ordinary discovery. Per-pixel layer selection remains in the translated shader.

To check the result, inspect roughness and albedo at the opaque material draw, then at the lighting read. A missing roughness map can make fabric appear glossy black even with a nonzero lighting buffer. Compare the observed values to the source texture and material scale. Exposure and sharpening would affect unrelated surfaces.

### Balcony regression checks

Use the same save, camera, weather, internal resolution and reconstruction mode. Start with a stationary shot, then move sideways across the glass. Check exposure and the sun mask before comparing frames. Idle animation can change which surface a fixed pixel covers. Use the material ID and depth to select corresponding samples.

| Symptom | First place to check | Observed result in the balcony capture |
| --- | --- | --- |
| Nearly black clothing | Pixel shader `94d281151ca58b4f`, material record and opaque color and normal targets | Median shirt roughness rose from 0 to 0.937. The source texture's sampled red values spanned 231–239 of 255. The shorts recovered their printed pattern. |
| Black glass panel | Destination color immediately before and after the glass draw `4fb658bc796985d3` | With the second blend source mapped correctly, the median retained luminance at the sampled panel points rose from 2.55% to 87.80%. |
| Dark band along the horizon | Guest descriptor word 4 and the atmosphere lookup before compositing | Five 3D tables had 64 depth slices. Reporting a single slice had collapsed the distance lookup. The corrected lookup returned radiance through the farthest sampled distance of 7.61 km. |

These are scene-specific observations, not target colors or constants for the shaders. The renderer fixes also apply with Leonida disabled. The balcony floor can still change brightness when shadow draws disappear from the recorded command stream. Check the depth atlas and visibility mask before attributing that change to the material or temporal resolve.

## Trace a lighting change before upscaling

Use a raw frame graph with at least two consecutive gameplay frames. A sequence of final images alone has no pass bindings.

```sh
python3 shader_packs/temporal_reconstruction.py --lighting /path/to/graph.jsonl
```

The lighting profile follows the sun atlas, visibility mask, material channels, probe resolve, reflection filter and screen radiance for the observed free-roam shader family. It accepts a different camera or resolution when the same views, ordering and relative dimensions hold. The output contains one JSON record per frame.

- `matched` checks pass identities, descriptor offsets in bytes, Metal view formats and resource links. `reason` gives the first failed check. Unrecognized variants require a new capture before drawing conclusions.
- `history` compares the last frame's diffuse, specular and radiance outputs to the next frame's inputs. The first frame and gaps report `reset`. This field describes the observed connections. Camera cuts and invalid pixel values can still discard history.
- `visibility_groups` lists dispatch group counts by pass ID for the sun mask. Zero means an empty indirect grid. A null count means that the graph lacks the grid dimensions. Multiple variants write different tiles of the same mask.
- `incomplete_passes` lists any deferred, refused or failed operations in a raw capture. A lighting match can coexist with a missing resolve or composite later in the frame. Check the command status and each individual pass.

When a surface looks wrong, inspect the material outputs and shadow depth before changing exposure. In the probe resolve, texture 0 is depth and texture 10 is stencil. They share storage but have different views. The reflection filter reuses the previous specular image as scratch after reading history. The final update reads this filtered result. Screen radiance is cached after opaque lighting for use by the next frame. A connected graph cannot establish that the samples are correct or that offscreen rays hit geometry.

## Compare reconstruction

**Default** keeps the game's resolve. All three alternatives are experimental. The profile targets one 8 × 8 compute shader, a direct 240 × 135 dispatch, 1280 × 720 HDR input and 1920 × 1080 output. Martini checks the full shader and interface digests, grid, texture sizes, formats, access flags and allocation identities at dispatch time. Only depth and stencil may share storage. A reset frame with aliased scene and history, an unsupported layout or a failed pipeline build stays on translation. Leave reconstruction unset during byte verification.

| `MARTINI_RECONSTRUCTION` | Action |
| --- | --- |
| `leonida` | Select [temporal.json](leonida/temporal.json) in the pack. The [native resolve](leonida/temporal.metal) reconstructs jittered samples, dilates motion at silhouettes, adjusts for exposure and clips reprojected color against neighborhood variance. It owns scene color, confidence and next history together. |
| `metalfx-temporal` | Use MetalFX with reversed depth, motion, jitter and exposure. Compare the CPU upload with the GPU camera constants before using the output. Look for `temporal RGB applied (history)`. Reset means no prior history was used. |
| `metalfx` | Use MetalFX Spatial on the current scene. Inspect thin lines in motion for shimmer. |

The MetalFX modes preserve the translated histories and alpha and replace visible RGB only. They still pay for the original resolve. Do not treat their timings as the cost of a complete replacement. Both require support on the current device.

To inspect the inputs, capture a few full frames with `MARTINI_FRAME_GRAPH_IMAGES=frames`. Run `python3 shader_packs/temporal_reconstruction.py /path/to/graph.jsonl`. It checks the observed ordering of reprojection, rejection, motion, color, reactive mask and resolve, including the last writers, camera upload and history handoff. The audit uses short capture IDs for diagnosis. It never authorizes skipping those passes.

For an image comparison, use a fresh copy of the same save and identical timed inputs for every run. This example assumes the executable was translated with the matching 720p render scale and runs from the repository root.

```sh
capture=$(mktemp -d)
MARTINI_KEYS='42:Enter,128:W:3:0,131:W:12,143:D:4,147:W:12' \
MARTINI_FRAME_GRAPH="$capture/graph.jsonl" MARTINI_FRAME_GRAPH_FRAMES=route,64 \
MARTINI_FRAME_GRAPH_IMAGES=sequence MARTINI_SHADER_PACK="$PWD/shader_packs/leonida" \
MARTINI_RECONSTRUCTION=leonida ./run_game.sh --telemetry light --seconds 175
```

For a native reference, translate the executable into a separate file with `MARTINI_OUTPUT=1920x1080` and `MARTINI_RENDER_SCALE=1`. Run that file with the same settings, without the pack or reconstruction overrides. Verify the scene color and depth dimensions before treating it as a reference. A 1080p presentation image alone cannot establish internal resolution.

Scale 1 is a diagnostic request. On the 16 GB test system the ordinary translation did not reach gameplay at this scale. The separate reference build used larger title render-target and alias reservations with the same streaming settings. Those changes are local to the experiment. Keep the 720p input preset for regular comparisons.

The title can select different pipelines at 1×. On the observed build the native temporal resolve is `df11dcd012cd7382`. A plan collected at 720p can leave this resolve and the following HDR blur deferred, producing a black image even when Metal reports a completed command. If the run reports AOT misses, rerun with the updated plan. Require `Metal AOT playback: misses=0 refused=0` and check the raw graph for incomplete passes. The comparison tool rejects affected frames in the selected window. An image-only recording lacks the pass information needed for this check.

Build `reconstruction-quality` and run `"$MARTINI_BUILD/reconstruction-quality" REFERENCE.jsonl CANDIDATE.jsonl`. To isolate a still or a walk, append the first reference image, first candidate image and count, using one-based indices. For example, `1 1 16` compares the first 16 images and `39 43 20` starts the two walks at different offsets. The tool pairs frames by elapsed time and aligns nearby 32-pixel blocks, excluding poor matches. Inspect match coverage before interpreting the numbers. Lower luma and edge errors indicate better agreement, and a contrast ratio near one indicates similar gradient strength. The motion residual measures frame-to-frame change after local integer alignment. Blur can lower it. The history fraction flags changed pixels closer to the previous image than the reference. Animation timing, occlusion and mismatched camera motion can all trigger it. Inspect the moving character, railing, water and distant buildings directly before drawing conclusions about ghosting. The native run itself still uses translated rendering.

## Verify a run

In the launcher, enable **Verify pack against translation** and **Log compute interfaces**. Play the scene you want to test. The CLI equivalent saves a log in a temporary directory.

```sh
run=$(mktemp -d)
MARTINI_SHADER_PACK="$PWD/shader_packs/leonida" \
MARTINI_VERIFY_SHADER_PACK=1 MARTINI_SHADER_INTERFACES=1 \
  ./run_game.sh --telemetry light >"$run/probe.log" 2>&1
python3 shader_packs/inspect.py --pack shader_packs/leonida --require-verified "$run"
```

Martini checks the first three dispatches of each selected pipeline, then samples new grid dimensions on later frames, up to eight distinct shapes. It tries to clone the writable views, run the replacement against the copies, then run the translation against the original resources. **Only the translated result feeds the next pass.** After GPU completion, the verifier compares the outputs byte for byte, including initialized padding in texture readbacks.

- `checking` means the candidate compiled. `shader check` needs positive `bytes` and `outputs`, `completed=1` and `mismatches=0`. Mismatches count differing outputs. `shader difference` identifies the first differing four-byte word, its byte offset and the number of differing words.
- The verifier supports direct, full-group dispatches with one writable buffer view or supported single-level 2D and 3D texture outputs. Each readback is limited to 64 MiB. The same texture bound to multiple slots shares one scratch image. Buffer aliases contained in the output range share the scratch buffer. Arbitrary overlapping subviews, heap access, indirect grids and mixed buffer and texture writes need separate tests.
- `skipped` and unobserved entries provide no evidence of equality. A scene can exercise only part of the pack. `--require-verified` requires a matching interface and at least one successful comparison of the exact source for every entry. It fails on skipped, failed or mismatched checks. The SHA-256 body stamp covers the raw file bytes, including line endings.
- Verification, resource readbacks and deep tracing affect timing. Turn them off before measuring the native result. Compare displayed frame intervals on the same route, save, scale and build. A faster kernel can overlap other work or move the bottleneck to the CPU.

## Find expensive passes

Enable **Log compute interfaces** to collect the argument layouts. To time dispatches, pair a deep telemetry file with its console log from the same run. Use a separate directory for each run.

```sh
trace=$(mktemp -d)
MARTINI_SHADER_INTERFACES=1 MARTINI_TRACE_COMPUTE=1 \
  ./run_game.sh --telemetry deep --jsonl "$trace/probe.jsonl" >"$trace/probe.log" 2>&1
python3 shader_packs/inspect.py --pack shader_packs/leonida --limit 20 "$trace"
python3 shader_packs/inspect.py --entry eae3498e6553afa8 "$trace/probe.log"
```

The inspector accepts log files, frame graph JSONL exports and directories. It joins timestamps by parent folder, frame, command and sample number. `--route` filters timing to frames following a scripted `route_start`. Graph passes count compute events from raw captures and Frame Graph exports. A matching frame, timestamp, command and pass ID counts once. Empty means at least one grid dimension was zero. Unknown includes unmeasured indirect grids and incomplete passes. Traced calls count dispatches with a matching GPU interval. Single-ID time counts each interval once even when many calls share it. Mixed-ID intervals are reported separately because the trace cannot divide their cost reliably.

The summary counts confirmed empty indirect grids separately. The CPU total is the sum of recorded pass durations where available. Host translation and binding can still cost time before the GPU reads a zero dispatch count. This sum includes recording overhead and may overlap other work. Measure the effect on displayed frame intervals in a separate run with tracing off.

## Author a replacement

1. Collect a representative frame with the original translation. Use `--entry` with a unique 16-digit ID or the full 64-digit ID. Inspect the translated entry and all consumers, including indirect arguments, texture aliases and partially written buffers.
2. Create a folder with a version 1 [pack.json](leonida/pack.json). Put the emitted entry in its `kernels` array and set `source` to a sibling `.metal` filename. Keep the full shader digest and exact `threads` dimensions. A pack accepts 1–256 distinct shader IDs. Each file must be regular UTF-8 of at most 256 KiB.
3. For direct buffers, `buffers` lists `[descriptor table, byte offset]` in Metal argument order. Bit `i` of `writable` and `formatted` describes buffer `i`. Other layouts use an `interface` digest over the serialized binding record and generated Metal signature. Recheck the new layout if the digest changes.
4. Write only the body of `guest_compute`. Martini supplies the opening signature, helper functions and closing brace. Avoid preprocessor directives and additional entry points. Use the generated view helpers and range metadata. Check clipping, empty grids, group edges, format conversions, aliases and wave ordering. All participating lanes must reach a threadgroup barrier.
5. Check the manifest with `python3 shader_packs/inspect.py --pack PATH`. This checks files and fields. The Metal compiler runs during pipeline preparation. A rejected manifest disables the pack. An incompatible interface or failed pipeline compilation falls back to translation for that shader. Runtime GPU errors still require investigation.
6. Run independent tests, the live verification above and a separate timed comparison. Compare several scenes before extending coverage to another shader ID. Keep game binaries, translated shader dumps, save data and captures outside the pack.

Run `ctest --test-dir "$MARTINI_BUILD" -R 'shader-pack|leonida' --output-on-failure` after building the test targets. The tests cover manifest rejection and fallback, capture analysis and a three-dispatch GPU tile chain with an independent CPU calculation. The GPU test skips on unsupported hardware.
