# Native Metal shader packs

A shader pack replaces selected compute shaders with handwritten Metal code. Martini swaps them in when it creates each pipeline and keeps the game's threadgroup size, resource bindings, dispatch order and synchronization. Shaders outside the pack still use the normal translator.

Packs are off by default. This folder includes one pack, [Leonida](leonida), and the tools to check and measure packs.

> **Use only packs you trust.** Their code runs on your GPU. The loader checks compatibility and handles compile failures. It cannot prove that the code stays within its buffers, finishes or draws the right pixels.

## Run Leonida

First set up the [build and game paths](../README.md#run-a-game). Then run this from the repository root:

```sh
MARTINI_SHADER_PACK="$PWD/shader_packs/leonida" ./run_game.sh
```

In Martini Launcher, choose the [leonida](leonida) folder under **Shaders → Native Metal → Shader pack**.

The log shows what happened:

| Log line | Meaning |
| --- | --- |
| `shader pack: loaded=N` | The manifest is valid and lists `N` shaders. |
| `shader pack: applied=ID` | The replacement for this shader compiled and is in use when the game dispatches it. |
| `shader pack: incompatible NAME` | The shader's layout differs from the manifest. Martini uses the translation. |
| `shader pack: compile failed=ID` | Metal rejected the code. Martini uses the translation. |
| `shader pack: rejected` | The manifest or a source file is invalid. Martini ignores the whole pack. |

Martini reads the pack once per launch, so restart the game after you edit it.

## What Leonida replaces

Each replacement should produce exactly the same bytes as the translated shader.

| Shader | Purpose | Approach |
| --- | --- | --- |
| [Count](leonida/count.metal) | Tile classification | Packs five counters into one SIMD sum. |
| [Scatter](leonida/scatter.metal) | Ordered tile lists | Ranks lanes with bit masks and a prefix sum. |
| [Volume](leonida/volume.metal) | Clustered light lists | Evaluates 4 × 4 × 4 bricks in the original Morton order. |
| [Atmosphere](leonida/atmosphere.metal) | Cloud density | Samples both cloud layers directly for each voxel. |
| [Depth pyramid](leonida/depth_pyramid.metal) | Hierarchical depth | Gathers four quadrants and writes four outputs. |
| [Depth upsampling](leonida/depth_upsample.metal) | Full-resolution depth | Gathers four depths and keeps the nearest surface. |
| [Reconstruction](leonida/reconstruction.metal) | Previous-frame depth | Projects motion and resolves overlaps with an atomic maximum. |
| [Reactive mask](leonida/reactive_mask.metal) | Temporal weighting | Shares a 10 × 10 neighborhood across each 8 × 8 tile. |
| [History rejection](leonida/history_rejection.metal) | Disocclusion and material edges | Shares depth and stencil samples across each tile. |
| [Jacobi](leonida/jacobi.metal) | Volumetric pressure solve | Reads the six neighbors directly. |
| [Matrix–vector](leonida/matrix_vector.metal) | Packed matrix products | Uses four half-precision values per element. |

## Verify a pack

Verification runs each replacement on copies of its outputs, runs the translation on the real resources, then compares the two byte for byte. Only the translated result reaches the screen.

```sh
run=$(mktemp -d)
MARTINI_SHADER_PACK="$PWD/shader_packs/leonida" \
MARTINI_VERIFY_SHADER_PACK=1 MARTINI_SHADER_INTERFACES=1 \
  ./run_game.sh >"$run/probe.log" 2>&1
python3 shader_packs/inspect.py --pack shader_packs/leonida --require-verified "$run"
```

Play the scenes you want to test. The last command fails unless every shader in the pack was seen, matched its translation at least once and was never skipped.

- **Passing checks:** a `shader check` line passes with `completed=1`, `mismatches=0` and positive `bytes` and `outputs`. `shader difference` gives the first word that differs.
- **Sampling:** Martini checks the first three dispatches of each shader, then new dispatch sizes, up to eight sizes in total.
- **Skipped dispatches:** the verifier handles direct dispatches that write one buffer view or single-level 2D and 3D textures, up to 64 MiB per output. It skips indirect dispatches, heap access, partly overlapping views and mixed buffer and texture writes. Test those separately.
- **Limits:** a match shows agreement with Martini's translation. It doesn't show that the translation matches the console, so check the final image too.

Verification slows the game down. Turn it off before you measure performance.

## Find slow shaders

Record a deep telemetry file and the log from the same run. Use a new folder for each run.

```sh
trace=$(mktemp -d)
MARTINI_SHADER_INTERFACES=1 MARTINI_TRACE_COMPUTE=1 \
  ./run_game.sh --telemetry deep --jsonl "$trace/probe.jsonl" >"$trace/probe.log" 2>&1
python3 shader_packs/inspect.py --limit 20 "$trace"
```

`inspect.py` accepts logs, frame graph files and folders. It lists shaders by GPU time per frame. Add `--route` to count only frames after the scripted input starts.

- **single-ID GPU ms/frame** covers GPU samples that contain one shader. Samples shared by several shaders are totaled separately, because their time cannot be split.
- **empty** counts passes with a zero dispatch size. **unknown** counts passes that were incomplete or not measured.

Tracing adds overhead. To compare performance, run the same route with tracing off and compare frame times.

## Compare reconstruction

`MARTINI_RECONSTRUCTION` replaces the game's final temporal upscale. Unlike the pack's other shaders, these modes change the image on purpose. They are experimental and off by default.

| Value | Effect |
| --- | --- |
| `leonida` | Uses the pack's [temporal shader](leonida/temporal.metal). Requires `MARTINI_SHADER_PACK`. |
| `metalfx-temporal` | Uses MetalFX temporal scaling with the game's depth, motion, jitter and exposure. |
| `metalfx` | Uses MetalFX spatial scaling on the current frame only. |

All three work only for one known shader that upscales 1280 × 720 to 1920 × 1080. Martini keeps the translation for any other input, and for every dispatch when `MARTINI_VERIFY_SHADER_PACK=1`.

The MetalFX modes still run the original upscale to keep its history, so their timings include both.

To compare two modes, record each one with the same save and the same timed input:

```sh
capture=$(mktemp -d)
MARTINI_KEYS='42:Enter,128:W:3,131:W:12' \
MARTINI_FRAME_GRAPH="$capture/graph.jsonl" MARTINI_FRAME_GRAPH_FRAMES=route,64 \
MARTINI_FRAME_GRAPH_IMAGES=sequence MARTINI_SHADER_PACK="$PWD/shader_packs/leonida" \
MARTINI_RECONSTRUCTION=leonida ./run_game.sh --seconds 175
```

Adjust the key times to your game's loading time. Then build the `reconstruction-quality` target and compare the two captures:

```sh
"$MARTINI_BUILD/reconstruction-quality" REFERENCE.jsonl CANDIDATE.jsonl
```

Check the match coverage first. Low coverage makes the other numbers unreliable. Lower luma and edge errors mean closer agreement with the reference. Always look at the moving images too, because blur can lower the motion error.

### Inspect the inputs

`temporal_reconstruction.py` checks that a capture contains the expected chain of passes and that each frame's history feeds the next. Record at least two consecutive frames, because the first one has no history to check. Don't use `MARTINI_FRAME_GRAPH_IMAGES=sequence`, which leaves out the passes it reads.

```sh
python3 shader_packs/temporal_reconstruction.py /path/to/graph.jsonl
python3 shader_packs/temporal_reconstruction.py --lighting /path/to/graph.jsonl
```

`--lighting` checks the lighting passes before the upscale instead. Each output line describes one frame. `matched` is true when the passes were recognized, and `reason` gives the first failed check. A match confirms the connections between passes, not the pixel values.

## Write a replacement

1. **Get the manifest entry.** Record a log with `MARTINI_SHADER_INTERFACES=1`, then print the entry for your shader. The ID is the first 16 digits of the shader's digest.

   ```sh
   python3 shader_packs/inspect.py --entry eae3498e6553afa8 "$trace/probe.log"
   ```

2. **Create the pack.** Make a folder with a `pack.json` file. Add the entry to `kernels` and set `source` to a `.metal` file in the same folder.

   ```json
   {
     "version": 1,
     "kernels": [
       {
         "shader": "eae3498e6553afa8e895ba28f6ff76c76ed7db26e36a3794455b22a18a1a24a6",
         "source": "count.metal",
         "threads": [1024, 1, 1],
         "buffers": [[1, 0], [1, 96], [0, 1920], [1, 64]],
         "writable": 8,
         "formatted": 4
       }
     ]
   }
   ```

3. **Write the function body.** The file holds only the body of `guest_compute`. Martini adds the signature, helper functions and closing brace. The file cannot contain `#` or `kernel void`.
4. **Check the files** with `python3 shader_packs/inspect.py --pack PATH`. This checks the manifest and sources. The Metal compiler runs when the game prepares its pipelines.
5. **[Verify the pack](#verify-a-pack)** in several scenes, then measure it in a separate run.

Pay attention to partial groups at the edges, empty dispatches, format conversion, resources bound twice and lane order. Every lane must reach each threadgroup barrier.

Keep game binaries, shader dumps, saves and captures out of the pack.

### Manifest fields

| Field | Value |
| --- | --- |
| `version` | `1`. |
| `kernels` | 1 to 256 entries, each with a different `shader`. |
| `shader` | The full 64-digit digest, in lowercase. |
| `source` | A `.metal` file name in the pack folder. UTF-8, up to 256 KiB. |
| `threads` | The three threadgroup dimensions, 1 to 1024 threads in total. |
| `buffers` | 1 to 28 `[descriptor table, byte offset]` pairs in Metal argument order. |
| `writable`, `formatted` | Bit masks. Bit `i` describes buffer `i`. |
| `interface` | A digest of the full layout. Replaces `buffers`, `writable` and `formatted` for shaders that use more than plain buffers. |

## Run the tests

After building the test targets:

```sh
ctest --test-dir "$MARTINI_BUILD" -R 'shader-pack|leonida' --output-on-failure
```

The tests cover manifest checks, fallback, the inspection tool and a GPU comparison of the tile shaders. The GPU test is skipped on unsupported hardware.
