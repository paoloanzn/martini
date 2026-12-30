# Martini

Martini runs Xbox Series X|S games on Apple silicon Macs. It translates a game's x86-64 code and its shaders, then runs them natively with Metal. Martini includes no game files. You supply your own.

## How it works

1. **Translate the code.** Before the first launch, `translate-image` converts the game executable and each DLL to C. Clang compiles the result to arm64 libraries.
2. **Prepare the shaders.** Martini translates the game's shaders to Metal and caches the compiled pipelines.
3. **Run the game.** The `martini` binary loads the translated libraries and supplies native versions of the console services they call, such as graphics, audio, input and saves.

## Requirements

- An Apple silicon Mac with macOS 15 or later.
- Xcode with the macOS 26 SDK. This is the toolchain CI uses. Xcode 16.4 lacks C++ library features that Martini needs.
- CMake 3.28 or later, Python 3 and the Homebrew packages below.

## Build

Choose a build folder outside the checkout. CMake rejects one inside it.

```sh
brew install cmake llvm ninja zydis opus
export PATH="$(brew --prefix llvm)/bin:$PATH"
export MARTINI_BUILD="$HOME/martini-build"

cmake -S . -B "$MARTINI_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMARTINI_LINT=OFF \
  -DCMAKE_PREFIX_PATH="$(brew --prefix)" -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" \
  -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DCMAKE_OBJC_COMPILER=/usr/bin/clang -DCMAKE_OBJCXX_COMPILER=/usr/bin/clang++
cmake --build "$MARTINI_BUILD"
```

The first configure downloads a small set of texture format tables and checks their hash. `MARTINI_LINT` is on by default and runs clang-tidy on every file it builds.

Run the tests with:

```sh
ctest --test-dir "$MARTINI_BUILD" --output-on-failure
```

## Martini Launcher

Martini Launcher is a macOS app that builds Martini, translates games, runs them and records diagnostics. Build and open it with:

```sh
open "$(./launch/build-app.sh)"
```

To check your setup without a game, choose **Render Test**. The [launcher guide](launch/README.md) covers setup, settings and troubleshooting.

## Run a game

These steps use the terminal. The launcher can do the same work.

### 1. Translate the game

Translate the executable and each DLL with `compile_image.sh BUILD IMAGE OUTPUT.dylib`. The output must be a new file outside the checkout. Name each DLL translation in lowercase, for example `example.dll.dylib`.

```sh
mkdir -p "$HOME/martini-game/dlls"
./benchmarking/compile_image.sh "$MARTINI_BUILD" /path/to/game.exe "$HOME/martini-game/game.dylib"
./benchmarking/compile_image.sh "$MARTINI_BUILD" /path/to/example.dll "$HOME/martini-game/dlls/example.dll.dylib"
```

The translated executable is tied to the output size, render scale and upscaler. To change the defaults, set the [display variables](#display-and-input) before this step and use the same values when you launch.

### 2. Launch it

Keep `MicrosoftGame.Config` beside the executable. The game writes its saves to the title data folder, so use a **copy**.

```sh
export MARTINI_EXE=/path/to/game.exe
export MARTINI_UNIT="$HOME/martini-game/game.dylib"
export MARTINI_DLLS="$HOME/martini-game/dlls"
export MARTINI_TITLE_DATA=/path/to/copied-title-data

./run_game.sh
```

All four variables and `MARTINI_BUILD` are required.

## Launch options

`run_game.sh` passes its arguments to `martini guest`:

| Option | Effect |
| --- | --- |
| `--seconds N` | Stop after `N` seconds. |
| `--telemetry off\|light\|deep` | Set the level of timing data. Default: `off`. |
| `--jsonl PATH` | Write the timing data to this file. |

For example, this launch turns on HDR and frame interpolation for an executable translated at 1080p:

```sh
MARTINI_OUTPUT=1920x1080 MARTINI_REPORT_HDR=1 MARTINI_PRESENT_INTERPOLATION=on ./run_game.sh
```

### Display and input

The first three variables must match the values used to translate the executable.

| Variable | Default | Effect |
| --- | --- | --- |
| `MARTINI_OUTPUT` | `1280x720` | Output size: `1280x720`, `1664x936`, `1920x1080`, `2560x1440` or `3840x2160`. |
| `MARTINI_RENDER_SCALE` | 2/3 | Internal render scale, from `0.5` to `1.0`. |
| `MARTINI_UPSCALER` | `6` | Upscaler mode: `6`, `7`, `9` or `9-check`. |
| `MARTINI_REPORT_HDR` | off | Set to `1` to report HDR support to the game. |
| `MARTINI_PRESENT_INTERPOLATION` | off | Set to `on` to enable frame interpolation. |
| `MARTINI_MOUSE_LOOK` | on | Set to `0` to disable mouse look. |
| `MARTINI_MOUSE_LOOK_SENSITIVITY` | `0.025` | Mouse sensitivity, a positive number. |
| `MARTINI_KEYS` | unset | Scripted input as `SECONDS:KEY[:HOLD]`, separated by commas. `5:Enter,10:W:2` presses Enter at 5 seconds and holds W for 2 seconds at 10 seconds. Replaces live input. |

### Pipeline cache

`--pipelines-only` compiles the game's Metal pipelines and exits without starting gameplay. It works from a saved plan, which lists the pipelines the game used.

```sh
./run_game.sh --pipelines-only --discover        # run the game to collect a plan, then compile
./run_game.sh --pipelines-only                   # compile from the saved plan
./run_game.sh --pipelines-only --rebuild-cache   # recompile from the saved shader inputs
```

- `--discover` runs the game for 240 seconds on a temporary copy of the title data. Change the time with `MARTINI_COLLECTION_SECONDS`. The other modes need only `MARTINI_BUILD` and a saved plan.
- `--keep-cache` discards all changes to Martini's cache. Add it to any mode for a trial run.
- `--rebuild-cache` replaces Martini's entries for the current settings. It leaves Apple's system caches alone.

Use the same shader settings here as in a normal launch.

| Variable | Effect |
| --- | --- |
| `MARTINI_CACHE` | Use this existing folder as the cache. Default: the cache with the saved replay plan if there is one, otherwise your macOS user cache folder. |
| `MARTINI_PREWARM_WORKERS` | Limit the number of pipeline preparation workers. |
| `MARTINI_NO_SHADER_PREWARM=1` | Disable background shader preparation. |
| `MARTINI_NO_SHADER_CACHE=1` | Disable the shader cache. |
| `MARTINI_NO_LIBRARY_CACHE=1` | Disable the Metal library cache. |
| `MARTINI_NO_PIPELINE_ARCHIVE=1` | Disable the compiled pipeline archives. |

### Native shader packs

A shader pack replaces selected translated shaders with handwritten Metal code. Packs are off by default. The [shader pack guide](shader_packs/README.md) explains how to use the included Leonida pack and how to write your own.

## Inspect telemetry with `frame_graph`

Martini Frame Graph is a viewer for recorded frames. It shows command timings, render passes, resources and images. This example records frames 384 and 385, then opens the capture:

```sh
capture=$(mktemp -d)
MARTINI_FRAME_GRAPH="$capture/graph.jsonl" \
MARTINI_FRAME_GRAPH_FRAMES=384,2 \
MARTINI_FRAME_GRAPH_IMAGES=passes \
  ./run_game.sh --seconds 60 --telemetry deep --jsonl "$capture/frames.jsonl"
swift run --package-path frame_graph MartiniFrameGraph "$capture" 384
```

| Variable | Effect |
| --- | --- |
| `MARTINI_FRAME_GRAPH` | Absolute path of the graph file. Turns on graph capture. |
| `MARTINI_FRAME_GRAPH_FRAMES` | `FIRST[,COUNT]`, up to 120 frames. `route,COUNT` starts on the frame after the first `MARTINI_KEYS` entry with a hold time. |
| `MARTINI_FRAME_GRAPH_IMAGES` | `passes` saves images for each pass, `frames` saves final images and `sequence` saves only the presentation passes and final images. Leave unset for no images. |

Graph capture and deep telemetry slow the game down. To compare frame times, leave all three variables unset and use `--telemetry light`.

### Diagnose GPU failures

| Variable | Effect |
| --- | --- |
| `MARTINI_ENCODER_STATUS=1` | Request Metal encoder status without tracing every pipeline. On failure, inspect the faulted and affected encoders, last completed encoder and first pending encoder when the driver supplies them. A compute label spans the first and last guest dispatches in that encoder. |
| `MARTINI_WATCH_DISPATCH=2da4beb386509b77` | Use one exact 16-digit compute shader ID. Bracket each matching dispatch with GPU progress signals and report the last completed and next checkpoint on errors or missing callbacks. This changes encoder boundaries and timing. Disable for benchmarks. |

## Repository layout

| Folder | Contents |
| --- | --- |
| `cpu_translation/` | x86-64 to C translator |
| `shader_translation/` | Console shader to Metal translator |
| `metal_graphics/` | Metal renderer, pipeline cache and shader pack loader |
| `presentation/` | Game window and frame presentation |
| `xbox_host/` | Native versions of the console services |
| `shader_packs/` | Handwritten Metal shaders and their tools |
| `launch/` | Martini Launcher and the `martini` command line |
| `frame_graph/` | Martini Frame Graph viewer |
| `telemetry/` | Timing capture and analysis tools |
| `benchmarking/` | Image translation, replay and comparison scripts |
| `linting/` | Source checks |

## License

Martini is licensed under the [GNU General Public License v3.0](LICENSE). You can use, change and share it. If you distribute Martini or a modified version, you must provide the source under the same license.
