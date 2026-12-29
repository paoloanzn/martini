# Martini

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

## Common feature flags

Set flags in the shell, e.g. `MARTINI_REPORT_HDR=1 ./run_game.sh`. Use the same output, scale and upscaler settings when translating and launching the EXE.

| Environment variable | Effect |
| --- | --- |
| `MARTINI_OUTPUT` | Output resolution, e.g. `1920x1080` (default `1280x720`). |
| `MARTINI_RENDER_SCALE` | Internal render scale from `0.5` to `1.0` (default `2/3`). |
| `MARTINI_UPSCALER` | Upscaler mode: `6` (default), `7`, `9` or `9-check`. |
| `MARTINI_REPORT_HDR=1` | Report HDR support to the game. |
| `MARTINI_PRESENT_INTERPOLATION=on` | Enable frame interpolation. |
| `MARTINI_NO_SHADER_CACHE=1` | Disable the disk shader cache. |
| `MARTINI_NO_SHADER_PREWARM=1` | Disable shader prewarming. |
| `MARTINI_KEYS=5:Enter,10:W:2` | Press Enter at 5 seconds, then hold W for 2 seconds at 10 seconds. |

Find additional switches: `git grep -hoE 'MARTINI_[A-Z0-9_]+' -- '*.cpp' '*.h' '*.hpp' '*.mm' | sort -u`.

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

`MARTINI_FRAME_GRAPH_FRAMES` takes `FIRST[,COUNT]` (up to 120 frames). Use `frames` for final images only or omit `MARTINI_FRAME_GRAPH_IMAGES` to skip readbacks. For timing runs, omit all three graph flags and use `--telemetry light --jsonl PATH`.
