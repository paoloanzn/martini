# Martini Launcher

Martini Launcher is a macOS development tool for building Martini, running a translated game, and collecting Metal diagnostics. A **scheme** holds the paths and settings for an experiment. An **action** chooses what to do with them. The inspector shows the steps that will run.

[Get started](#get-started) · [Development profile](#development-profile) · [Actions](#choose-an-action) · [Build and translation](#build-and-translate) · [Pipelines](#pipelines) · [Runtime flags](#runtime-flags) · [Telemetry](#telemetry-and-frame-graphs) · [Shortcuts](#keyboard-shortcuts) · [Troubleshooting](#troubleshooting)

![General in the Development scheme, with Probe Entry selected, the checkout and guest files in the center, and the two-step Launch Plan on the right](screenshots/general.png)

## Get started

Use an Apple silicon Mac with Metal, macOS 15 or later, and Swift 6 with the macOS SDK. Build with the macOS 26 SDK or newer to get Liquid Glass on supported systems. Run these commands from the Martini checkout.

```sh
open "$(./launch/build-app.sh)"
```

The script builds and signs `launch/.build/Martini Launcher.app`. The **Build folder** in General is a separate, out-of-tree CMake build of the native executable. You can point it at a build you already use from Terminal.

### Check the toolchain without a game

1. Choose **Render Test** in the toolbar. In **General**, check **Checkout** and enter a **Build folder** outside the repository.
2. Turn on **Build before running** if the folder does not contain a current `martini` executable. For a new build, see [Build and Translate](#build-and-translate).
3. Set **Frames** to `120` and **Output** to **Verify**. Press **⌘R**. The console opens as each step runs. Look for **Succeeded** at the bottom of the inspector.
4. To check capture support, choose **Metal Capabilities** and run it. To try the viewer, return to **Render Test**, select **Deep** in Telemetry, and run again.

### Run a game

Choose **Run Game** for a visible session or **Probe Entry** for runtime diagnostics. Probe Entry starts offscreen unless **Show guest window** is enabled.

| General field | What to select |
| --- | --- |
| Checkout | The folder containing `CMakeLists.txt` and `run_game.sh`. |
| Build folder | The native build directory containing `martini`, or a new location if building first. |
| Executable | The original game `.exe`. Keep `MicrosoftGame.Config` and the game DLLs beside it. |
| Translated EXE | The matching `.dylib` produced by Translate Images. |
| Translated DLLs | The directory containing lowercase `*.dll.dylib` files. It can be the same directory as the translated EXE. |
| Title data | A **writable copy** of the title directory, such as `7952987A`, containing `saves/` and `storage/`. Choose the directory itself, one level above `saves/`. |

Type an absolute path, use `~/` for your home folder, drag a Finder item onto a path row, or click **Choose…**. Hover to read a long path. Control-click a row to clear it or reveal the item in Finder.

Check **Display** against the settings used for translation. For an interactive run, clear **Input → Key sequence** and leave **Time limit** empty. Press **⇧⌘L** to review the command, then **⌘R** to run. Close the guest window to finish normally.

> **Save data**
>
> Run Game and Probe Entry can write directly to the selected copy. Duplicating a scheme copies the path and leaves both schemes pointing to the same files. Choose a separate copy for each experiment that needs a clean starting state.

## Development profile

The screenshots show the local **Development** scheme derived from the successful `run271` profile. These paths live in the current Mac’s preferences. A fresh install starts with a new Development scheme and imports any available path variables from its launch environment.

| Setting | Local value |
| --- | --- |
| Action | **Probe Entry**, **Trap**, 140 seconds, **Build before running** enabled |
| Build | Release, 4 jobs, lint off, existing Ninja build |
| Guest | FreeRoam title-data copy, asynchronous title work off |
| Display | `1920x1080`, render scale `0.6667`, upscaler `6`, hang watchdog disabled |
| Pipelines | Explicit ahead-of-time preparation, console pipelines off, graphics budget 10 ms, 12 compute workers, existing Martini AOT cache |
| Memory | Texture budget 2,400 MB |
| Input | Enter at 42 seconds, first held movement at 120 seconds |
| Telemetry | Deep, submission timing on, five frames starting at **First Timed Input**, **Frames and Passes** |
| Diagnostic files | `final.ppm` on an offscreen probe, plus `failed.dxbc` and `failed.dxbc.batch` if shader capture is triggered |

**To see the game**, enable **General → Show guest window** before running. The [console screenshot](#command-and-console) shows the windowed check. The saved scheme uses offscreen rendering for the final-frame readback. For a menu-only check, duplicate the scheme, clear the key sequence, change the graph start to **Frame Number** or turn recording off, then close the guest window at the menu.

The input schedule below reconstructs the Enter and route timing from the capture and the movement sequence in [the replay script](../benchmarking/replay_route.sh). The 140-second profile ends during the route. Increase the time limit to play the rest.

```text
42:Enter,120:W:15,135:D:4,139:W:15,154:A:4,158:S:15,173:D:4,177:W:15,192:A:4,196:W:10,206:D:4,210:S:15,225:A:4,229:W:11
```

The local build, translations, and capture destination are in a macOS temporary directory. The working title copy is in `launch/.build/7952987A`. Cleaning either location can invalidate these paths. Keep long-lived builds, captures, and save copies in durable folders outside the checkout. The GUI invokes the native probe directly. The replay script adds its own sandbox, locks, fresh save restoration, and benchmark checks.

## Work with schemes

- **Create a variant.** Open the scheme menu in the toolbar and choose **Duplicate Scheme…** (⇧⌘D). Give the copy a unique name. The copy exists as soon as the rename sheet opens.
- **Switch or rename.** Use the same menu. Changes save automatically, including the selected action. Settings that do not apply to the current action stay in the scheme.
- **Delete.** Choose **Delete Scheme…** and confirm. At least one scheme is kept. Deleting a scheme leaves the files, caches, and captures on disk.
- **Resolve a problem.** Open the inspector with the trailing toolbar button. Click an item under **Setup Required** to choose a missing path or go to its setting. Running also takes you to the first issue. Review **Launch Plan** after switching actions.

On first launch the app can import `MARTINI_BUILD`, `MARTINI_EXE`, `MARTINI_UNIT`, `MARTINI_DLLS`, `MARTINI_TITLE_DATA`, `MARTINI_RUNTIME_SEEDS`, and `MARTINI_CACHE` (falling back to `MARTINI_CACHE_DIR`). To inherit shell exports, quit the app and start `"launch/.build/Martini Launcher.app/Contents/MacOS/Martini Launcher"` from that shell before saving a scheme. Existing schemes keep their own values.

## Choose an action

The toolbar action menu and **General → Action** edit the same selection.

| Action | What runs | Inputs or result |
| --- | --- | --- |
| Run Game | [`run_game.sh`](../run_game.sh) | Runs the guest in a Metal window with the selected title copy. |
| Pipelines Only | `run_game.sh --pipelines-only` | Compiles a saved plan or collects one first, then exits. |
| Build | `cmake --build` | Configures when needed and builds the selected target. |
| Translate Images | [`compile_image.sh`](../benchmarking/compile_image.sh) | Produces a new translated EXE, missing DLLs, or both. |
| Probe Entry | `martini probe-entry` | Runs the guest with diagnostics, optionally in a window. |
| Link DLLs | `martini link-dlls` | Checks linkage using the original EXE and translated DLL folder. |
| Probe DLLs | `martini probe-dlls` | Initializes translated libraries in diagnostic mode. |
| Render Test | `martini --frames N` | Renders a test pattern offscreen or in a window. **Verify** reads back offscreen pixels. |
| Metal Capabilities | `martini capabilities` | Reports the device, counter sets, sampling, and capture support in the console. |
| Shader Info | `martini shader-info` | Inspects shader containers in a file or directory chosen under **Shader source**. |

For a game or probe, **Time limit** accepts positive whole seconds. The guest timer starts after preparation, so the total elapsed time includes additional build, startup, and shutdown work. **Unimplemented imports → Trap** stops at missing behavior. **Return Zero** lets execution continue with a zero result, which may change guest behavior.

## Build and Translate

![Build and Translate with four jobs, Release configuration, lint disabled, and the executable display settings](screenshots/build-and-translate.png)

**⌘B** builds the **Build-only target** without changing the action. Choose `martini`, `translate-image`, `summarize`, `guest-tests`, or `all`. Building `guest-tests` compiles the test binary. **Build before running** always builds `martini` for runtime actions.

A new native build uses CMake 3.28 or later, Ninja, Apple Clang, LLVM (including clang-tidy and clang-format), Zydis 4, Opus, libffi, and zlib. Translation and pipeline management also use Python 3. See the [native build configuration](../CMakeLists.txt) for dependency lookup and the pinned BCPack tables. Existing builds keep their CMake configuration until you enable **Reconfigure existing builds**. Turn that on when changing **Configuration** or **Run lint checks**.

### Translate a new image

1. Choose **Translate Images**, then select **Executable**, **Missing DLLs**, or **Executable and Missing DLLs** in **Build & Translate**.
2. Set **Display → Translation** first. Check the summary under **Executable settings**.
3. In **General**, select the original EXE. For an EXE translation, choose a **new** `.dylib` filename in an existing out-of-tree directory. For DLLs, select an existing output directory. Use an empty one to translate every eligible DLL beside the EXE.
4. Leave **Runtime seeds** empty to use `runtime-seeds.txt` beside each output, or point to a specific seed file. Press **⌘R**. The script builds the translator and caps parallel jobs at six.
5. Switch to **Run Game** or **Probe Entry** and check the paths. Existing libraries are preserved. To replace a translation, use a new filename or an empty output folder.

## Pipelines

![Pipelines with the saved plan located, cache controls, explicit AOT preparation, and compilation budgets](screenshots/pipelines.png)

Choose **Use Pipelines Only** on this page to switch actions. The top section controls that action. The preparation and compilation flags below it also apply to guest runs.

- **Use Saved Plan** reads `martini-pipelines-v1`. No guest files are needed. Click **Show in Finder** to inspect the plan.
- **Run Guest First** collects a plan using a temporary copy of the title data. It uses **Input → Key sequence**, falling back to `42:Enter:0.25`, and defaults to 240 seconds. Allow enough time to reach gameplay. Closing the collection window early can leave discovery incomplete.
- **Show preparation window** displays Metal compilation progress. Discovery has its own progress window.

| Rebuild from shader inputs | Discard cache changes | Result |
| --- | --- | --- |
| Off | Off | Reuse existing entries and save misses. |
| Off | On | Work on a disposable cache copy, including discovery changes. |
| On | Off | Recompile from stored shader inputs and publish matching entries after success. |
| On | On | Measure a cold Martini rebuild and discard the results. Apple’s system caches remain in place. |

Set **Cache folder** to an existing directory for comparisons across actions. With the field empty, `run_game.sh` checks the private `org.martini/martini-aot` cache under the Darwin user cache directory for a saved plan, then falls back to the user cache. Probe Entry calls the binary directly, so set the path explicitly to reuse the same plan. Leave **Prewarm workers** empty for automatic selection. Metal can impose a lower concurrency limit.

## Runtime flags

### Display

![Display with the translation values used by the local EXE and the separate presentation controls](screenshots/display.png)

**Translation** settings are baked into the executable. Keep output resolution, render scale, upscaler, interface plane, watchdog, and maximum frame delta consistent with the EXE. Translate to a new file after changing them. Render scale accepts `0.5` through `1.0`. A fresh scheme shows `1280x720`, two-thirds scale, and upscaler `6`.

**Presentation** controls HDR reporting, frame interpolation, frames in flight (0–42), delay, and plane selection. Keep these fixed when comparing scheduling experiments.

### Input

For manual play, leave **Key sequence** empty. **Mouse look** is enabled by default. **Sensitivity** takes a positive number. For playback, enter comma-separated events in the form `time:key[:duration[:amount]]`.

| Example | Effect |
| --- | --- |
| `5:Enter` | Press Return five seconds into playback. An omitted duration lasts 0.2 seconds. |
| `10:W:2` | Hold W from second 10 through second 12. This is a timed input for graph capture. |
| `12:D:1.5:0.75` | Apply D for 1.5 seconds at 75% magnitude. |

Times and durations are in seconds, up to 86,400. Magnitude ranges from 0 to 1. Use a single ASCII letter or digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`, `Left`, or `Right`. **Restore live input after playback** hands control back after the last scheduled key ends. For an automated route, check that the time limit actually reaches the event of interest.

### Find and compare settings

Use **Find Setting** to search across pages by label, group, page, or environment name. For example, search for `MARTINI_FRAME_OVERLAP`. Sidebar badges count explicitly set flags. **Modified Flags** at the bottom of the sidebar and **Edit** in the inspector collect these overrides in one editable view. You can search within that list. Select a sidebar page to clear the filters.

![Modified Flags grouped by their original pages, with reset buttons and the corresponding environment values in the inspector](screenshots/modified-flags.png)

Use the reset arrow beside an override, or Control-click a row and choose **Reset to Default** or **Copy Variable Name**. A switch may remove an environment variable or export `0`, depending on how the runtime interprets it. The modified count excludes paths, action settings, capture controls, and custom environment rows. A value explicitly pinned to a default can still appear in the list. Review **Command** to see exactly what applies to the selected action.

| Page | When to use it |
| --- | --- |
| Scheduling | Compare submission, batching, compute, barriers, and synchronization. An explicit **Passes per command buffer** value (1–384) takes precedence over automatic overlap. |
| Shaders | Test optimization, shader translation, specialization, or lighting. **BVH builder** enables experimental software traversal. Run discovery with it enabled first. By default, BVH intersections report misses. **Metal ray query selection** alone cannot enable hardware traversal in the current game path. |
| Memory | Adjust the texture budget, residency policy, texture scanning, uploads, resource views, and mirroring. **Cache uploads** defaults to on so producers and consumers can share one Metal buffer. **Upload chunks** defaults to on with **BVH builder**. Keep both enabled for software traversal. |
| Guest | Control asynchronous work, publishing, page allocation, audio, and streaming. **Stream pool** accepts MB or a range such as `1600-2000`. |
| Tracing | Limit logs to a host subsystem, allocation, pipeline, draw, pass, or resource flow. Enable **Progress** here for **Telemetry → Import timings**. |
| Debug Options | Isolate draws, collect failed shaders, dump images or audio, and inspect rendering changes. Use separate output paths to avoid reusing files. |
| Environment | Click **Add Variable** for an experimental `MARTINI_` or `MTL_` setting with no dedicated control. Uncheck a row to retain it without exporting it. Use the minus button to remove it. |

In **Scheduling → Compute**, set **Skip empty dispatches** to `verify` and capture a few gameplay frames. The GPU checks the arguments at the start of long indirect compute runs. Verification keeps the original dispatches and tags predicted empty passes with `gpu_empty_prefix` in the graph JSONL. Open **Timeline → Insights → Dispatch checks** in Martini Frame Graph. Check for unexpected live grids or unavailable measurements. Use `1` to skip that work, or reset the setting to disable the experiment. Measure frame times with **Light** telemetry and graph capture off. Waiting for the GPU result can cost more than the work it saves.

With **Compute batch gates** enabled, set **Batch indirect grids** (`MARTINI_COMPUTE_GRID_BATCH`) to **Verify** to compare eligible batches against individually prepared grids. Dispatches use the individual grids during verification. Look for `Metal grid batch` in the console. Every line should report `mismatches=0`. Confirm that the run checked both live and empty grids. A single batch can legitimately have `live=0`. Choose `1` to use batched grids, `0` to disable batching or **Default** to let the runtime decide.

**Split material grid commands** (`MARTINI_COMPUTE_GRID_SPLIT`) puts eligible material grid producers and consumers in separate Metal command buffers linked by an event. In **Memory → Residency**, **Keep heap tables** (`MARTINI_KEEP_HEAP_TABLES`) lets the runtime release spare allocations under memory pressure before discarding the cached tables. Reset either switch to inherit the runtime setting.

Environment names accept uppercase letters, digits, and underscores after the prefix. Duplicate and reserved names block launch. Values are literal, saved with the scheme, and visible in commands. Keep secrets out of these fields. Runtime overrides do not change the CMake build. Translation receives its own display, job, and seed settings.

### Load a native Metal shader pack

Under **Shaders → Native Metal**, choose **Shader pack** and select the folder containing `pack.json`. The included [Leonida pack](../shader_packs/README.md) lives in `shader_packs/leonida`. Only select packs you trust. Each pack contains code that runs on the GPU. Use the reset arrow to return to translation. Restart the run after changing the pack.

Look in the console for `shader pack: loaded`, then `shader pack: applied` for each replacement. A loaded pack can have zero matches. Enable **Log compute interfaces** when collecting a manifest for a new build. This adds diagnostic lines to the console. Turn it off when timing a run.

Enable **Verify pack against translation** for a correctness run. The console reports `checking` for selected kernels. Martini runs supported replacements on scratch outputs and keeps the translated result on screen. Check for `shader check` lines with positive byte counts, `completed=1` and `mismatches=0`. A skipped dispatch provides no comparison. Switch verification off before measuring performance or using the native result.

### Inspect material detail

**Resolve layered material textures** follows the garment's material record to find its roughness, normal and overlay maps. It works independently of a shader pack. Turn it off to compare the original descriptor scan in a matching scene. The renderer checks the exact shader and buffer layout before following a record.

On macOS 26 and later, choose **Shaders → Native Metal → Material mip bias → Guest** to test the secondary bias stored in the title's sampler descriptors. This affects filtered textures with mipmaps before lighting. It can reveal finer detail when those texture levels are resident. Check fine patterns in motion for shimmer. Keep reconstruction, the texture budget, the camera and the save constant. Choose **Default** to restore primary bias only. No shader pack is required.

### Compare upscalers

Under **Shaders → Native Metal → Reconstruction**, leave **Default** selected for the original resolve. The other modes are experiments for the 1280 × 720 scene with 1920 × 1080 output. **Leonida Temporal** requires the Leonida folder and replaces the final resolve. **MetalFX Temporal** and **MetalFX Spatial** use Apple's scalers for comparison and retain the original history passes. Turn pack verification off before selecting any of them. A different resolution, shader or resource layout can leave the original in place. Check the console for `Leonida:` or `MetalFX:` messages.

For a motion comparison, set **Telemetry → Frame Graph → Images** to **Frame Sequence Only**. Choose **First Timed Input**, record 64 frames and use the same timed movement in each run. **Final Frames** also saves the full pass and resource graph. Use that mode on a few frames to [audit the reconstruction chain](../shader_packs/README.md#compare-reconstruction). Turn off **Record frame graph** before measuring displayed frame times.

### Compare material shaders and resource bindings

In **Shaders → Optimization**, enter a comma-separated list of 16-digit compute shader IDs in **Optimize wave control flow** (`MARTINI_WAVE_REGIONS`). Clear the field to restore the default. For example, `f0c91b4d2578f5bf` selects a wave64 material mask kernel for structured branches. The experimental setting `d9978c76c746d809` lets two 32-lane SIMD groups work independently on either side of one shared memory barrier. Martini checks the control flow and keeps the existing scheduler for unsupported layouts.

For **Share upscaler lightness samples** (`MARTINI_TILE_LIGHTNESS`), choose **Verify** and check the console for `lightness check`. Each matching full 1080p dispatch should report `completed=1 taps=18662400 differences=0`. The original result stays on screen during verification. Choose **1** to time the optimized path or **0** to disable it. Other upscalers may never run this shader.

In **Shaders → Optimization**, **Reduce wave vote barriers** (`MARTINI_WAVE_VOTES`) accepts comma-separated compute shader IDs such as `191ecaed66eea3b1,65de113e23fa4fdd`. Each ID must have exactly 16 hexadecimal digits. Eligible wave64 kernels can keep per-lane comparisons local and alternate shared storage for whole-wave votes. Leave the field blank to inherit the runtime setting.

In **Shaders → Optimization**, leave **Reduce pixel shader guards** blank to use **Verified materials**, the renderer’s default set. Enter `0` to disable the reduction, `1` to try every eligible shader, or a comma-separated list such as `1cd9bc634417a981,01999631eaafe981` to select specific shaders. Each ID must contain exactly 16 hexadecimal digits. Existing schemes keep their explicit values.

Enter shader IDs in **Verify fragment shaders** to compare the original and reduced shaders on separate scratch targets. The original handles the live draw for those IDs. **Comparisons per shader** accepts a positive whole number when a list is present and defaults to one. In the console, look for `MRTVERIFY` with `status=equal` and nonzero coverage. This confirms agreement on the sampled inputs. Reset both fields before measuring performance.

In **Memory → Resources**, **Descriptor reuse** defaults to `1`. Select **Verify** to compare repeated buffer lookups with fresh bindings, or `0` to disable reuse.

**Reuse in-flight uploads** (`MARTINI_INFLIGHT_UPLOADS`) is off by default. After **Cache uploads** evicts a registration, this option lets another command reuse its Metal buffer if the page range matches exactly, the guest reservation is still current and a command still holds the buffer. The upload cache budget stays unchanged.

**Bimodal cache insertion** (`MARTINI_UPLOAD_BIP`) is optional and requires **Reuse in-flight uploads**. If reuse is off, the runtime ignores this setting and the game can still launch. When the cache needs space, most new registrations start near the eviction end of the list. A cache hit promotes a registration so frequently reused ranges can survive a long scan.

In **Shaders → Ray queries**, **Probe native ray intersections** checks one sample of guest geometry against a CPU reference. Look for `Metal RT probe` in the console. This opt-in diagnostic leaves game lighting and traversal unchanged and runs independently of **Metal ray query selection**.

## Telemetry and frame graphs

![Telemetry set to Deep, with five frames at the first timed input, pass images, and submission timing enabled](screenshots/telemetry.png)

Select **Run Game**, **Probe Entry**, or **Render Test**. Choose a **Capture folder**, then select a detail level. The default destination is `~/Library/Logs/Martini`. Each capture gets a new directory with a UTC timestamp and a short identifier.

| Goal | Settings | Output |
| --- | --- | --- |
| No timing stream | **Off** | No `frames.jsonl`. Guest graph capture can still run. |
| Compare frame times | **Light**, graph off, extra traces off | `frames.jsonl` with frame and timing data |
| Investigate a stall | **Deep** | `frames.jsonl` with additional command and CPU detail |
| Inspect guest passes and resources | **Record frame graph** on | `graph.jsonl` for the selected frames |
| Inspect the Metal test in Xcode | **Render Test**, **Deep**, **Record Metal GPU trace** | `render.gputrace` on supported devices |

To identify costly compute shaders, choose **Deep** and enable **Telemetry → Timing → Log compute shader IDs per GPU sample** (`MARTINI_TRACE_COMPUTE`). On supported devices, match `compute stage` console lines to `gpu_compute` events in `frames.jsonl` using frame, command and sample number (`amount`). Multiple shader IDs can share one duration. Switch back to **Light** and disable the extra logging to compare frame times.

For command timeouts, turn on **Telemetry → Timing → Trace command scheduling** (`MARTINI_TRACE_COMMAND_SCHEDULE`). Look for `Metal unreported` lines with `trace_schedule=1`. A positive `scheduled_ns` shows when the scheduling callback ran. A zero means the callback had not been observed when the report was written. Turn this option off for performance comparisons because it adds a native callback to each tracked command buffer.

### Capture a specific moment

1. Select **Run Game** or **Probe Entry** and turn on **Record frame graph**.
2. Choose **Frame Number** and enter a nonnegative frame index, or choose **First Timed Input**. A timed input has an explicit duration. With `5:Enter,10:W:2`, capture starts on the frame after W begins.
3. Pick **1–120** frames. **None** records graph data without images. **Final Frames** requests composed output. **Frames and Passes** also requests intermediate attachments. Readbacks consume memory and can change timing.
4. Run and let the guest close normally. In **Last Capture**, click **Show in Finder** or **Open in Frame Graph**. Open the whole folder to correlate timings and passes. The inspector retains the last capture location during this launcher session.

Build the viewer once from the repository root with `./frame_graph/build-app.sh`. In [Martini Frame Graph](../frame_graph/), use **Timeline** for timing, **Graph** for resource dependencies, and **Images** for captured pixels. A capture can include only timings or only a graph.

**Diagnostic paths.** For Run Game and Probe Entry, the **Final frame**, **Failed shader**, and **Failed batch** fields in **Debug Options** accept `$(CAPTURE_DIR)/` followed by a unique filename. For example, `$(CAPTURE_DIR)/final.ppm` resolves inside the run folder before launch. The prefix also creates a run folder when timing and graph capture are off. Other paths stay literal. Switching to Pipelines Only or Render Test leaves these per-run guest outputs inactive. Final frame readback requires an offscreen diagnostic probe. Failure files appear only when the corresponding failure occurs.

## Command and console

Press **⇧⌘L** to expand **Command**. Drag the horizontal divider to see more of the script. **Product → Copy Command** copies the entire zsh command when the plan is valid. The command pane shows the active script during execution and the next plan when idle. After a run, the next capture path changes.

![Input and the expanded Command pane with the build step, per-run output paths, scripted keys, and probe-entry arguments](screenshots/command-preview.png)

The launcher executes each step directly in the checkout. It clears inherited `MARTINI_*` and `MTL_*` settings and adds the scheme’s values. The zsh preview includes the working directory, search path, capture directory creation, and quoted arguments. A copied command with a capture directory is single-use. If you have already run it in Terminal, reopen the launcher to generate a fresh destination before running again.

**Console** combines standard output and errors. It shows the current step, exit status, and elapsed time. The text view keeps a bounded tail during very noisy runs. Copy useful output before the next run clears it. Clearing the console leaves capture files intact. A failing step prevents subsequent steps from starting.

![Console after the windowed guest exited with status 0, with no Metal AOT misses or refusals and a Succeeded status](screenshots/console.png)

**Stop** interrupts the current step and can escalate to termination if the child does not respond. It can leave partial captures. For a normal game exit, close the guest window or let the configured time limit expire. Quitting the launcher during a run offers **Stop and Quit** or **Cancel**.

## Keyboard shortcuts

| Shortcut | Command |
| --- | --- |
| ⌘R | Run the selected action |
| ⌘B | Build the selected target |
| ⌘. | Stop the active task |
| ⇧⌘D | Duplicate the current scheme |
| ⇧⌘L | Show Command |
| ⇧⌘Y | Show or hide the bottom pane |
| ⌘K | Clear console output |

## Troubleshooting

| Symptom | Check |
| --- | --- |
| **Not Configured** or **Setup Required** | Click the inspector issue. Check the checkout and build folder first. Enable **Build before running** if `martini` is missing. |
| A run starts but no game window appears | Check the action. Probe Entry needs **Show guest window**. AOT preparation can take time before guest entry. |
| No input, or the game advances on its own | Check **Input → Key sequence**. Remove the sequence for a manual session. |
| A translation is rejected | Confirm that the EXE, translated libraries, translator version, and Display settings match. Translate to new outputs after changing inputs. |
| **No plan found** or an incomplete preparation | Check the cache and shader settings. Use **Run Guest First** when no plan exists. If Martini returns exit 75, check the reported misses and retry with the updated cache. |
| The graph contains no frames | Check that the run reached the frame number or a key with an explicit duration. A plain `42:Enter` never starts a route capture. |
| Some pass images are missing | Check `image_note` in the graph and `image_issues` in its end record. Unsupported attachments and exhausted readback budgets can skip images even when `dropped` is zero. Try **Final Frames** for composed output only. |
| **Open in Frame Graph** is unavailable | Wait for the process to finish, check for `frames.jsonl` or `graph.jsonl`, and build the viewer in this checkout. |
| Files disappeared after cleanup | Recheck temporary build and title paths. Restore a fresh writable title copy before running again. |

## Development reference

The [Swift package](Package.swift) owns the GUI and [launcher tests](Tests/MartiniLauncherTests/LaunchPlanTests.swift). [LaunchPlan.swift](Sources/MartiniLauncher/LaunchPlan.swift) defines the flag catalog, validation, and command generation. [RunSession.swift](Sources/MartiniLauncher/RunSession.swift) handles processes and output. [Launcher.swift](Sources/MartiniLauncher/Launcher.swift) and [SchemeEditor.swift](Sources/MartiniLauncher/SchemeEditor.swift) implement the workspace and settings.

The [CLI entry point](Sources/MartiniLauncher/command_line.mm) lives alongside the Swift sources. The root CMake project links it with the native engine. Rebuild the app for Swift changes and the `martini` target for CLI changes.

```sh
swift test --package-path launch
open "$(./launch/build-app.sh)"
```

See the [repository guide](../README.md#launch-options) for CLI examples and the [capture workflow](../README.md#inspect-telemetry-with-frame_graph) for opening a run from Terminal.
