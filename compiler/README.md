# Compiler

## Core concept

We’re working on a native GPU compiler that takes Xbox shaders straight from the game files and produces Metal shaders optimized for Apple Silicon. We use WinMac to decode and analyze the shaders, then generate Metal code directly. For now, we’re testing the compiler offline.

## Performance goal

We want to match the console versions of the game, including the PS5 version, in both performance and visual quality: a steady **30 real FPS** at a comparable resolution, without relying on frame generation.

## Target hardware

We want to hit that goal on a Mac mini with an Apple M6 and 16 GB of unified memory.

## What do we have to deal with?

Compared with the consoles, we have:

- A substantially different GPU architecture.
- Much less memory bandwidth.

One of our goals is to **spend more compute** to **move less data**. Sometimes it’s faster to calculate a value twice than to write it to memory and read it back later.

## What have our live game tests told us so far?

We’re mostly GPU-bound. We tried optimizing the CPU JIT, but it barely moved the frame rate. In our baseline run, the GPU took about 36 ms per frame. To hit 30 real FPS, we have just over 33 ms for the whole frame.

Those tests ran with frame generation enabled, so we still need to measure how close we are to our goal with it turned off.

## Hardware optimizations

We want to find out just how close we can get to the M6 GPU’s theoretical limits. That means probing the hardware at a low level, exploring even its undocumented features and measuring what actually makes our shaders faster. Every time we hit a new limit, we want to understand what’s holding us back and see how far we can push it.

## Coverage and optimization

We’re working towards our goal on two fronts:

- **Coverage.** We want to reach 100%: every shader the game uses, across every shader stage, should run correctly as native Metal code. Until then, we fall back to WinMac for shaders we don’t support yet.
- **Optimization.** We want to keep cutting the time the GPU spends on each frame, starting with the shaders that cost us the most. Every optimization has to produce bit-for-bit identical results.

To work on both fronts in parallel, the frontend and backend need to agree on a shared **intermediate representation (IR)**. The frontend uses it to describe **what** the Xbox shader does. The backend figures out **how** to do the same work as fast as possible on Apple Silicon.

`frontend.rs` exports WinMac’s control-flow graph and the operations we know how to lower. `ShaderIR` connects each operation to its original block and instruction. The backend checks those sites even when we aren’t collecting coverage. The graph covers many more shaders than we can run natively.

The first loop we lower from this graph sums a column of pixels. We check the branch conditions, how the row and sum change on each trip through the loop, and what gets written if the loop never runs. Once we know it’s an unsigned 32-bit sum, we can change the order of addition without changing a single bit, even on overflow. The tiled Metal variants read four or eight adjacent columns together. We can reuse these variants wherever we can prove the same guarantees.

The first pixel shaders we lower write a constant to the red channel or all four channels of color attachment zero. We preserve the exact bits of positive zero or a normal finite float. The fragment route requires one R32Float attachment with red writes or one RGBA32Float attachment with all channels enabled, one sample, no blending, and no depth or stencil. The shader container doesn’t prove those render states, so a native fragment **candidate** still needs a compatible pipeline. Unsupported states stay on WinMac.

The fullscreen vertex specialization proves the position of each vertex from the original SSA. It keeps the near or far depth and drops the unused parameter export only when linked to the input-free fragment above. Use `canLinkFullscreen` and require a nonindexed triangle with vertex IDs 0, 1, 2, no culling and no stream capture. The offline render test pairs compatible shaders; it doesn’t establish which pairs occur in the game.

For a standalone, unobserved, full-target constant draw, `canClearFullscreen` lets us skip the draw altogether. Use a Metal load-action clear and store the result on the same exclusive attachment. Widen the exact channel values to doubles for the clear color. A partial viewport, scissor or render area, or any unknown condition keeps the draw. `make images` checks both the exact clear bits and the pixels outside a partial scissor.

Run `make coverage` to see compute results under the offline constants and separate counts of vertex and pixel candidates. Mesh shaders remain on WinMac and are listed as `mesh-fallback` with their wave size, vector register count and resource count. The counts are for cached containers, not unique Metal functions, dispatch frequencies, or a percentage of the whole game. Run `make native-test` for the IR and launch checks, `make images` to check the image results and time the column variants, and `make probe` for buffer and lane checks. These are offline measurements, not frame times.
