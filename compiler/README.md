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

We already have a starting point in `frontend.rs`. It passes instructions to the backend for a subset of compute shaders. It also gives us a much more complete picture of how those shaders branch and loop, but today we use that information only for analysis.

We want to bring both parts together in one IR. That way, while one of us works on getting more shaders to run correctly, another can experiment with faster ways to run the ones we already support. When we find a faster way to do something like sum a column of pixels, we can reuse it wherever the same operation shows up and the same guarantees hold.
