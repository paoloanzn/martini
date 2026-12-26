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

### General control flow

`flow.rs` exports integer compute operations independently of shader family. It accepts acyclic graphs with static buffer descriptors, full groups, ordinary per-lane integer operations and branches on proven comparisons. WinMac supplies the per-lane decision graph, including both halves of a wave mask. `flow.cpp` orders blocks by their dependencies, emits each decision once per block and records which incoming edge reached each join. That edge selects the correct SSA value. Reads and writes stay inside the reached block. Cycles, unreconciled masks, residual instruction guards, wave communication and unsupported operations still fall back.

The `native-flow` label in `coverage.tsv` distinguishes this path from specialized compute. `flow.reject.*` records the general pass's blocker alongside the earlier first blocker. The backend still prefers an existing specialization when possible. A `Kernel` with a nonempty `flow` must use `acceptsFlow`, not `accepts`. Bind each original linear buffer at its corresponding slot. Verify descriptor identity, frozen table and root constants, complete groups, input immutability and distinct backing allocations. Typed accesses require identity R32Uint, with only X written. `minimumBytes` covers static displacement and width only. The caller must additionally prove alignment, complete in-bounds nonwrapping effective addresses and no cross-lane write conflicts for this dispatch. Unknown facts require fallback.

The first loop we lower from this graph sums a column of pixels. We check the branch conditions, how the row and sum change on each trip through the loop, and what gets written if the loop never runs. Once we know it’s an unsigned 32-bit sum, we can change the order of addition without changing a single bit, even on overflow. The tiled Metal variants read four or eight adjacent columns together. We can reuse these variants wherever we can prove the same guarantees.

For packed D16 copies, `acceptsCopy` checks that the original dispatch and frozen constant words address two distinct identity RGBA16Uint buffer views. Each element occupies eight bytes. Bind the input and output at their validated byte offsets at slots 0 and 1 and the same immutable words at slot 2. Dispatch the original group counts with 64×1×1 threads and one Z group. Only the pitched variant accepts multiple rows. Arithmetic wrap and overlapping output rows require fallback.

For sparse tile fills, `acceptsTiles` checks the frozen R32Uint index list, optional base and original X group count. Each selected 16×16 tile must be distinct. Edge tiles are legal only for kernels that guard every store. Bind a separate RGBA32Float target, preserve untouched pixels and dispatch one 16×16 Metal group per tile. Use only mip zero. These passes cannot enter same-pixel image fusion. `tileClear` permits a load-action clear only if the tile list covers the whole exclusive renderable target, including any partial edge tiles.

For two-level mip generation, one Metal thread owns an entire 2×2 quad. It writes the four full-size pixels and their half-size average. `acceptsMip` requires exact texel centers and an immutable input of multiples of 1/1024 in [0, 1]. That keeps every sum and division exact. Use separate textures with R32Float for one channel or RGBA32Float for two through four, preserving the original repeated channels. Array variants keep the layer unchanged: dispatch `(width/2, height/2, layers)` and supply every layer to the input check.

For three outputs, keep the same half-resolution grid and add a quarter-size texture at slot 3. Adjacent lanes exchange exact quad sums to cover a 4×4 block. Only one lane writes the final average. Use the complete threadgroups returned by `mipGroup()` and pass the Metal pipeline’s actual SIMD width to `acceptsMip`. It rejects partial groups and widths other than 32 for this variant.

For four outputs, compile both `source` and `mipTail` before choosing Metal. The fourth average combines one value from each 4×4 block of the original 8×8 wave. After the first dispatch, synchronize texture writes and dispatch `mipTail` at `(width/8, height/8, layers)`. It reads the quarter-size texture at slot 3 and writes slot 4. The quarter-size texture needs both shader-read and shader-write usage.

TrailMap uses the same four outputs but explicitly reads level 3 of a square source. Bind the original mipmapped texture, pass the selected mip index, original view base, mip count and texture dimensions and use that level’s dimensions, reciprocal and input snapshot in `acceptsMip`.

The first pixel shaders we lower write a constant to the red channel or all four channels of color attachment zero. We preserve the exact bits of positive zero or a normal finite float. The fragment route requires one R32Float attachment with red writes or one RGBA32Float attachment with all channels enabled, one sample, no blending, and no depth or stencil. The shader container doesn’t prove those render states, so a native fragment **candidate** still needs a compatible pipeline. Unsupported states stay on WinMac.

The fullscreen vertex specialization proves the position of each vertex from the original SSA. It keeps the near or far depth and drops the unused parameter export only when linked to the input-free fragment above. Use `canLinkFullscreen` and require a nonindexed triangle with vertex IDs 0, 1, 2, no culling and no stream capture. The offline render test pairs compatible shaders; it doesn’t establish which pairs occur in the game.

Attribute vertices are a separate route. `attributeLayout` requires independent proof that the external fetch reads one immutable interleaved float32 stream with the supplied per-vertex stride, byte offsets and row widths. Bind that stream at vertex buffer 0 and the returned stride and offset in words at buffer 1. Only nonindexed, single-instance triangle lists with a literal input-free fragment and no capture qualify. The compiler drops unused parameters and reads only the exported XY or XYZ. Never infer the layout from the signature or substitute a fullscreen clear. For affine transforms pass the complete frozen CBV to `attributeLayout` and bind it at vertex slot 2. Verify safe Metal math: the nested form accumulates Y against the translation first and then X; the diagonal form uses a single FMA per coordinate. Preserve near or far depth.

Batched vertices require `batchPositions`, not `attributeLayout`. Verify the original same-vertex XY and selector fetch, using either the raw zero-extended byte as uint bits or the correctly rounded normalized byte as float Z. Supply the immutable CBV covering each selected batch, including loads used only for dropped parameters. The validator preserves both fused operations and returns packed XY in draw order. Upload those positions at vertex buffer zero and rebase the Metal draw to vertex zero; the original first vertex has already been applied.

Instanced tile vertices use six vertices per triangle-list instance, with both IDs starting at zero. `tileVertexBase` needs the frozen dimensions and scales at table 9 + 32, the divisor six at table 8 + 5696, and the complete packed origin SRV at table 9 + 0. Certify the original reciprocal behavior, including the reciprocal used by integer remainder, and use safe Metal math. Dimensions must be powers of two in [32,16384]. Bind the complete origins and dimensions at slots 0 and 1 and the returned base word at slot 2. Only input-free literal fragments qualify.

For a standalone, unobserved, full-target constant draw, `canClearFullscreen` lets us skip the draw altogether. Use a Metal load-action clear and store the result on the same exclusive attachment. Widen the exact channel values to doubles for the clear color. A partial viewport, scissor or render area, or any unknown condition keeps the draw. `make images` checks both the exact clear bits and the pixels outside a partial scissor.

For `glareZero` fragments, pass the full frozen CBV at table 9 + 64 to `canLinkUniform`. Only raw zero at the designated word bypasses the blur loop and yields transparent black. The Metal fragment takes no arguments. A full overwrite can use `uniformClear`.

For uniform RGBA exports, `canLinkUniform` checks a frozen copy of the bound constant buffer. Bind those same four words at fragment buffer zero. `uniformClear` can instead return a clear color from that snapshot under the same full-overwrite conditions. Never use a uniform shader’s static color bits. For compute zero fills, `acceptsZeroClear` additionally requires a renderable RGBA16Uint view and the original grid in threads to match the entire destination, with exactly one layer.

For material draws, `canLinkMaterial` requires the vertex that exports clip position in row 1 and UVs in row 2. Unsigned words 30 and 31 of the immutable constant buffer at table 9 + 96 must prove the layer loop is empty (`start >= end`). Verify each heap index, power-of-two texel mapping, single-level point-wrap views and distinct target allocations. Read in MRT order, replacing alpha with one only for the source indexed at byte 48. A partial scissor still limits the writes. The raster-position variant needs no UV export. It uses heap 10 instead of 15, requires 136 readable bytes at table 9 + 32, a square power-of-two viewport matching word 4 and bit 3 of word 32 clear to bypass normalization.

The following pixel families require additional checks:

- `entityMask` links a fullscreen Generic row 1 UV vertex to an RGBA32Float/RG32Float pair. Supply immutable table 9 ID and flag views and table 8 indices (+1408), records (+288) and mask dimensions (+736). The low two flag bits must be 2, the selected record byte 6 must be zero, and the original R32Float depth input must be all zero. Verify resident, identity, disjoint, single-level views in `EntityBindings` order. Include helper lanes on odd viewport edges. Use a zero-origin viewport with ordinary centers, depth range [0,1], no capture or queries and safe math. Bind the returned four words at fragment slot 0 and the original R32Uint masks at textures 0 and 1. Different selected bits write zeros to both targets; they do not discard. Preserve the scissor.
- `directEntityMask` handles position-only fragments with either fullscreen depth. Use the same mask bindings, append ID, flags, record byte 6 and zero to the parameter block, and bind the raw RGBA8Uint view of the ID bytes, R8Unorm exclusion and R32Float depth at textures 2–4. Verify the original BA conversion recovers the raw bytes and depth samples are zero or finite normal. No helper padding is needed. The shader preserves prior target values on discard and applies depth-dependent attenuation before testing the packed mask bits.
- `parityMask` turns four immutable shader resource values into four survival bits. Bind the returned word at fragment buffer zero. Each pixel chooses a bit by X and Y parity. Survivors write zero and one to two distinct RGBA32Float targets; discarded pixels keep both previous values. The raster pixel coordinates must match the original draw. When all four bits are set, `canClearParity` allows a standalone full overwrite to clear both exclusive targets instead.
- `canLinkDepth` checks both immutable resource spans and requires a finite threshold of at least one, so the dither can’t discard any lane. The fragment writes position Z into a single-sample Depth32Float target. Keep the original depth comparison and write state. Lower thresholds still require WinMac. `depthClear` can replace a full overwrite only if depth writes are enabled, the comparison always passes, there are no depth bounds tests and the viewport maps depth to [0, 1].
- `canLinkRadial` requires a fullscreen vertex that originally supplied `(U,V,0,1)` at Generic row 1 and an aligned full-target viewport. The bound constant buffer must be immutable and readable through byte 431. With scale and bias in [1,2], slope magnitude at most 2 and dither magnitude at most 1, the radial depth saturates to exactly 1 on either path. This preserves the depth comparison and writes, including for near-plane vertices. For `radial-bypass` candidates, the finite float at byte 424 must also be nonpositive. This skips all dynamic sampling and makes the extra texture coordinates unused. Other bindings and unverified interpolation stay on WinMac. `radialPlan` can select a vertex-only draw when the fragment itself is unobserved, depth bounds are off and the viewport maps depth to [0, 1]. Use `fullscreenSource(true)` even for an original near vertex. When the full depth-clear contract also holds, clear to 1 instead.
- `canLinkAlpha` is a vertex-only plan for depth draws with a proven UV producer. The original shader samples unconditionally, so verify all descriptor bindings, the byte offset into the index buffer, the resolved texture index, residency, and a standard nonnegative RGBA8Unorm alpha sample with no feedback. With unit scale and a finite nonpositive cutoff, even zero alpha survives. Keep the original vertex depth and comparison. Never use this plan when fragment execution is observable.

Additional alpha-depth guards require the original table offsets and exact resource spans. The fixed-cutoff variant needs a verified minimum filtered alpha of at least the binary32 value `0x3eb4b4b5`, including all accessible LODs, border behavior and rounding. Modulation words must equal one. Validate direct SRVs without an index lookup, and array SRVs with the extra four-byte index displacement and layer zero. Variants consuming perspective row 2 W require an actual linked mesh producer and proof that W stays finite in [0,1]. A fullscreen UV vertex cannot supply this value.

For the large indirect dispatch replay, `acceptsPreserved` allows a wider store only when the fourth word is readable, initialized, and exclusively owned. `make replay` checks randomized padding and measures fresh alternating samples against both the direct kernel and the reference. The result is specific to the tested size and source.

The position-only mesh route requires a direct `(groups,1,1)` grid with no object or fragment shader, and matching depth-only raster state. `meshThreads` checks frozen geometry, packed vertex remaps, triangle indices and each transform rounding point. Bind the original table 9 meshlet buffer, `meshVertexRoot` SRV, object matrix and full view CBV at mesh slots 0–3. The compact layout uses root words 10 and 12 instead of 11 and 13. Affine variants use implicit object W=1 and add view translation separately. Verify their original descriptors and align the matrix buffers for float4. Use safe Metal math with explicit fused operations and one mesh group per original group. Use the returned group width: 32 for draws with at most 16 vertices and 18 triangles per meshlet, 128 otherwise. Zero rejects the draw. Unsupported indices, arithmetic or draw state require WinMac. `make images` compares two meshlets against an independent indexed draw for all three coordinate permutations.

Cascade shadow candidates are direct-only. `unobservedParameters` must rule out capture, parameter consumers and observable reads. Even though the depth pass can omit two attribute streams, the compiler validates each original fetch, including format-dependent widths, against the same immutable vertex view.

Skinned position-only meshes currently require a single full-weight influence per active vertex. `meshThreads` checks byte weights `[255,0,0,0]`, the entire original index load, and the selected 48-byte palette entry. Bone indices can vary between vertices. Bind the frozen palette and base buffer at mesh slots 4 and 5 respectively. For skinned linear depth use slot 6 for the origin CBV. Skinned cascade and linear variants also require unobserved parameters and validated attribute spans. Keep the original three row dot products and full projective W. There is no root flag word or indirect path. If even one vertex needs multiple influences the entire draw stays on WinMac.

Linear depth meshes are direct-only with unobserved parameters. Bind the entire camera CBV (528 bytes) at slot 3 and the origin CBV (224 bytes) at slot 4. Keep both camera-relative XY correction FMAs and the ordered Z subtraction. The last origin word holds two signed cells, not a float. The original UV reads still require valid spans except on the `meshNoUV` schedule, which has no UV loads.

`meshAlphaThreads` can link a cascade draw to a no-discard alpha fragment when the root layout, UV linkage, finite interpolation, late tests and absence of observers are independently verified. Keep depth state unchanged. `canSkipParity` is separate: an otherwise unsupported pixel program may discard all pixels. Verify the frozen stride-128 SRV and absence of external effects, including queries, stage side effects, depth/stencil and render pass actions. These shaders still count as fallbacks.

Selected meshes use `source` with a mandatory packed R32Uint remap. Require `(root & 0xf8000000) == 0x10000000` and only nonnegative remap words. Each low half selects a meshlet, each high half an instance. Bind the remap starting at the selected word at slot 4, the original object IDs at 5 and the visibility mask at 6. Here the object buffer contains 64-byte records with translations in the first three W components. Check all reads even for hidden objects. A repeated vertex ID does not imply the same transform. Selected cascade and linear variants also validate the original attribute spans. Selected linear depth uses the origin at slot 7 for both object and camera corrections, in that order.

Packed skinned meshes (`meshPackedSkin`) require a zero packing exponent (root bits 29–31), a power-of-two meshlet count and a verified exact original reciprocal. Bits 27 and 28 do not trigger a limit lookup or remap on this path. Group quotient selects the instance; remainder selects the meshlet. Bind palette, fallback, object IDs, visibility and palette overrides at slots 4–8, and the linear variant's origin at 9. Low 16 bits of the instance ID select the object and override. Only `UINT32_MAX` selects the fallback word at byte 48. Require unobserved parameters, the same single-influence checks as direct skinning and valid inputs even for hidden objects. Preserve separate object-cell multiplies and subtractions before applying any camera correction.

For ordinary mesh shaders with `meshIndirectSource`, when bit 28 of the word at `meshConstantRoot` is set, validate the original immutable identity R32Uint SRV with `MeshRemap`. The heap root is two words later and the descriptor byte offset is `(root & 1023) * 32`. Supply the full view to `meshThreads`. Use `meshIndirectSource` and bind the view starting at word `(root >> 6) & 0x1ffff0` at mesh slot 4. The low 16 bits select a meshlet. Repetitions are legal; out-of-range IDs are not.

Run `make coverage` to see compute results under the offline constants and separate counts of vertex and pixel candidates. Unsupported mesh shaders are listed as `mesh-fallback` with their control-flow graph, resource counts, topology and output limits. Mesh allocation requests and guarded exports count static instruction sites, not emitted geometry. The counts are for cached containers, not unique Metal functions, dispatch frequencies, or a percentage of the whole game. Run `make native-test` for the IR and launch checks, `make images` to check the image results and time the column variants, and `make probe` for buffer and lane checks. These are offline measurements, not frame times.
