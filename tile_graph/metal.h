#pragma once

// Included by the staged Metal 4 bridge. PSO construction happens once at init,
// never while holding up the submission worker in response to a cache miss.
static enum TileMode tg_mode;
static id<MTLComputePipelineState> tg_fused;

static void tg_init(void) {
    tg_mode = tile_mode(getenv("MARTINI_TILEGRAPH"));
    if (!tg_mode) {
        return;
    }
    if (gt_env_level() && tg_mode == TileAdaptive) {
        tg_mode = TileObserve; // Encoder instrumentation changes the workload.
    }
    if (tg_mode != TileObserve && mfx_finish_pipeline(1) && wire_resolve_pipeline(1)) {
        NSString* src = martini_fused_source(martini_finish_source(), WIRE_RESOLVE_SOURCE);
        NSError* error = nil;
        id<MTLLibrary> lib = src ? [device newLibraryWithSource:src options:nil error:&error] : nil;
        id<MTLFunction> fn = [lib newFunctionWithName:@"martini_finish_wire"];
        tg_fused = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!tg_fused) {
            fprintf(stderr,
                    "martini: TileGraph fusion unavailable: %s\n",
                    error.localizedDescription.UTF8String ?: "shader guard");
        }
    }
    fprintf(stderr, "martini: TileGraph mode=%d fused=%d\n", (int)tg_mode, tg_fused != nil);
}

static bool tg_plain(id<MTLTexture> tex) {
    // Automatic allocations cannot overlap while live and non-aliasable.
    // heapOffset is zero on automatic heaps; it is not an alias test.
    return tex.textureType == MTLTextureType2D && tex.sampleCount == 1 && !tex.buffer &&
           !tex.parentTexture && !tex.iosurface && !tex.isAliasable &&
           tex.storageMode == MTLStorageModePrivate &&
           (!tex.heap || tex.heap.type == MTLHeapTypeAutomatic);
}

// A plain, non-aliasable 2D color target, immediately cleared in full by the next
// pass. No snapshot observer, placement heap, other slice, MSAA or split/reopen.
static u64 tg_discard(const struct TileRegion* r, const u64* pass) {
    if (fg_ui_split_enabled || fg_pass_capture_enabled()) {
        tile_reject(TileSnapshot);
        return 0;
    }
    u64 key = 1;
    for (unsigned i = 0; i < 8; ++i) {
        if (!(r->colors & (1u << i))) {
            continue;
        }
        __unsafe_unretained id<MTLTexture> tex = OBJ(pass[5 * i]);
        if (!tg_plain(tex) || tex.width != pass[48] || tex.height != pass[49]) {
            tile_reject(TileStorage);
            return 0;
        }
        key = key * 1021 + tex.pixelFormat;
    }
    return key;
}

static bool tg_size(id<MTLTexture> tex, u64 size, MTLPixelFormat format) {
    return tg_plain(tex) && tex.pixelFormat == format && tex.width == (uint32_t)size &&
           tex.height == (size >> 32);
}

// tg_plain has ruled out placement heaps, views and aliasable allocations.
static bool tg_separate(id<MTLTexture> out, id<MTLTexture> input) {
    return out != input && out.gpuResourceID._impl != input.gpuResourceID._impl;
}

static bool
tg_inputs(id<MTLTexture> dst, id<MTLTexture> depth, id<MTLTexture> motion, const u64* wire) {
    __unsafe_unretained id<MTLTexture> cov = OBJ(wire[0]), z = OBJ(wire[1]);
    return tg_size(cov, wire[3], MTLPixelFormatR16Float) &&
           tg_size(z, wire[3], MTLPixelFormatR32Float) && tg_separate(dst, cov) &&
           tg_separate(dst, z) && tg_separate(dst, depth) && tg_separate(dst, motion);
}

static u64 tg_guard(const struct TileRegion* r, const u64* words) {
    const u64* t = words + r->from + 1;
    if (r->rewrite == TileDiscard) {
        return tg_discard(r, t);
    }
    if (fg_project_enabled) {
        tile_reject(TileProjection);
    }
    if (!tg_fused && tg_mode != TileObserve) {
        tile_reject(TilePipeline);
    }
    if ((!tg_fused && tg_mode != TileObserve) || fg_project_enabled) {
        return 0;
    }
    const u64* wire = words + r->to + 1;
    __unsafe_unretained id<MTLTexture> dst = OBJ(t[5]), depth = OBJ(t[1]), motion = OBJ(t[2]);
    if (!tg_size(dst, t[7], MTLPixelFormatR32Uint) || !tg_plain(depth) || !tg_plain(motion) ||
        depth.gpuResourceID._impl != wire[9] || !mfx_is_depth_format(depth.pixelFormat)) {
        tile_reject(TileFormat);
        return 0;
    }
    if (!tg_inputs(dst, depth, motion, wire)) {
        tile_reject(TileAlias | TileFormat);
        return 0;
    }
    return (t[6] * 1099511628211ull) ^ (t[12] & ~(1ull << 16)) ^ (wire[7] != 0);
}

static void tg_remove_stores(MTL4RenderPassDescriptor* desc, uint32_t mask)
    API_AVAILABLE(macos(26.0)) {
    for (unsigned i = 0; i < 8; ++i) {
        if (mask & (1u << i)) {
            desc.colorAttachments[i].storeAction = MTLStoreActionDontCare;
        }
    }
}
