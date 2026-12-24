#pragma once

// Included by the staged Metal 4 bridge after its counter-pool definitions. One
// bounded flight per sampled submission. Scratch belongs to the submission until
// its completion head advances. Do not follow guest pointers at completion.
static bool mp_single(const struct clamp_job* jobs, u64 n) {
    for (u64 i = 0; i < n; ++i) {
        if (jobs[i].kind != 2 || jobs[i].records != 1) {
            return false;
        }
    }
    return n != 0;
}

static void mp_clamp(id<MTL4ComputeCommandEncoder> ce,
                     id<MTL4ArgumentTable> table,
                     id<MTLBuffer> scratch,
                     u64 offset,
                     u64 n,
                     struct gt_rec* timing,
                     u64 serial) API_AVAILABLE(macos(26.0)) {
    (void)clamp_batch_pipeline();
    const struct clamp_job* jobs =
        (const struct clamp_job*)((const uint8_t*)scratch.contents + offset);
    const bool pack = mp_compact && mp_single(jobs, n);
    if (!pack) {
        mtl4_dispatch_clamp_batch(ce, table, scratch, offset, n, timing);
    } else {
        tg_bind(timing, (u64)(uintptr_t)(__bridge void*)mp_compact);
        uint64_t base = scratch.gpuAddress;
        [ce setComputePipelineState:mp_compact];
        [table setAddress:base + offset atIndex:0];
        [table setAddress:base atIndex:1];
        [table setAddress:base atIndex:2];
        [ce dispatchThreads:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(mp_compact.threadExecutionWidth, 1, 1)];
    }
    if (martini_tracing()) {
        martini_event((struct MartiniEvent){
            .cpu = n, .id = serial, .value = pack ? 1 : 64, .phase = MpClamp, .detail = pack});
    }
}

#define MP_DISPATCH_CAP 1024
_Static_assert(MP_DISPATCH_CAP <= GT_MAX, "counter heap capacity");
struct MpCall {
    uint64_t shader, offset, packet, pipeline, barriers, args;
    uint32_t groups[3], threads[3], encoder, flags,
        record; // flags: indirect=1, raw=2, unknown grid=4
};
struct MpFlightData {
    uint32_t seen, count;
    struct MpCall calls[MP_DISPATCH_CAP];
};

static bool mp_sample_dispatch(bool enabled, unsigned ambient, uint64_t serial) {
    if (!enabled) {
        return false;
    }
    const char* setting = getenv("MARTINI_DISPATCH");
    if (!setting) {
        return false;
    }
    if (!strcmp(setting, "all")) {
        return true;
    }
    // Rotate full B captures and sparse non-B controls without encoder splits.
    uint64_t random = serial * 0x9e3779b97f4a7c15ull;
    random = (random ^ (random >> 30)) * 0xbf58476d1ce4e5b9ull;
    return !strcmp(setting, "sample") && (random >> (ambient == 3 ? 62 : 57)) == 0;
}

static void mp_mark(id<MTL4ComputeCommandEncoder> encoder,
                    id<MTL4CounterHeap> heap,
                    NSUInteger index) API_AVAILABLE(macos(26.0)) {
    [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                  intoHeap:heap
                                   atIndex:index];
}

static bool mp_begin_call(struct MpFlightData* data,
                          id<MTL4CounterHeap> heap,
                          id<MTL4ComputeCommandEncoder> ce,
                          struct MpCall call,
                          const u64* threads) API_AVAILABLE(macos(26.0)) {
    if (!data) {
        return false;
    }
    ++data->seen;
    if (data->count >= MP_DISPATCH_CAP) {
        return false;
    }
    for (unsigned j = 0; j < 3; ++j) {
        call.threads[j] = (uint32_t)threads[j];
    }
    call.shader = mp_shader(OBJ(call.pipeline));
    data->calls[data->count] = call;
    mp_mark(ce, heap, 2 * data->count);
    ++data->count;
    return true;
}

static void mp_emit_call(const struct MpCall* call,
                         uint64_t serial,
                         uint32_t ordinal,
                         uint64_t ns,
                         id<MTLBuffer> scratch) {
    uint32_t grid[3];
    memcpy(grid, call->groups, sizeof(grid));
    uint32_t flags = call->flags;
    if (call->offset) {
        if (scratch && call->offset <= scratch.length &&
            sizeof(grid) <= scratch.length - call->offset) {
            memcpy(grid, (const uint8_t*)scratch.contents + call->offset, sizeof(grid));
        } else {
            flags |= 4;
        }
    }
    uint64_t threads =
        call->threads[0] | ((uint64_t)call->threads[1] << 11) | ((uint64_t)call->threads[2] << 22);
    const uint64_t now = martini_clock();
    martini_event(
        (struct MartiniEvent){now, now, call->shader, 0, serial, ns, MpDispatch, ordinal});
    martini_event((struct MartiniEvent){now,
                                        now,
                                        grid[0] | ((uint64_t)grid[1] << 32),
                                        0,
                                        serial,
                                        grid[2] | (threads << 32),
                                        MpGrid,
                                        ordinal});
    martini_event((struct MartiniEvent){now,
                                        now,
                                        call->encoder | ((uint64_t)flags << 32),
                                        0,
                                        serial,
                                        call->packet | ((uint64_t)call->record << 32),
                                        MpBinding,
                                        ordinal});
    martini_event((struct MartiniEvent){
        now, now, call->pipeline, 0, serial, call->args, MpPipeline, ordinal});
    martini_event(
        (struct MartiniEvent){now, now, call->barriers, 0, serial, threads, MpDependency, ordinal});
}

static uint64_t mp_duration(const uint64_t* ticks, uint64_t hz, uint32_t i) {
    if (!ticks || !hz) {
        return 0;
    }
    uint64_t a = ticks[i * 2], b = ticks[i * 2 + 1];
    if (!a || b == UINT64_MAX || b <= a || (double)(b - a) >= 10.0 * hz) {
        return 0;
    }
    return (uint64_t)((b - a) * (1e9 / hz));
}

static void mp_complete(NSMutableData* storage,
                        id<MTL4CounterHeap> heap,
                        id<MTLBuffer> scratch,
                        uint64_t serial,
                        bool valid) API_AVAILABLE(macos(26.0)) {
    if (!heap) {
        return;
    }
    const struct MpFlightData* data = storage.bytes;
    const NSUInteger bytes = data->count * 16;
    NSData* ticks =
        valid && bytes ? [heap resolveCounterRange:NSMakeRange(0, 2 * data->count)] : nil;
    uint64_t hz = [device respondsToSelector:@selector(queryTimestampFrequency)]
                      ? [device queryTimestampFrequency]
                      : 0;
    uint32_t status = valid ? 0 : 2;
    if (data->seen != data->count) {
        status |= 4;
    }
    for (uint32_t i = 0; valid && i < data->count; ++i) {
        const uint64_t ns = mp_duration(ticks.length >= bytes ? ticks.bytes : NULL, hz, i);
        if (!ns) {
            status |= 8;
        }
        mp_emit_call(&data->calls[i], serial, i, ns, scratch);
    }
    martini_event((struct MartiniEvent){.cpu = data->seen,
                                        .id = serial,
                                        .value = data->count,
                                        .phase = MpFlight,
                                        .detail = status});
    mtl4_gt_release(heap);
}
