#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <time.h>

// Native ABI, also used by the staged Objective-C bridge. The first 25 IDs
// are shared with Rust; the synchronous unix call never retains guest memory.
#ifdef __cplusplus
extern "C" {
#endif

enum MartiniPhase {
    MpHeader,
    MpExecute = 1,
    MpDescriptors,
    MpShadow,
    MpBitmap,
    MpFull,
    MpDirty,
    MpConvert,
    MpNew,
    MpPatches,
    MpResolve,
    MpEnqueue,
    MpBatch,
    MpFlush,
    MpDepth,
    MpIdle,
    MpPump,
    MpClose,
    MpWait,
    MpWorker,
    MpRustPresent,
    MpStaging,
    MpAllocate,
    MpTick,
    MpQueuePresent,
    MpRecording,
    MpSubmit,
    MpLock,
    MpPrepare,
    MpRing,
    MpEncode,
    MpResidencyLock,
    MpResidency,
    MpCommit,
    MpDrawable,
    MpPresent,
    MpFrame,
    MpGpu,
    MpGpuMid,
    MpGpuFx,
    MpGpuGenerated,
    MpGpuReal,
    MpGpuInvalid,
    MpEncoder,
    MpCompile,
    MpReplay,
    MpProbe,
    MpFallback,
    MpJit,
    MpCommands,
    MpFiltered,
    MpSystem,
    MpProcess,
    MpSwap,
    MpCalibration,
    MpHealth,
    MpEnd,
    MpTilePlan,
    MpTileScore,
    MpOperation,
    MpGovernor = 60,
    MpEviction,
    MpPressure,
    MpCache,
    MpFootprint,
    MpThread,
    MpPc,
    MpDispatch,
    MpGrid,
    MpBinding,
    MpFlight,
    MpAdmission,
    MpClamp,
    MpProducer,
    MpPipeline,
    MpDependency,
    MpWaveBuild,
    MpWave,
    MpCount
};

enum MartiniMode { MpInterpreter, MpFrozen, MpAdaptive };
struct MartiniBlock {
    uint32_t mode;
    uint32_t number;
    bool exclude;
};

// Clock domain: mach_absolute_time in nanoseconds (Metal host uptime).
// CPU is per-thread, not process-wide. Counters/aggregates are point events.
// Span keys (id/value): guest frame/work units, enqueue sequence/producer frame,
// batch highest merged sequence/serial, submit serial/words, encode serial/TLAB bytes,
// GPU serial (or FX frame)/host pre-commit ns, JIT layout fingerprint/commands.
// Counter fields (cpu,thread,id,value,detail):
//   System: decompressions, swapins, pageins, compressions, compressor pages
//   Process: voluntary/involuntary switches, major/minor faults, reserved
//   Swap: reserved, reserved, swapouts, used bytes, reserved
//   Commands: interpreted ns (deep only), tid, serial, interpreted count, wire opcode
//   Filtered: reserved, tid, serial, skipped probes, preceding boundary opcode
//   Encoder: first pipeline tag if known, tid, serial (0 for FX), duration ns, kind
//   Operation: encoder fingerprint, tid, serial, ns, kind | bind count << 1
//   TilePlan: context, tid, serial, valid GPU ns or 0, rewrite | applied<<2 | sampled<<3
//   TileScore: baseline ns, tid, context, alternative ns, paired count | promoted<<31
//   Jit: cumulative no_draw, tid, attempts, replays, mode
//   Fallback detail=1: random interpreter holdout, independent of cache status
//   Frame: reserved, tid, frame number, block number, mode | transition bit (4)
//   Health/End: writer CPU ns, tid, cumulative drops, records in batch, reserved
//   Pressure: target bytes, tid, producer frame, Metal allocated bytes, active level
//   Cache: id=producer frame, value=retained bytes; bit 31: hits(cpu)/misses(value); bit 30:
//   evictions.
//
//   Footprint: compressed bytes, resident bytes (thread), physical footprint, internal bytes, VM
//   level. Thread: cumulative CPU ns, sampler, sampled thread id, age since boundary, role<<8 |
//   Mach state. Pc: link register, sampler, sampled thread id, PC (0 unavailable), role/state.
//   Producer: consecutive Execute entries on one thread (inclusive).
//
//   Dispatch: DXIL FNV, tid, serial, GPU ns (0 invalid), ordinal.
//   Grid: x|y<<32, tid, serial, z in low 32 bits, ordinal.
//   Binding: encoder index|flags<<32, tid, serial, packet offset|record<<32, ordinal.
//   Pipeline: original pipeline, tid, serial, argument bytes, ordinal.
//   Dependency: barrier bits, tid, serial, thread dimensions (11 bits/axis), ordinal.
//   Flight: observed dispatches, tid, serial, captured count, status.
//   Clamp: jobs, tid, serial, threads/job, applied.
//   Admission: reason bits, tid, serial, selected boolean, rewrite.
//
//   WaveBuild: span, id=DXIL FNV, value=alternate pipeline ready.
//   Wave: DXIL FNV, tid, submission serial, first packet, alternative selected.
struct MartiniEvent {
    uint64_t start, end, cpu, thread, id, value;
    uint32_t phase, detail;
};
struct MartiniStamp {
    uint64_t wall, cpu;
};

static inline uint64_t martini_clock(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

void martini_profile_init(void);
bool martini_tracing(void);
struct MartiniStamp martini_begin_span(void);
void martini_end_span(struct MartiniStamp stamp, uint32_t phase, uint64_t id, uint64_t value);
void martini_event(struct MartiniEvent event);
void martini_rust(uint64_t request[6]);
void martini_gpu(uint32_t phase, uint64_t id, uint64_t commit, double start, double end, int error);
void martini_presented(uint64_t frame);
struct MartiniBlock martini_block(void);

#ifdef __cplusplus
}

namespace martini::profile {
inline constexpr uint64_t magic = 0x4d415254494e4903ULL;
inline constexpr uint64_t second = 1'000'000'000;
MartiniBlock schedule(uint64_t age, bool cycle, bool freeze);
struct Pressure {
    uint32_t level = 0;
    uint64_t relax_after = 0;
    uint32_t update(uint64_t now, uint32_t vm, uint64_t footprint, uint64_t target);
};
} // namespace martini::profile
#endif
