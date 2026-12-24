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
//   Encoder: pipeline hash, tid, serial (0 for FX), GPU duration ns, encoder kind
//   Jit: cumulative no_draw, tid, attempts, replays, mode
//   Fallback detail=1: random interpreter holdout, independent of cache status
//   Frame: reserved, tid, frame number, block number, mode | transition bit (4)
//   Health/End: writer CPU ns, tid, cumulative drops, records in batch, reserved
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
} // namespace martini::profile
#endif
