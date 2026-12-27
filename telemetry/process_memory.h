#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// A negative value means that the OS did not supply the metric, never zero-fill it.
typedef struct {
    int64_t footprint_bytes;
    int64_t peak_footprint_bytes;
    int64_t swap_used_bytes;
    int pressure;
} ProcessMemory;

ProcessMemory sample_process_memory(void);
#ifdef __cplusplus
}
#endif
