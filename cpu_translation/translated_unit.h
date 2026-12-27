#pragma once
#include "cpu_translation/guest_registers.h"

// Each translated module exports its guest image identity and function table.
typedef struct {
    uint32_t timestamp, size;
    uint64_t header_hash;
} ImageIdentity;
typedef struct {
    ImageIdentity identity;
    const GuestEntry* entries;
    uint32_t count;
} TranslatedUnit;
