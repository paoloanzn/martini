#include "telemetry/process_memory.h"

#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>

ProcessMemory sample_process_memory(void) {
    ProcessMemory sample = {-1, -1, -1, -1};
    task_vm_info_data_t vm = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS &&
        count >= TASK_VM_INFO_REV3_COUNT) {
        sample.footprint_bytes = (int64_t)vm.phys_footprint;
        sample.peak_footprint_bytes = (int64_t)vm.ledger_phys_footprint_peak;
    }
    struct xsw_usage swap = {0};
    size_t size = sizeof(swap);
    if (sysctlbyname("vm.swapusage", &swap, &size, NULL, 0) == 0) {
        sample.swap_used_bytes = (int64_t)swap.xsu_used;
    }
    size = sizeof(sample.pressure);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &sample.pressure, &size, NULL, 0) !=
        0) {
        sample.pressure = -1;
    }
    return sample;
}
