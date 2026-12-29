#include <cstdint>

extern "C" {

// 32-byte aligned 64KB bitmaps for AVX2 diffing
alignas(32) uint8_t g_current_bitmap[65536] = {};
alignas(32) uint8_t g_global_bitmap[65536] = {};

void __sanitizer_cov_trace_pc_guard_init(uint32_t* start, uint32_t* stop) {
    static uint32_t next_guard = 1;
    if (start == stop || *start != 0) {
        return;
    }
    for (uint32_t* x = start; x < stop; ++x) {
        *x = next_guard;
        // Guard ID 0 is reserved/disabled by SanitizerCoverage; map into [1, 65535]
        next_guard = (next_guard == 65535u) ? 1u : (next_guard + 1u);
    }
}

void __sanitizer_cov_trace_pc_guard(uint32_t* guard) {
    if (guard == nullptr || *guard == 0) {
        return;
    }
    const uint32_t idx = *guard & 0xFFFFu;
    const uint8_t count = g_current_bitmap[idx];
    // Saturating increment so heavily hit edges never wrap back to 0
    if (count != 0xFFu) {
        g_current_bitmap[idx] = static_cast<uint8_t>(count + 1u);
    }
}

} // extern "C"
