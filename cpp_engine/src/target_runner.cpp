#include "neurofuzz_ffi.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {
alignas(32) uint8_t g_current_bitmap[65536] = {};
alignas(32) uint8_t g_global_bitmap[65536] = {};
std::atomic<uint32_t> g_timeout_ms{1000};
} // namespace

extern "C" {

int32_t nf_engine_init(uint32_t timeout_ms) {
    if (timeout_ms == 0U) {
        return -1;
    }
    g_timeout_ms.store(timeout_ms, std::memory_order_relaxed);
    return 0;
}

NfExecResult nf_engine_run_one(const uint8_t* data, size_t len) {
    (void)data;
    (void)len;
    (void)g_timeout_ms.load(std::memory_order_relaxed);

    const uint64_t start_cycles = nf_read_rdtscp();
    const uint32_t new_edges = nf_bitmap_diff_avx2(g_global_bitmap, g_current_bitmap);
    const uint64_t end_cycles = nf_read_rdtscp();

    NfExecResult result{};
    result.new_edge_found = (new_edges > 0U) ? 1U : 0U;
    result.crashed = 0U;
    result.reserved = 0U;
    result.new_edge_count = new_edges;
    result.exec_cycles = (end_cycles >= start_cycles) ? (end_cycles - start_cycles) : 0U;
    result.crash_hash = 0U;
    return result;
}

const uint8_t* nf_engine_get_current_bitmap(void) {
    return g_current_bitmap;
}

} // extern "C"