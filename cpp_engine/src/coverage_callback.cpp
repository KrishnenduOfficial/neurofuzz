#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr size_t kBitmapSize = 65536;

constexpr std::array<uint8_t, 256> make_count_class_lookup() {
    std::array<uint8_t, 256> lut{};
    lut[0] = 0;
    lut[1] = 1;
    lut[2] = 2;
    lut[3] = 4;
    for (size_t i = 4; i <= 7; ++i) lut[i] = 8;
    for (size_t i = 8; i <= 15; ++i) lut[i] = 16;
    for (size_t i = 16; i <= 31; ++i) lut[i] = 32;
    for (size_t i = 32; i <= 127; ++i) lut[i] = 64;
    for (size_t i = 128; i <= 255; ++i) lut[i] = 128;
    return lut;
}

constexpr std::array<uint8_t, 256> kCountClassLookup = make_count_class_lookup();

} // namespace

extern "C" {

// 32-byte aligned 64KB bitmaps for AVX2 diffing
alignas(32) uint8_t g_current_bitmap[kBitmapSize] = {};
alignas(32) uint8_t g_global_bitmap[kBitmapSize] = {};
// Active target bitmap pointer: points to g_current_bitmap in inproc mode,
// or to POSIX shared memory inside forkserver worker processes.
uint8_t* g_active_bitmap = g_current_bitmap;

void nf_classify_bitmap(uint8_t* bitmap) {
    if (bitmap == nullptr) {
        return;
    }
    for (size_t i = 0; i < kBitmapSize; i += sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, bitmap + i, sizeof(word));
        if (word == 0) {
            continue;
        }
        for (size_t b = 0; b < sizeof(uint64_t); ++b) {
            bitmap[i + b] = kCountClassLookup[bitmap[i + b]];
        }
    }
}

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
    uint8_t* map = g_active_bitmap;
    const uint32_t idx = *guard & 0xFFFFu;
    const uint8_t count = map[idx];
    // Saturating increment so heavily hit edges never wrap back to 0
    if (count != 0xFFu) {
        map[idx] = static_cast<uint8_t>(count + 1u);
    }
}

} // extern "C"
