#include <cstddef>
#include <cstdint>

#include "vendor/zlib.h"

namespace {
constexpr uLongf kMaxUncompressedBytes = 65536;
}

extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len) {
    if (data == nullptr || len == 0) {
        return 0;
    }

    // Fixed 64 KB output buffer prevents zip-bomb inputs from exhausting laptop RAM.
    static uint8_t out_buf[kMaxUncompressedBytes];
    uLongf dest_len = kMaxUncompressedBytes;

    (void)uncompress(
        out_buf,
        &dest_len,
        reinterpret_cast<const Bytef*>(data),
        static_cast<uLong>(len)
    );
    return 0;
}
