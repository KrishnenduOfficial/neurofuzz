#include "vendor/cJSON.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len) {
    if (data == nullptr || len == 0) {
        return 0;
    }

    constexpr size_t kMaxLen = 65536;
    const size_t copy_len = (len > kMaxLen) ? kMaxLen : len;

    char buf[kMaxLen + 1];
    std::memcpy(buf, data, copy_len);
    buf[copy_len] = '\0';

    cJSON* parsed = cJSON_ParseWithLength(buf, copy_len);
    if (parsed != nullptr) {
        cJSON_Delete(parsed);
    }
    return 0;
}
